#!/usr/bin/env python
"""Round 9, X1/X2: fetch the two external datasets named by the round-8 review (public, no account needed).

  trujillo  Trujillo et al. 2019, human cortical organoids on 12-well MEA plates (Zenodo 10.5281/zenodo.4751759,
            CC-BY-4.0, 42 MAT files, 62 GB). Only the two recording days with a located drug map are used
            (2016-12-17 and 2017-02-07, each before and after the drugs). The spike time stamps sit in the first
            megabytes of each 1-2 GB file, so the files are read through HTTP range requests and only the spike
            cells of the eight wells in use are kept (sample indices at 12.5 kHz, as stored).
            Also fetched: the authors' figure script at a pinned commit (the well -> drug map is in it).
  gladkov   Gladkov et al. 2018, hippocampal cultures with long superbursts (OSF eaf7k, LongSuperburst.rar, 18 MB):
            downloaded whole, unpacked with the system's bsdtar into its own folder, text rasters -> npz.

Everything goes to new sub-folders of the shared data directory, with a MANIFEST.json each.

    python -I analysis/134_r9_fetch_external.py trujillo gladkov
"""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import time
import urllib.request as ur
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netresp.config import load_config                          # noqa: E402

UA = {"User-Agent": "python-urllib (research data retrieval)"}
DAYS = ("161217", "170207")
WELLS = range(5, 13)                                            # wells 1-4 are empty (authors' note)


def get(url: str, headers: dict | None = None, timeout: int = 60) -> bytes:
    last = None
    for k in range(4):
        try:
            with ur.urlopen(ur.Request(url, headers={**UA, **(headers or {})}), timeout=timeout) as r:
                return r.read()
        except Exception as e:                                  # noqa: BLE001
            last = e
            time.sleep(2 + 3 * k)
    raise last


class RangeFile(io.RawIOBase):
    """Read-only file object over HTTP range requests, cached in blocks of 256 kB."""
    BLOCK = 1 << 18

    def __init__(self, url: str, size: int):
        self.url, self.size, self.pos, self.blocks, self.fetched = url, size, 0, {}, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + off
        return self.pos

    def preload(self, n: int) -> None:
        data = get(self.url, {"Range": f"bytes=0-{n - 1}"}, 300)
        assert len(data) == n, (len(data), n)
        for i in range(0, n, self.BLOCK):
            self.blocks[i // self.BLOCK] = data[i:i + self.BLOCK]
        self.fetched += n

    def readinto(self, b):
        want = min(len(b), self.size - self.pos)
        done = 0
        while done < want:
            blk, off = divmod(self.pos, self.BLOCK)
            if blk not in self.blocks:
                a = blk * self.BLOCK
                z = min(a + self.BLOCK, self.size) - 1
                data = get(self.url, {"Range": f"bytes={a}-{z}"})
                assert len(data) == z - a + 1
                self.blocks[blk] = data
                self.fetched += len(data)
            take = min(want - done, len(self.blocks[blk]) - off)
            b[done:done + take] = self.blocks[blk][off:off + take]
            self.pos += take
            done += take
        return done


def trujillo() -> None:
    import h5py
    out = Path(load_config()["paths"]["data_root"]) / "zenodo_4751759_trujillo2019"
    out.mkdir(exist_ok=True)
    rec = json.loads(get("https://zenodo.org/api/records/4751759"))
    files = [f for f in rec["files"] if any(d in f["key"] for d in DAYS)]
    manifest = {"source": "https://doi.org/10.5281/zenodo.4751759", "licence": rec["metadata"].get("license", {}).get("id"), "retrieved": time.strftime("%Y-%m-%d"),
                "how": "HTTP range requests; only the variables 'spikes' (wells 5-12), 'spike_cnt' and 't_s' were read; the whole files were not downloaded and their MD5 was not checked",
                "files": []}
    for f in sorted(files, key=lambda v: v["key"]):
        target = out / (f["key"][:-4] + "_spikes.npz")
        entry = {"key": f["key"], "size": f["size"], "checksum": f["checksum"], "url": f["links"]["self"]}
        if not target.exists():
            rf = RangeFile(f["links"]["self"], f["size"])
            rf.preload(8 << 20)
            with h5py.File(rf, "r") as h:
                names = list(h.keys())
                cells, cnt, ts = h["spikes"][:], h["spike_cnt"][:], h["t_s"]
                arrays = {"duration_s": np.float64(ts[-1, -1] - ts[0, 0]), "start_s": np.float64(ts[0, 0]), "spike_cnt": np.asarray(cnt)}
                for w in WELLS:
                    for c in range(1, 65):
                        obj = h[cells[c - 1, w - 1]]
                        v = np.array([], dtype=np.int32) if np.any(obj.attrs.get("MATLAB_empty", 0)) else np.asarray(obj[:], dtype=np.int32).ravel()
                        assert len(v) == int(cnt[c - 1, w - 1]), (f["key"], w, c, len(v), cnt[c - 1, w - 1])
                        arrays[f"w{w:02d}c{c:02d}"] = v
            np.savez_compressed(target, **arrays)
            entry.update({"variables": names, "bytes_fetched": rf.fetched})
            print(f"{f['key']}: {names}; cells {cells.shape}; duration {float(arrays['duration_s']):.1f} s; fetched {rf.fetched / 1e6:.1f} MB of {f['size'] / 1e9:.2f} GB", flush=True)
        z = np.load(target)
        entry.update({"duration_s": float(z["duration_s"]), "spikes_wells_5_12": int(sum(z[k].size for k in z.files if k.startswith("w"))), "sha256_npz": hashlib.sha256(target.read_bytes()).hexdigest()})
        manifest["files"].append(entry)
    script = get("https://raw.githubusercontent.com/voytekresearch/OscillatoryOrganoids/5e36f870d3021f0108e8d5e61306a33ef3a9f849/analysis/corticoid_figures.m")
    (out / "authors_corticoid_figures.m.txt").write_bytes(script)
    manifest["authors_script"] = {"url": "github.com/voytekresearch/OscillatoryOrganoids @ 5e36f870d3021f0108e8d5e61306a33ef3a9f849, analysis/corticoid_figures.m", "sha256": hashlib.sha256(script).hexdigest()}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("trujillo:", [(e["key"], round(e["duration_s"], 1), e["spikes_wells_5_12"]) for e in manifest["files"]])


def bsdtar() -> str:
    """A tar that reads RAR archives: bsdtar (libarchive). It is the tar.exe of Windows and the tar of macOS; on Linux
    it comes with the package libarchive-tools. GNU tar cannot unpack the archive."""
    import os
    import shutil
    system = Path(os.environ.get("SystemRoot", "")) / "System32" / "tar.exe"
    return shutil.which("bsdtar") or (str(system) if system.is_file() else "tar")


def gladkov() -> None:
    out = Path(load_config()["paths"]["data_root"]) / "gladkov2018_osf_eaf7k"
    out.mkdir(exist_ok=True)
    rar = out / "LongSuperburst.rar"
    if not rar.exists():
        rar.write_bytes(get("https://osf.io/download/yu8zc/", timeout=600))
    sha = hashlib.sha256(rar.read_bytes()).hexdigest()
    raw = out / "unpacked"
    if not raw.exists():
        raw.mkdir()
        subprocess.run([bsdtar(), "-xf", str(rar), "-C", str(raw)], check=True)
    node = json.loads(get("https://api.osf.io/v2/nodes/eaf7k/?embed=license"))
    lic = (((node.get("data", {}).get("embeds", {}) or {}).get("license", {}) or {}).get("data", {}) or {}).get("attributes", {}).get("name")
    manifest = {"source": "https://osf.io/eaf7k/ (file LongSuperburst.rar, https://osf.io/download/yu8zc/)", "paper": "10.1371/journal.pone.0192468", "licence": lic, "retrieved": time.strftime("%Y-%m-%d"),
                "sha256_rar": sha, "size_rar": rar.stat().st_size, "files": []}
    for f in sorted(raw.rglob("*.txt")):
        a = np.loadtxt(f, usecols=(0, 1))
        name = "culture_" + "".join(ch for ch in f.stem if ch.isdigit())
        np.savez_compressed(out / f"{name}.npz", time_ms=a[:, 0], channel=a[:, 1].astype(int))
        manifest["files"].append({"file": f.name, "npz": name + ".npz", "spikes": int(len(a)), "t_min_ms": float(a[:, 0].min()), "t_max_ms": float(a[:, 0].max()), "channels": int(len(np.unique(a[:, 1])))})
        print(f.name, manifest["files"][-1], flush=True)
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("gladkov: licence", lic, "; rar sha256", sha[:16], "; files", len(manifest["files"]))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    for name in sys.argv[1:] or ["trujillo", "gladkov"]:
        {"trujillo": trujillo, "gladkov": gladkov}[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
