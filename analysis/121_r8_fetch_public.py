#!/usr/bin/env python
"""Round 8: fetch two public paired datasets named in the round-7 review (no account, no personal data sent).

  organoid   DANDI 001603, version 0.260923.0623 (van der Molen et al., Nat Neurosci 2026): the curated
             spike-time NWB files of the mouse cortical organoids MO10-MO14 (about 300 MB)
  retina     Hennig et al. 2011 (J Neurosci), Retinal Wave Repository, github.com/sje30/waverepo at commit
             a1be18b9: eight HDF5 files of two developing mouse retinas (control, bicuculline, wash)

Files go to <data_root>/dandi_001603/ and <data_root>/hennig2011_retina/ with a manifest of sizes and SHA-256.

    python -I analysis/121_r8_fetch_public.py organoid retina
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netresp.config import load_config      # noqa: E402

UA = {"User-Agent": "python-urllib"}


def get(url: str, timeout: int = 60) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


def save(url: str, path: Path, size: int | None = None) -> None:
    if path.exists() and (size is None or path.stat().st_size == size):
        return
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(path, "wb") as fh:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            fh.write(b)


def manifest(folder: Path, extra: dict) -> None:
    rows = []
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.name != "MANIFEST.json":
            rows.append({"file": p.name, "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    (folder / "MANIFEST.json").write_text(json.dumps({**extra, "files": rows}, indent=1), encoding="utf-8")
    print(folder.name, len(rows), "files", sum(r["bytes"] for r in rows), "bytes", flush=True)


def organoid(root: Path) -> None:
    out = root / "dandi_001603"
    out.mkdir(exist_ok=True)
    url = "https://api.dandiarchive.org/api/dandisets/001603/versions/0.260923.0623/assets/?page_size=100"
    rows = []
    while url:
        j = json.loads(get(url))
        rows += j["results"]
        url = j.get("next")
    keep = [r for r in rows if r["path"].split("/")[0] in {f"sub-MO{i}" for i in range(10, 15)} and "_ecephys" not in r["path"]]
    for r in keep:
        b = r["blob"]
        save(f"https://dandiarchive.s3.amazonaws.com/blobs/{b[:3]}/{b[3:6]}/{b}", out / r["path"].split("/")[1], r["size"])
        print(r["path"], r["size"], flush=True)
    manifest(out, {"source": "DANDI 001603 version 0.260923.0623", "assets": [{k: r[k] for k in ("asset_id", "blob", "path", "size")} for r in keep]})


def retina(root: Path) -> None:
    out = root / "hennig2011_retina"
    out.mkdir(exist_ok=True)
    sha = "a1be18b93979fa2861c8e206472b57500bb7fb92"
    tree = json.loads(get(f"https://api.github.com/repos/sje30/waverepo/git/trees/{sha}?recursive=1"))
    files = [x for x in tree["tree"] if "hennig2011" in x["path"].lower() and x["path"].endswith((".h5", ".hdf5", ".txt", ".csv", ".md"))]
    for x in files:
        save(f"https://raw.githubusercontent.com/sje30/waverepo/{sha}/{x['path']}", out / x["path"].split("/")[-1], x.get("size"))
        print(x["path"], x.get("size"), flush=True)
    manifest(out, {"source": f"github.com/sje30/waverepo at {sha}, hdf5/Hennig2011"})


def main() -> int:
    root = Path(load_config()["paths"]["data_root"])
    for name in sys.argv[1:] or ["organoid", "retina"]:
        {"organoid": organoid, "retina": retina}[name](root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
