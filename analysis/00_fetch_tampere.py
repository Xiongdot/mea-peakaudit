#!/usr/bin/env python
"""Fetch the annexed spike files of the Tampere pharmacology plates from G-Node GIN.

The git clone of the repository holds only pointers for large files; each pointer names the content
by size and MD5 (git-annex key "MD5-s<size>--<md5>"). This script downloads the content over HTTPS
and verifies both, so the local copy is provably the published file.

    python -I analysis/00_fetch_tampere.py            # baseline + post spike files of both plates
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netresp.config import data_path                      # noqa: E402
from netresp.io import tampere                            # noqa: E402

RAW = "https://gin.g-node.org/NeuroGroup_TUNI/Comparative_MEA_dataset/raw/master/"
UA = "netresp-data-fetch/0.1"


def annex_key(pointer_file: Path) -> tuple[int, str]:
    text = pointer_file.read_text(encoding="utf-8", errors="replace").strip()
    m = re.search(r"MD5-s(\d+)--([0-9a-f]{32})", text)
    if not m:
        raise ValueError(f"{pointer_file} is not a git-annex pointer: {text[:80]!r}")
    return int(m.group(1)), m.group(2)


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(rel: Path) -> None:
    repo = data_path("tampere_repo")
    dest = data_path("tampere_files") / rel
    size, md5 = annex_key(repo / rel)
    if dest.exists() and dest.stat().st_size == size and md5sum(dest) == md5:
        print(f"ok (cached)   {size / 1e6:7.1f} MB  {rel.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = RAW + rel.as_posix()
    with requests.get(url, stream=True, timeout=120, headers={"User-Agent": UA}) as r:
        r.raise_for_status()
        with open(dest, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
    got_size, got_md5 = dest.stat().st_size, md5sum(dest)
    if got_size != size or got_md5 != md5:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"checksum mismatch for {rel}: size {got_size} vs {size}, md5 {got_md5} vs {md5}")
    print(f"ok (verified) {size / 1e6:7.1f} MB  {rel.name}")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    for dataset in tampere.PLATES:
        for stage in ("baseline", "post"):
            rel = tampere._stage_dir(dataset, stage, Path(".")) / f"{tampere._label(dataset, stage)}_spikes.csv"
            fetch(rel)
    return 0


if __name__ == "__main__":
    sys.exit(main())
