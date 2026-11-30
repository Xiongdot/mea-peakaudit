#!/usr/bin/env python
"""Write or check MANIFEST.sha256, the list of SHA-256 digests of every file of the release.

    python tools/make_manifest.py            # write MANIFEST.sha256
    python tools/make_manifest.py --check    # verify it (same test as `sha256sum -c MANIFEST.sha256`)

Listed are the files that make up the release: code, configuration, documentation, the derived inputs, the frozen
tables and the figure files of the paper. Not listed: the manifest itself, version-control data, raw recordings and
everything the code writes (working copies, caches, reproduced outputs, virtual environments).

The digests are those of the files with LF line ends. `.gitattributes` keeps text files that way on every platform.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "MANIFEST.sha256"
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "reproduced", "cache", "build", "dist", ".idea", ".vscode", "calibration_out"}
SKIP_PREFIXES = ("results/work/", "figures/out/", "data/raw/")
KEEP = {"data/raw/README.md"}


def files() -> list:
    out = []
    for f in sorted(ROOT.rglob("*")):
        rel = f.relative_to(ROOT).as_posix()
        if not f.is_file() or f == MANIFEST or set(f.relative_to(ROOT).parts[:-1]) & SKIP_DIRS or any(part.endswith(".egg-info") for part in f.relative_to(ROOT).parts):
            continue
        if rel.startswith(SKIP_PREFIXES) and rel not in KEEP:
            continue
        if f.suffix in (".pyc", ".pyo") or f.name in (".DS_Store", "Thumbs.db"):
            continue
        out.append(rel)
    return out


def digest(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def main() -> int:
    if "--check" in sys.argv[1:]:
        bad = 0
        lines = MANIFEST.read_text(encoding="utf-8").splitlines()
        for line in lines:
            want, rel = line.split("  ", 1)
            if not (ROOT / rel).is_file():
                print(f"{rel}: MISSING")
                bad += 1
            elif digest(rel) != want:
                print(f"{rel}: FAILED")
                bad += 1
        listed = {line.split("  ", 1)[1] for line in lines}
        extra = [rel for rel in files() if rel not in listed]
        for rel in extra:
            print(f"{rel}: not in the manifest")
        print(f"{len(lines) - bad} of {len(lines)} files verified; {len(extra)} files of the release are not listed")
        return 1 if bad or extra else 0
    names = files()
    with MANIFEST.open("w", encoding="utf-8", newline="\n") as fh:
        for rel in names:
            fh.write(f"{digest(rel)}  {rel}\n")
    print(f"{len(names)} files listed in {MANIFEST.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
