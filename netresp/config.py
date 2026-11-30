"""Paths of the repository.

Raw public recordings are not part of the repository. They are read from ``data/raw`` (see data/SOURCES.md), or from
the folder named by the environment variable ``MEA_PEAKAUDIT_DATA``.

Result tables come in two trees:

``results/frozen``  the tables behind the paper. Nothing in the code writes there; MANIFEST.sha256 lists them.
``results/work``    a working copy, created from ``results/frozen`` the first time a script asks for a results path.
                    Analysis scripts read their inputs from it and write their outputs to it, so a recomputation never
                    touches the frozen tables. ``python reproduce_core.py compare`` reports the differences.
"""
from __future__ import annotations

import os
import shutil
from functools import lru_cache
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FROZEN = PROJECT_ROOT / "results" / "frozen"
WORK = PROJECT_ROOT / "results" / "work"


@lru_cache(maxsize=1)
def load_config() -> dict:
    """configs/paths.yaml with ``paths.data_root`` resolved to an absolute folder."""
    with open(PROJECT_ROOT / "configs" / "paths.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    root = Path(os.environ.get("MEA_PEAKAUDIT_DATA") or cfg["paths"]["data_root"])
    cfg["paths"]["data_root"] = str(root if root.is_absolute() else PROJECT_ROOT / root)
    return cfg


def data_path(key: str) -> Path:
    """Folder of a data set named in configs/paths.yaml (relative to the data root)."""
    cfg = load_config()["paths"]
    return Path(cfg["data_root"]) / cfg[key]


@lru_cache(maxsize=1)
def work_results() -> Path:
    """The working copy of the result tables. Every frozen table that has no working copy yet is copied (once per
    process); tables that a script has already rewritten are left as they are."""
    for src in FROZEN.rglob("*"):
        dst = WORK / src.relative_to(FROZEN)
        if not src.is_file() or dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f"{dst.name}.{os.getpid()}.tmp")
        shutil.copyfile(src, tmp)
        try:
            os.replace(tmp, dst)
        except OSError:                                             # a worker process copied the same file first
            tmp.unlink(missing_ok=True)
    return WORK


def project_path(*parts: str) -> Path:
    """A path inside the repository. Paths that begin with ``results`` point into the working copy."""
    if parts and parts[0] == "results":
        return work_results().joinpath(*parts[1:])
    return PROJECT_ROOT.joinpath(*parts)
