#!/usr/bin/env python
"""Rebuild the three small inputs under data/derived from the public Figshare recordings and compare them with the
copies in the repository.

    python analysis/make_derived_inputs.py            # needs data/raw/figshare_27110542 (see data/SOURCES.md)

  fig3_a4_counts.npz        DIV18 well A4: spike counts in 10-ms bins of the twelve electrodes, split into the two
                            alternating halves, with the seed that the census (analysis/133, 154) gave this well
  div18_pooled_1ms.npz      DIV18, first 900 s: spikes of each well pooled over its electrodes, 1-ms bins
  div18_channels_10ms.npz   DIV18, first 900 s: spike counts per electrode in 10-ms bins (12 x 90000 per well; rows in the
                            order of the electrode label)

The rebuilt files go to results/work/derived; nothing under data/derived is written.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from netresp import peaknull as pn, waves as wv  # noqa: E402
from netresp.config import data_path, project_path  # noqa: E402
from netresp.io import figshare  # noqa: E402

DERIVED = ROOT / "data" / "derived"
OUT = project_path("results", "derived")
WELL = "18|A4"


def census_seed(unit: str) -> int:
    """The seed of a well in the census: the base seed of analysis/133 plus its position in the list of recordings."""
    spec = importlib.util.spec_from_file_location("cal133", ROOT / "analysis" / "133_r9_calibrate_wells.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    order = [r.unit for r in figshare.load()]
    return m.SEED + order.index(unit) + 1


def fig3_counts() -> dict:
    rec = next(r for r in figshare.load() if r.unit == WELL)
    a, b = wv.halves(wv.active(rec))
    det = pn.Detector()
    return {"a": wv.binned(rec, a, det.bin_s).astype(np.int32), "b": wv.binned(rec, b, det.bin_s).astype(np.int32), "seed": np.int64(census_seed(WELL)),
            "unit": np.array(WELL), "electrodes_a": np.array(a), "electrodes_b": np.array(b), "bin_s": np.float64(det.bin_s)}


def div18_counts():
    """Counts of the first 900 s of the DIV18 file, with time measured from zero as in the file."""
    path = data_path("figshare_dir") / figshare.FILES[18]
    pooled, channels = {}, {}
    # columns by position: 0 = Channel ID, 1 = Channel Label (position in the well), 3 = Well Label, 9 = Timestamp in microseconds
    for chunk in pd.read_csv(path, usecols=[0, 1, 3, 9], header=0, names=["ch", "label", "well", "t"], encoding="latin-1",
                             dtype={"ch": "int32", "label": "int32", "well": "category", "t": "int64"}, chunksize=4_000_000):
        chunk = chunk[chunk.t < 900_000_000]
        for (well, label), g in chunk.groupby(["well", "label"], observed=True):
            ms = (g.t.to_numpy() // 1000).astype(np.int64)
            pooled.setdefault(str(well), np.zeros(900_000, np.int32))
            pooled[str(well)] += np.bincount(ms, minlength=900_000).astype(np.int32)
            row = channels.setdefault(str(well), {}).setdefault(int(label), np.zeros(90_000, np.int64))
            row += np.bincount(ms // 10, minlength=90_000)
    # rows in the order of the electrode label; the attribution of Table II takes every second row as one half
    stacked = {w: np.stack([d[c] for c in sorted(d)]).astype(np.int16) for w, d in channels.items()}
    return pooled, stacked


def same(found: dict, path: Path) -> bool:
    with np.load(path) as z:
        if set(z.files) != set(found):
            return False
        return all(np.asarray(found[k]).shape == z[k].shape and np.array_equal(np.asarray(found[k]), z[k]) for k in z.files)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    fig3 = fig3_counts()
    pooled, channels = div18_counts()
    ok = True
    for name, found in (("fig3_a4_counts.npz", fig3), ("div18_pooled_1ms.npz", pooled), ("div18_channels_10ms.npz", channels)):
        np.savez_compressed(OUT / name, **found)
        equal = same(found, DERIVED / name)
        ok &= equal
        print(f"{name}: rebuilt from the raw file; arrays {'equal' if equal else 'DIFFER from'} the copy in data/derived")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
