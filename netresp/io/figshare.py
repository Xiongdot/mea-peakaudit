"""Loader for the Figshare 27110542 recordings (Vinogradov et al.; mouse cortical cultures, 24-well
plates with 12 electrodes per well, two cultures recorded on DIV 17 and DIV 18).

Development data: these two plates were explored extensively while the method was built. Wells are
either bicuculline (40 uM) or control - different wells, no before/after pairing. The treatment
label is NOT in the files; it is the authors' well map (A2-A6, B2-B6 = bicuculline), so treatment
is confounded with plate position.
"""
from __future__ import annotations

import pickle
from typing import Dict, List

import numpy as np
import pandas as pd

from ..config import data_path, project_path
from ..data import Recording

DATASET = "figshare"
FILES = {17: "day17_potassium4.2_spikes.csv", 18: "day18_potassium4.2_spikes2.csv"}
BIC_WELLS = {"A2", "A3", "A4", "A5", "A6", "B2", "B3", "B4", "B5", "B6"}


def _parse(day: int) -> Dict[str, Dict[str, np.ndarray]]:
    path = data_path("figshare_dir") / FILES[day]
    wells: Dict[str, Dict[str, List[np.ndarray]]] = {}
    # columns by position: 0 = Channel ID, 3 = Well Label, 9 = Timestamp in microseconds
    for chunk in pd.read_csv(path, usecols=[0, 3, 9], header=0, names=["ch", "well", "t"], encoding="latin-1",
                             dtype={"ch": "int32", "well": "category", "t": "int64"}, chunksize=4_000_000):
        for (well, ch), g in chunk.groupby(["well", "ch"], observed=True):
            wells.setdefault(str(well), {}).setdefault(str(ch), []).append(g["t"].to_numpy() * 1e-6)
    return {w: {c: np.sort(np.concatenate(v)) for c, v in d.items()} for w, d in wells.items()}


def load(refresh: bool = False) -> List[Recording]:
    """One Recording per well and day; `condition` is "BIC" or "Control"; `unit` is "<day>|<well>"."""
    cache = project_path("cache", "figshare_wells.pkl")
    if cache.exists() and not refresh:
        with open(cache, "rb") as fh:
            raw = pickle.load(fh)
    else:
        raw = {day: _parse(day) for day in FILES}
        cache.parent.mkdir(exist_ok=True)
        with open(cache, "wb") as fh:
            pickle.dump(raw, fh, protocol=pickle.HIGHEST_PROTOCOL)
    recs = []
    for day, wells in raw.items():
        t0 = min(t[0] for d in wells.values() for t in d.values() if t.size)
        t1 = max(t[-1] for d in wells.values() for t in d.values() if t.size)
        for well, trains in sorted(wells.items()):
            recs.append(Recording(dataset=DATASET, unit=f"{day}|{well}", stage="single",
                                  condition="BIC" if well in BIC_WELLS else "Control",
                                  trains=trains, t0=float(t0), t1=float(t1), meta={"day": day, "well": well}))
    return recs
