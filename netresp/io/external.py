"""Two external public datasets used in round 9 as material the method was not developed on.

`trujillo()`  Trujillo et al. 2019 (Cell Stem Cell, 10.1016/j.stem.2019.08.002), human cortical organoids on
              12-well plates with 64 electrodes per well; data at 10.5281/zenodo.4751759 (CC-BY-4.0). Only the two
              recording days with a drug map are fetched (scripts/134_r9_fetch_external.py): 2016-12-17 ("6
              months" in the authors' figure script) and 2017-02-07 ("8 months"), each about four minutes before
              and after the drugs. Spikes are multi-unit, stored as sample indices at 12.5 kHz (1-based).
              Drug map from the authors' script corticoid_figures.m (lines 563-595, commit 5e36f870): wells 8 and
              12 bicuculline on both days; 7 and 11 CNQX+AP5; day 1: 5, 6, 9, 10 control; day 2: 5, 9 control and
              6, 10 baclofen. Wells 1-4 hold no organoid. The same wells were recorded on both days: two days of
              one well are not two cultures.
`gladkov()`   Gladkov et al. 2018 (PLoS ONE, 10.1371/journal.pone.0192468), six hippocampal cultures with long
              superbursts; rasters at osf.io/eaf7k (no licence stated on the project page). Times in ms.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np

from ..config import load_config
from ..data import Recording

FS_TRUJILLO = 12500.0
DAYS = {"161217": "6 months", "170207": "8 months"}


def drug(day: str, well: int) -> str:
    if well in (8, 12):
        return "BIC"
    if well in (7, 11):
        return "CNQX+AP5"
    if day == "170207" and well in (6, 10):
        return "baclofen"
    return "control"


def trujillo() -> Dict[str, Dict[int, Dict[str, Recording]]]:
    """{day: {well: {"pre": Recording, "post": Recording}}}; electrodes "01".."64"."""
    root = Path(load_config()["paths"]["data_root"]) / "zenodo_4751759_trujillo2019"
    out: Dict[str, Dict[int, Dict[str, Recording]]] = {}
    for day in DAYS:
        for stage, name in (("pre", f"LFP_Sp_{day}_spikes.npz"), ("post", f"LFP_Sp_{day}_Drugs_spikes.npz")):
            z = np.load(root / name, allow_pickle=False)
            dur = float(z["duration_s"])
            for w in range(5, 13):
                tr = {f"{c:02d}": np.sort((z[f"w{w:02d}c{c:02d}"].astype(float) - 1.0) / FS_TRUJILLO) for c in range(1, 65)}
                out.setdefault(day, {}).setdefault(w, {})[stage] = Recording("trujillo2019", f"{day}|{w}", stage, drug(day, w), tr, 0.0, dur, {"day": day, "age": DAYS[day], "well": w})
    return out


def gladkov() -> Dict[str, Recording]:
    """{culture: Recording}; time runs from the first to the last spike of the file."""
    root = Path(load_config()["paths"]["data_root"]) / "gladkov2018_osf_eaf7k"
    out = {}
    for f in sorted(root.glob("culture_*.npz"), key=lambda p: int(p.stem.split("_")[1])):
        z = np.load(f, allow_pickle=False)
        t, ch = z["time_ms"] / 1000.0, z["channel"]
        t0 = float(t.min())
        tr = {f"{int(c):02d}": np.sort(t[ch == c] - t0) for c in np.unique(ch)}
        out[f.stem.split("_")[1]] = Recording("gladkov2018", f.stem, "single", "none", tr, 0.0, float(t.max() - t0), {})
    return out
