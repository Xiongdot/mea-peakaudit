"""Loaders for two public paired datasets added in round 8 (both fetched by scripts/121_r8_fetch_public.py).

organoids()  DANDI 001603, version 0.260923.0623 (van der Molen et al., Nat Neurosci 2026): curated, sorted
             spike times of mouse cortical organoids on high-density arrays; for MO10, MO11, MO13 and MO14 a
             baseline file and a gabazine file exist (MO12 has no baseline). Units carry a position; all units
             at one position are pooled into one "electrode" named "<x>_<y>". The recorded time is taken as
             the last spike time of the file (the files give no explicit duration).
retina()     Hennig et al. 2011 (J Neurosci), Retinal Wave Repository: two developing mouse retinas (P5, P9)
             on 60-electrode arrays, each with control and bicuculline 10 uM on day 1 and bicuculline and wash
             on day 2. Retinal waves travel across the array: the natural counter-example for any rule that
             asks many electrodes to fire together.

Both are open data; every use is entered in protocol/data_use_log.csv.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np

from ..config import load_config
from ..data import Recording


def _root() -> Path:
    return Path(load_config()["paths"]["data_root"])


def organoids() -> Dict[str, Dict[str, Recording]]:
    import h5py
    out: Dict[str, Dict[str, Recording]] = {}
    for p in sorted((_root() / "dandi_001603").glob("*.nwb")):
        with h5py.File(p, "r") as f:
            ident = f["identifier"][()]
            ident = ident.decode() if isinstance(ident, bytes) else str(ident)
            subject, phase = ident.split("_")[0], ident.split("_")[1]
            if phase not in ("BASE", "GABAZINE"):
                continue
            t = f["units/spike_times"][()]
            idx = f["units/spike_times_index"][()]
            x, y = f["units/x_pos"][()], f["units/y_pos"][()]
        trains: Dict[str, list] = {}
        start = 0
        dropped = 0
        for k, end in enumerate(idx):
            if np.isfinite(x[k]) and np.isfinite(y[k]):              # a few units have no position: left out
                s = t[start:end]
                trains.setdefault(f"{x[k]:.1f}_{y[k]:.1f}", []).append(s[np.isfinite(s)])
            else:
                dropped += int(end - start)
            start = end
        tr = {k: np.sort(np.concatenate(v)) for k, v in trains.items()}
        stage = "baseline" if phase == "BASE" else "post"
        out.setdefault(subject, {})[stage] = Recording("organoid_001603", subject, stage, "Gabazine", tr, 0.0, float(np.ceil(np.nanmax(t) * 100) / 100),
                                                       {"file": p.name, "units": int(len(idx)), "spikes_without_position": dropped})
    return {k: v for k, v in out.items() if len(v) == 2}


def retina() -> Dict[str, Dict[str, Recording]]:
    import h5py
    out: Dict[str, Dict[str, Recording]] = {}
    for p in sorted((_root() / "hennig2011_retina").glob("*.h5")):
        age = "P5" if "_P5_" in p.name else "P9"
        cond = "_".join(p.stem.split("_")[-2:])                     # control_day1, bic_day1, bic_day2, wash_day2
        with h5py.File(p, "r") as f:
            spikes, n, pos = f["spikes"][()], f["sCount"][()], f["epos"][()]
            dur = float(f["summary/duration"][()])
        trains, start = {}, 0
        for k, c in enumerate(n):
            trains[f"{pos[0, k]:.0f}_{pos[1, k]:.0f}"] = np.sort(spikes[start:start + c])
            start += c
        t0 = float(min(v[0] for v in trains.values() if v.size))
        out.setdefault(age, {})[cond] = Recording("hennig2011_retina", age, "baseline" if cond == "control_day1" else "post", cond, trains, np.floor(t0), np.floor(t0) + dur if dur < 1e5 else float(spikes.max()),
                                                  {"file": p.name})
    return out
