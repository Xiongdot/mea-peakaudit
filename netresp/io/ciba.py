"""Loader for the recordings of Ciba et al. 2020 (github.com/ManuelCiba/SynchronyMeasures-Robustness,
GPL-3.0; archive `01_CalcSync/MEA-TS-Data.zip`).

Five rat cortical cultures on 60-electrode arrays; for each chip ten one-minute spike-time files: five
consecutive minutes, a pause of about seven minutes in which 10 uM bicuculline was added, five more.
Spike detection at two thresholds (`MC_Th_Factor_4`, `MC_Th_Factor_5`); the stricter one is used unless
asked otherwise. No vehicle recording.

Each file: `temp.SPIKEZ.TS`, a zero-padded matrix (spikes x 60) of spike times in seconds, and
`temp.SPIKEZ.PREF.EL_NUMS`, the electrode numbers. The five minutes of a period are placed one after the
other with a gap of 0.5 s, so that no event can run across two files; `meta["segments"]` gives the
[start, end) of each minute and `meta["seconds"]` the recorded time (300 s).
"""
from __future__ import annotations

import io
import warnings
import zipfile
from pathlib import Path
from typing import Dict

import numpy as np

from ..config import load_config
from ..data import Recording

DATASET = "ciba2020"
ARCHIVE = "ciba2020_synchrony/MEA-TS-Data.zip"
GAP = 0.5


def _archive() -> Path:
    return Path(load_config()["paths"]["data_root"]) / ARCHIVE


def load(threshold: int = 5) -> Dict[str, Dict[str, Recording]]:
    """{chip: {"baseline": Recording, "post": Recording}}."""
    import scipy.io as sio
    out: Dict[str, Dict[str, Recording]] = {}
    with zipfile.ZipFile(_archive()) as z:
        names = sorted(n for n in z.namelist() if n.endswith("_TS.mat") and f"Th_Factor_{threshold}/" in n)
        chips: Dict[str, list] = {}
        for n in names:
            chips.setdefault(n.split("/")[-2].split("-")[0], []).append(n)
        for chip, files in chips.items():
            files = sorted(files, key=lambda n: n.split("/")[-1])            # time of day is in the file name
            assert len(files) == 10, (chip, len(files))
            for stage, part in (("baseline", files[:5]), ("post", files[5:])):
                trains: Dict[str, list] = {}
                segs = []
                for k, n in enumerate(part):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        m = sio.loadmat(io.BytesIO(z.read(n)), squeeze_me=True, struct_as_record=False)
                    S = m["temp"].SPIKEZ
                    dur = float(S.PREF.rec_dur)
                    off = k * (dur + GAP)
                    segs.append((off, off + dur))
                    ts = np.atleast_2d(np.asarray(S.TS, float))
                    for col, el in enumerate(np.atleast_1d(S.PREF.EL_NUMS)):
                        v = ts[:, col] if ts.shape[1] > col else np.empty(0)
                        v = v[v > 0]
                        trains.setdefault(f"{int(el):02d}", []).append(v + off)
                tr = {e: np.sort(np.concatenate(v)) for e, v in trains.items()}
                out.setdefault(chip, {})[stage] = Recording(DATASET, chip, stage, "BIC 10 uM" if stage == "post" else "none", tr, 0.0, segs[-1][1],
                                                            {"segments": segs, "seconds": sum(b - a for a, b in segs), "threshold_factor": threshold})
    return out
