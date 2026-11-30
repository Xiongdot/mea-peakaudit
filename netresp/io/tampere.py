"""Loader for the Tampere comparative MEA dataset (Kapucu et al. 2022, Sci Data;
G-Node GIN NeuroGroup_TUNI/Comparative_MEA_dataset; CC BY 4.0), pharmacology plates only.

Two 48-well Axion plates (16 electrodes per well), each recorded for 30 min before ("Baseline") and
30 min after ("Pharma") adding one of five drugs or a control:
    tampere_rat   Rat_MEA2,  DIV 22, 42 wells used (7 per treatment)
    tampere_hpsc  hPSC_MEA3, DIV 29, 24 wells used (4 per treatment)
Treatments: Gabazine 30 uM, GABA 10 uM, CNQX 50 uM, D-AP5 50 uM, kainic acid 5 uM, Control.

Files used: <label>_spikes.csv (columns Channel "<well>_<electrode>", Time in seconds),
<label>_expLog.csv (well -> treatment), noisy_electrodes_<plate>.csv.
The authors' pre-computed per-well output tables in the same folders are never read here.

Sealing: stage "post" is sealed until the protocol is frozen (see protocol/sealed.yaml).
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from ..config import data_path
from ..data import Recording

PLATES = {
    "tampere_rat": {"folder": "Rat_MEA2_Pharmacology", "prefix": "Rat_50618_MEA2",
                    "short": "Rat_MEA2", "div": 22, "species": "rat"},
    "tampere_hpsc": {"folder": "hPSC_MEA3_Pharmacology", "prefix": "hPSC_120618_MEA3",
                     "short": "hPSC_MEA3", "div": 29, "species": "human"},
}
STAGE_TAG = {"baseline": "Baseline", "post": "Pharma"}
NOMINAL_DURATION_S = 1800.0          # 30 min per stage (Kapucu et al. 2022, Methods)
TREATMENT_ALIASES = {"DAP5": "D-AP5", "D-AP5": "D-AP5", "KainicAcid": "KainicAcid",
                     "Gabazine": "Gabazine", "GABA": "GABA", "CNQX": "CNQX", "Control": "Control"}
ELECTRODES_PER_WELL = [f"{r}{c}" for r in range(1, 5) for c in range(1, 5)]   # "11".."44"


def _stage_dir(dataset: str, stage: str, root: Path) -> Path:
    p = PLATES[dataset]
    div = f"DIV{p['div']}"
    return (root / "Data" / p["folder"] / f"{p['short']}{STAGE_TAG[stage]}_{div}"
            / f"{p['short']}{STAGE_TAG[stage]}_{div}_spikes_noise_explogs")


def _label(dataset: str, stage: str) -> str:
    p = PLATES[dataset]
    return f"{p['prefix']}{STAGE_TAG[stage]}_DIV{p['div']}"


def treatment_map(dataset: str) -> Dict[str, str]:
    """Well -> treatment, from the post-stage experiment log (metadata; reading it is not unsealing).
    Excluded wells are omitted."""
    path = _stage_dir(dataset, "post", data_path("tampere_repo")) / f"{_label(dataset, 'post')}_expLog.csv"
    out: Dict[str, str] = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            tr = row["Treatment"].strip()
            if tr == "ExcludedWell":
                continue
            out[row["Well"].strip()] = TREATMENT_ALIASES.get(tr, tr)
    return out


def noisy_electrodes(dataset: str, stage: str) -> List[str]:
    """Channels ("<well>_<electrode>") the authors flagged as noisy for this stage."""
    p = PLATES[dataset]
    path = (_stage_dir(dataset, stage, data_path("tampere_repo"))
            / f"noisy_electrodes_{p['short']}{STAGE_TAG[stage]}_DIV{p['div']}.csv")
    if not path.exists():
        return []
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    return [ln for ln in lines[1:] if "_" in ln]          # first line is the DIV header


def spikes_file(dataset: str, stage: str) -> Path:
    """Path of the fetched (annexed) spike file for a stage."""
    rel = _stage_dir(dataset, stage, Path(".")) / f"{_label(dataset, stage)}_spikes.csv"
    return data_path("tampere_files") / rel


def load_stage(dataset: str, stage: str, *, drop_noisy_from: tuple = ("baseline", "post")
               ) -> Dict[str, Recording]:
    """All wells of one plate for one stage -> {well: Recording}.

    Electrodes flagged noisy in ANY of the stages named in `drop_noisy_from` are removed from the
    recording, so that baseline and post recordings of a well always use the same electrode set.
    Electrodes with no spikes are present with empty trains (all 16 positions are always keyed).
    """
    if dataset not in PLATES:
        raise KeyError(dataset)
    path = spikes_file(dataset, stage)
    if not path.exists():
        raise FileNotFoundError(f"{path} — run scripts/00_fetch_tampere.py first")
    df = pd.read_csv(path, dtype={"Channel": "string", "Time": "float64"})
    well = df["Channel"].str.split("_", n=1).str[0]
    elec = df["Channel"].str.split("_", n=1).str[1]
    treat = treatment_map(dataset)
    noisy = set()
    for st in drop_noisy_from:
        noisy.update(noisy_electrodes(dataset, st))
    recs: Dict[str, Recording] = {}
    grouped = df.groupby([well.rename("well"), elec.rename("elec")], sort=True)["Time"]
    per_well: Dict[str, Dict[str, np.ndarray]] = {}
    for (w, e), times in grouped:
        per_well.setdefault(w, {})[e] = np.sort(times.to_numpy(dtype=np.float64))
    for w, condition in sorted(treat.items()):
        trains = {}
        for e in ELECTRODES_PER_WELL:
            if f"{w}_{e}" in noisy:
                continue
            trains[e] = per_well.get(w, {}).get(e, np.empty(0))
        recs[w] = Recording(dataset=dataset, unit=w, stage=stage, condition=condition,
                            trains=trains, t0=0.0, t1=NOMINAL_DURATION_S,
                            meta={"div": PLATES[dataset]["div"], "species": PLATES[dataset]["species"],
                                  "n_electrodes_kept": len(trains),
                                  "noisy_dropped": sorted(x for x in noisy if x.startswith(w + "_"))})
    unknown = sorted(set(per_well) - set(treat))
    if unknown:
        # spikes on wells the experiment log marks as excluded: keep a record, do not load
        for r in recs.values():
            r.meta["spikes_on_excluded_wells"] = unknown
    return recs
