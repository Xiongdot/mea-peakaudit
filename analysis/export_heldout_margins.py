"""Export the already-defined held-out thresholds from the frozen Round 10 challenge.

Run with python analysis/export_heldout_margins.py [workers].
The seed, insertions and calibration calls are the original ones. The frozen
tables are not written. The export is checked against every frozen background call.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import importlib.util
import sys

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from netresp.config import project_path  # noqa: E402
DATA = project_path("results", "paper")         # working copy; d_challenge_real.csv is read from round10
spec = importlib.util.spec_from_file_location("round10_challenge", PROJECT / "analysis" / "150_r10_challenge.py")
round10 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(round10)
challenge = round10.ch
KEYS = ["background", "well", "version", "depth", "sigma_ms"]
NUMBERS = ["readout contrast", "readout hump", "readout pairs"]


def run(job):
    group, unit, recording, electrodes, seed = job
    condition = {"background": group, "well": unit}
    base = challenge.readings(recording, electrodes, seed)
    output, directions = [], []
    for version, depth in [("untouched", 0.), ("A", 0.), ("B", .2), ("C", .2), ("B", .4), ("C", .4)]:
        if version == "untouched":
            rows = base
        else:
            inserted, _ = challenge.write_tail(recording, electrodes, version, seed, depth=depth)
            rows = challenge.readings(inserted, electrodes, seed)
        key = {**condition, "version": version, "depth": depth}
        for sigma in (20, 40):
            values = challenge.decide(rows, None if version == "untouched" else base, sigma)
            output.append({**key, "sigma_ms": sigma, **values})
        for row in rows:
            directions.append({
                **key, "sigma_ms": row["sigma_ms"], "half": row["half"], "label": row.get("readout label","not scorable"),
                **{name: row.get(name, np.nan) for name in NUMBERS + ["readout hump hi"]},
            })
    return output, directions


def main():
    frozen = pd.read_csv(project_path("results", "round10", "d_challenge_real.csv"))
    selected = frozen.loc[
        (frozen.sigma_ms == 20) & frozen.version.eq("untouched") & frozen["other half"].ne("yes"),
        ["background", "well"],
    ]
    keys = set(selected.itertuples(index=False, name=None))
    assert len(keys) == 47
    jobs = [job for job in round10.real_jobs() if tuple(job[:2]) in keys]
    assert len(jobs) == 47
    rows, raw = [], []
    workers = int(sys.argv[1]) if len(sys.argv)>1 else 6
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (well, dirs) in enumerate(pool.map(run, jobs), start=1):
            rows.extend(well)
            raw.extend(dirs)
            print(f"{i}/47 {well[0]['well']}", flush=True)
    checked = pd.DataFrame(rows).merge(frozen, on=KEYS, suffixes=("_replay", "_frozen"), validate="one_to_one")
    assert len(checked)==564
    for key in NUMBERS + ["O/E one hump", "peaks per min (ratio)"]:
        np.testing.assert_allclose(checked[key+"_replay"], checked[key+"_frozen"], atol=1e-8, rtol=1e-7, equal_nan=True)
    for key in ("other half", "one hump", "peaks per min"):
        pd.testing.assert_series_equal(
            checked[key+"_replay"].fillna("missing"), checked[key+"_frozen"].fillna("missing"), check_names=False
        )
    raw = pd.DataFrame(raw)
    assert raw.shape[0]==2*len(checked)
    raw["scorable"] = raw.label.ne("not scorable")
    raw["threshold"] = np.maximum(raw["readout hump hi"], raw["readout hump"] + .10)
    raw["margin"] = (raw["readout contrast"] - raw["threshold"]).where(raw.scorable)
    assert np.isfinite(raw.loc[raw.scorable, "margin"]).all()
    well = raw.groupby(KEYS, as_index=False).agg(
        margin=("margin","min"), both_scorable=("scorable","all")
    )
    well["margin"] = well.margin.where(well.both_scorable)
    well["call"] = np.where(~well.both_scorable, "abstain", np.where(well.margin.gt(0), "yes", "no"))
    truth = well.merge(frozen[KEYS + ["other half","density"]], on=KEYS, validate="one_to_one")
    assert len(truth)==564 and truth.call.eq(truth["other half"]).all()
    raw.to_csv(DATA/"fig4b_reference_by_assignment.csv",index=False)
    truth.drop(columns="other half").to_csv(DATA/"heldout_margins.csv",index=False)
    print("Verified all 564 background-version-width calls and the frozen contrasts.",flush=True)


if __name__ == "__main__":
    main()

