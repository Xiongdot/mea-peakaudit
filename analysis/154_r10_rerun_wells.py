#!/usr/bin/env python
"""Round 10: the 113 development recordings once more, with the additions of this round - the one-hump baseline and
the label of the read-out, the band of the thinned reference in the unit of the observation, the self-check of the
native reference. Same seeds and same order of draws as analysis/133, so every number of round 9 is reproduced and the
new columns stand next to them. (discovery)

    python -I analysis/154_r10_rerun_wells.py run show
"""
from __future__ import annotations

import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netresp import peaknull as pn, waves as wv                 # noqa: E402
from netresp.config import project_path                         # noqa: E402

OUT = project_path("results", "round10")


def m133():
    spec = importlib.util.spec_from_file_location("cal133", project_path("analysis", "133_r9_calibrate_wells.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def one(args):
    group, unit, rec, electrodes, seed = args
    rng = np.random.default_rng(seed)
    det = pn.Detector()
    rows = []
    for swap, (a, b) in enumerate((wv.halves(electrodes), wv.halves(electrodes)[::-1])):
        ca, cb = wv.binned(rec, a, det.bin_s), wv.binned(rec, b, det.bin_s)
        for r in pn.calibrate_half(ca, cb, rng, pn.SIGMAS, det, 200, self_check=np.random.default_rng([seed, swap, 1]), extra_rng=np.random.default_rng([seed, swap, 2])):
            rows.append({"group": group, "unit": unit, "swap": swap, "minutes": rec.duration / 60.0, **r})
        ev = pn.outer_events(np.asarray(ca, float))
        if len(ev) >= 10:
            pn.rule_steps(pn.Native(ca, ev), 4, rng, det, 50)        # keeps the random stream of round 9 for the second half
    return rows


def run() -> None:
    with ProcessPoolExecutor(10) as pool:
        rows = [r for part in pool.map(one, m133().jobs()) for r in part]
    pd.DataFrame(rows).to_csv(OUT / "k_calibration_r10.csv", index=False)


def both(v: pd.Series) -> str:
    v = list(v.astype(str))
    return v[0] if len(set(v)) == 1 else "halves disagree"


def show() -> None:
    t = pd.read_csv(OUT / "k_calibration_r10.csv")
    old = pd.read_csv(project_path("results", "round9", "k_calibration.csv"))
    m = t.merge(old, on=["group", "unit", "swap", "sigma_ms"], suffixes=("", " r9"))
    same = {c: float(np.nanmax(np.abs(m[c] - m[c + " r9"]))) for c in ("O late", "E late", "E native late", "O thin late", "E thin late", "readout contrast") if c + " r9" in m}
    print("== largest absolute difference from the round-9 table (same seeds):", same)
    ok = t[t.status == "ok"].copy()
    ok["native (checked)"] = np.where(ok["native self-check: late"].isin(["more", "fewer"]), "abstained (self-check)", ok["native: late"])
    for sg in (20, 40):
        d = ok[ok.sigma_ms == sg]
        g = d.groupby(["group", "unit"], sort=False)
        u = pd.DataFrame({"one hump": g["one hump: late"].agg(both), "thinned, band of single draws": g["thinned: late"].agg(both), "thinned, band of the mean of 20": g["thinned (unit): late"].agg(both),
                          "native": g["native: late"].agg(both), "native, self-check applied": g["native (checked)"].agg(both), "label": g["readout label"].agg(both),
                          "self-check": g.apply(lambda v: v["native self-check O late"].sum() / max(v["native self-check E late"].sum(), 1e-9)),
                          "check fails": g["native self-check: late"].agg(lambda v: int(v.isin(["more", "fewer"]).sum()))}).reset_index()
        print(f"\n== {sg} ms: recordings stated 'more' (both halves)")
        gg = u.groupby("group", sort=False)
        print(pd.DataFrame({c: gg[c].apply(lambda v: f"{int((v == 'more').sum())}/{len(v)}") for c in ("one hump", "thinned, band of single draws", "thinned, band of the mean of 20", "native", "native, self-check applied")})
              .assign(**{"recordings in which the self-check fails (a half / both halves)": gg["check fails"].apply(lambda v: f"{int((v >= 1).sum())} / {int((v == 2).sum())}"),
                         "self-check, median": gg["self-check"].median().round(2)}).to_string())
        print(f"-- {sg} ms: thinned reference, 'fewer' (both halves): single draws / mean of 20")
        print(pd.DataFrame({c: gg[c].apply(lambda v: f"{int((v == 'fewer').sum())}/{len(v)}") for c in ("thinned, band of single draws", "thinned, band of the mean of 20")}).to_string())
        print(f"-- {sg} ms: label of the read-out on the other half (both halves agree, else 'halves disagree')")
        print(pd.crosstab(u.group, u.label).reindex(index=list(dict.fromkeys(u.group))).to_string())
        print(f"-- {sg} ms: read-out, medians per group (scorable halves): same event, other event, one hump")
        s = d[d["readout label"] != "not scorable"].groupby("group", sort=False)
        print(s[["readout contrast", "readout other event", "readout hump", "readout pairs"]].median().round(2).to_string())


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
    pd.set_option("display.max_columns", 40)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ["run", "show"]:
        {"run": run, "show": show}[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
