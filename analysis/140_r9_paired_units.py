#!/usr/bin/env python
"""Round 9, extension 1: the calibration on recordings made before and after a treatment in the same unit. (discovery)

For every paired unit (Tampere hPSC and rat wells with gabazine or vehicle; four mouse organoids with gabazine; five
Ciba chips with bicuculline): network events per minute, peaks per minute reported (O) and expected with one rise
and fall per event (E, one-hump reference) before and after, at filter SD 20 and 40 ms - and their ratios after /
before. The question a screen would ask: how much of the change in the peak count is the change the events' length
and density give anyway?

    python -I analysis/140_r9_paired_units.py run show
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netresp import calibrate as cal, peaknull as pn, waves as wv  # noqa: E402
from netresp.config import project_path                         # noqa: E402

OUT = project_path("results", "round9")
SEED = 20261206


def one(args):
    group, unit, stage, rec, el, seed = args
    rng = np.random.default_rng(seed)
    det = pn.Detector()
    rows = []
    halves = wv.halves(el)
    for swap, (a, b) in enumerate((halves, halves[::-1])):
        if len(a) < 3:
            continue
        for r in pn.calibrate_half(wv.binned(rec, a, det.bin_s), wv.binned(rec, b, det.bin_s), rng, (2, 4), det, 100, min_events=4, with_readout=False):
            rows.append({"group": group, "unit": unit, "stage": stage, "swap": swap, "minutes": rec.duration / 60.0, **r})
    return rows


def jobs():
    from netresp.io import ciba, paired_public, tampere
    out, k = [], 0
    for prep, lab in (("tampere_hpsc", "hPSC"), ("tampere_rat", "rat")):
        pre, post = tampere.load_stage(prep, "baseline"), tampere.load_stage(prep, "post")
        for w in sorted(pre):
            if pre[w].condition not in ("Gabazine", "Control"):
                continue
            el = cal.choose(pre[w], 6)
            if len(el) < 8:
                continue
            for stage, rec in (("pre", pre[w]), ("post", post[w])):
                k += 1
                out.append((f"{lab}, {'gabazine' if pre[w].condition == 'Gabazine' else 'vehicle'}", f"{lab}|{w}", stage, rec, el, SEED + k))
    for name, pair in paired_public.organoids().items():
        el = cal.choose(pair["baseline"], 8)
        for stage, rec in (("pre", pair["baseline"]), ("post", pair["post"])):
            k += 1
            out.append(("mouse organoids, gabazine", name, stage, rec, el, SEED + k))
    for chip, pair in ciba.load().items():
        el = cal.choose(pair["baseline"], 8, min_rate=0.1)
        for stage, rec in (("pre", pair["baseline"]), ("post", pair["post"])):
            k += 1
            out.append(("Ciba chips, bicuculline", chip, stage, rec, el, SEED + k))
    return out


def run() -> None:
    rows = []
    with ProcessPoolExecutor(6) as pool:
        for r in pool.map(one, jobs()):
            rows += r
    pd.DataFrame(rows).to_csv(OUT / "p_paired_units.csv", index=False)


def show() -> None:
    t = pd.read_csv(OUT / "p_paired_units.csv")
    for sg in (20, 40):
        d = t[t.sigma_ms == sg].copy()
        d["ok"] = d.status == "ok"
        for c in ("O", "E", "E native"):
            if c not in d:
                d[c] = np.nan
        u = d.groupby(["group", "unit", "stage"], sort=False).agg(ok=("ok", "all"), starts=("starts per min", "mean"), O=("O", "mean"), E=("E", "mean"), En=("E native", "mean"), minutes=("minutes", "first")).reset_index()
        for c in ("O", "E", "En"):
            u[c] = u[c] / u.minutes
        p = u.pivot(index=["group", "unit"], columns="stage")
        res = pd.DataFrame({"starts": p[("starts", "post")] / p[("starts", "pre")], "O": p[("O", "post")] / p[("O", "pre")], "E": p[("E", "post")] / p[("E", "pre")], "E native": p[("En", "post")] / p[("En", "pre")],
                            "scored": p[("ok", "pre")] & p[("ok", "post")], "O per min before": p[("O", "pre")]}).reset_index()
        res.to_csv(OUT / f"p_paired_ratios_{sg}ms.csv", index=False)
        print(f"\n== after / before in the same unit, filter SD {sg} ms: network events, peaks reported (O) and peaks expected with one rise and fall (E), all per minute")
        ok = res[res.scored & (res["O per min before"] > 0.5)]
        for g, v in res.groupby("group", sort=False):
            w = ok[ok.group == g]
            line = f"   {g}: {len(v)} units, {len(w)} scored"
            if len(w):
                same = ((w.O > 1) == (w.E > 1)).sum()
                line += (f"; medians: events x{w.starts.median():.2f}, O x{w.O.median():.2f}, E x{w.E.median():.2f} (native x{w['E native'].median():.2f}), O/E after over O/E before x{(w.O / w.E).median():.2f}; "
                         f"E changes in the same direction as O in {same}/{len(w)}; units with |ln(O ratio) - ln(E ratio)| < ln 1.25: {int((np.abs(np.log(w.O / w.E)) < np.log(1.25)).sum())}/{len(w)}")
            print(line)
        print(ok.round(2).to_string(index=False))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ["run", "show"]:
        {"run": run, "show": show}[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
