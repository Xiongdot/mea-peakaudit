#!/usr/bin/env python
"""Round 10: does the same-well reversal in the Tampere hPSC wells (fewer starts, more peaks, and the one-hump
expectation following the peaks) depend on which electrodes are used? (discovery; branch attempt 1)

For every well recorded before and after gabazine or vehicle: the choice of round 9 (twelve electrodes evenly spaced
over those active at baseline, six per half), 24 random choices of twelve of the active electrodes, and all active
electrodes up to sixteen. The same electrodes are used before and after.

    python -I analysis/152_r10_paired_robust.py run show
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

OUT = project_path("results", "round10")
SEED = 20261201


def one(args):
    group, unit, pre, post, choice, el, seed = args
    det = pn.Detector()
    out = {"group": group, "unit": unit, "choice": choice, "electrodes": len(el)}
    for sb in (2.0, 4.0):
        for stage, rec in (("pre", pre), ("post", post)):
            rng = np.random.default_rng([seed, int(sb), stage == "post"])
            a, b = wv.halves(el)
            rows = []
            for x, y in ((a, b), (b, a)):
                rows += pn.calibrate_half(wv.binned(rec, x, det.bin_s), None, rng, (sb,), det, 100, with_native=False, with_readout=False, with_thinned=False)
            ok = all(r.get("status") == "ok" for r in rows)
            minutes = rec.duration / 60.0
            tag = f"{int(10 * sb)} ms {stage}"
            out[f"starts {stage}"] = float(np.mean([r["starts per min"] for r in rows]))
            out[f"O {tag}"] = float(np.mean([r["O"] for r in rows])) / minutes if ok else np.nan
            out[f"E {tag}"] = float(np.mean([r["E"] for r in rows])) / minutes if ok else np.nan
            out[f"s per start {stage}"] = float(np.mean([r["active time (s)"] / max(r["events"], 1) for r in rows])) if ok else np.nan
    return out


def jobs():
    from netresp.io import tampere
    rng = np.random.default_rng(SEED)
    pre, post = tampere.load_stage("tampere_hpsc", "baseline"), tampere.load_stage("tampere_hpsc", "post")
    out = []
    for w in sorted(pre):
        if pre[w].condition not in ("Gabazine", "Control"):
            continue
        act = wv.active(pre[w])
        if len(act) < 12:
            continue
        g = "gabazine" if pre[w].condition == "Gabazine" else "vehicle"
        choices = [("round 9 (12 evenly spaced)", cal.choose(pre[w], 6)), ("all active, up to 16", cal.choose(pre[w], 8))]
        choices += [(f"random 12 #{k + 1}", sorted(rng.choice(act, 12, replace=False).tolist())) for k in range(24)]
        for name, el in choices:
            out.append((g, str(w), pre[w], post[w], name, list(el), len(out) + 1))
    return out


def run() -> None:
    with ProcessPoolExecutor(10) as pool:
        rows = list(pool.map(one, jobs()))
    pd.DataFrame(rows).to_csv(OUT / "v_paired_robust.csv", index=False)


def show() -> None:
    t = pd.read_csv(OUT / "v_paired_robust.csv")
    t["starts x"] = t["starts post"] / t["starts pre"]
    t["s per start x"] = t["s per start post"] / t["s per start pre"]
    for sg in (20, 40):
        t[f"O x {sg}"] = t[f"O {sg} ms post"] / t[f"O {sg} ms pre"]
        t[f"E x {sg}"] = t[f"E {sg} ms post"] / t[f"E {sg} ms pre"]
    print(f"active electrodes at baseline per well: {t.groupby('unit').electrodes.max().to_dict()}")
    for sg in (20, 40):
        print(f"\n== after / before, filter {sg} ms: the two fixed choices, and median [min, max] over 24 random choices of twelve electrodes")
        rows = []
        for (g, u), d in t.groupby(["group", "unit"], sort=False):
            r9 = d[d.choice.str.startswith("round 9")].iloc[0]
            al = d[d.choice.str.startswith("all active")].iloc[0]
            rnd = d[d.choice.str.startswith("random")]
            f = lambda c: f"{rnd[c].median():.2f} [{rnd[c].min():.2f}, {rnd[c].max():.2f}]"          # noqa: E731
            rev = int(((rnd["starts x"] < 1) & (rnd[f"O x {sg}"] > 1)).sum())
            strict = int(((rnd["starts x"] < 0.8) & (rnd[f"O x {sg}"] > 1.25)).sum())
            close = int((np.maximum(rnd[f"O x {sg}"] / rnd[f"E x {sg}"], rnd[f"E x {sg}"] / rnd[f"O x {sg}"]) <= 1.25).sum())
            rows.append({"group": g, "well": u, "starts, round 9": round(r9["starts x"], 2), "peaks, round 9": round(r9[f"O x {sg}"], 2), "expected, round 9": round(r9[f"E x {sg}"], 2),
                         "starts, all": round(al["starts x"], 2), "peaks, all": round(al[f"O x {sg}"], 2), "expected, all": round(al[f"E x {sg}"], 2),
                         "starts, random": f("starts x"), "peaks, random": f(f"O x {sg}"), "expected, random": f(f"E x {sg}"),
                         "starts down and peaks up": f"{rev}/{len(rnd)}", "starts < 0.8 and peaks > 1.25": f"{strict}/{len(rnd)}", "expected within 1.25-fold of peaks": f"{close}/{len(rnd)}"})
        print(pd.DataFrame(rows).to_string(index=False))
        rnd = t[t.choice.str.startswith("random")]
        med = rnd.groupby(["group", "choice"])[["starts x", f"O x {sg}", f"E x {sg}", "s per start x"]].median().groupby("group")
        print("-- group medians (over the four wells) for each random choice: median [min, max] over the 24 choices")
        print(pd.DataFrame({c: med[c].apply(lambda v: f"{v.median():.2f} [{v.min():.2f}, {v.max():.2f}]") for c in ("starts x", f"O x {sg}", f"E x {sg}", "s per start x")}).to_string())


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 400)
    pd.set_option("display.max_columns", 40)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ["run", "show"]:
        {"run": run, "show": show}[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
