#!/usr/bin/env python
"""Round 9, T1/T2/V2: the calibration read-out on every well of the development recordings. (discovery)

For every recording and both assignments of the electrode halves: outer events (start rate); reported peaks O;
three references, each with a 95 % interval of 200 draws -
    one hump    parametric, private dispersion (is there more than one rise and fall?)
    thinned     the same after random deletion to a quarter of the spikes (noise known whatever the recording)
    native      whole electrode traces from other events (do the electrodes co-fluctuate within an event?)
- for all peaks and for the late ones (300 ms or more after the start of the event); the read-out on the other
half of the electrodes at late peaks and troughs; the rule-by-rule comparison with the native surrogates.
A statement is made per half ('more' / 'fewer' / 'as expected' / 'not scorable'); a well counts as 'more' only
when both halves say so.

  run      Figshare (48 wells), Tampere hPSC and rat (baseline of all wells; after gabazine where given) ->
           results/round9/k_calibration.csv (one row per recording, half and filter width)
  tables   P4, P5 and the rule-by-rule table of the round-8 review
  truth    the same read-out on synthetic wells with known truth -> results/round9/k_truth.csv

    python -I analysis/133_r9_calibrate_wells.py run tables truth
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netresp import peaknull as pn, waves as wv                 # noqa: E402
from netresp.config import project_path                         # noqa: E402

OUT = project_path("results", "round9")
SEED = 20261202
SIMS = 200
REFS = (("one hump", "one hump: late"), ("thinned", "thinned: late"), ("native", "native: late"))


def one(args):
    group, unit, rec, electrodes, seed = args
    rng = np.random.default_rng(seed)
    det = pn.Detector()
    rows = []
    for swap, (a, b) in enumerate((wv.halves(electrodes), wv.halves(electrodes)[::-1])):
        ca, cb = wv.binned(rec, a, det.bin_s), wv.binned(rec, b, det.bin_s)
        out = pn.calibrate_half(ca, cb, rng, pn.SIGMAS, det, SIMS)
        ev = pn.outer_events(np.asarray(ca, float))
        steps = pn.rule_steps(pn.Native(ca, ev), 4, rng, det, 50) if len(ev) >= 10 else {}
        for r in out:
            if r["sigma_ms"] == 40:
                for k, v in steps.items():
                    r[f"real: {k}"], r[f"surrogate: {k}"] = v["real"], v["surrogate"]
            rows.append({"group": group, "unit": unit, "swap": swap, "minutes": rec.duration / 60.0, **r})
    return rows


def jobs():
    from netresp.io import figshare, tampere
    out, k = [], 0
    for r in figshare.load():
        k += 1
        out.append((f"mouse {r.meta['day'] - 16}, {'bicuculline' if r.condition == 'BIC' else 'control'}", r.unit, r, wv.active(r), SEED + k))
    for prep, lab in (("tampere_hpsc", "hPSC"), ("tampere_rat", "rat")):
        pre, post = tampere.load_stage(prep, "baseline"), tampere.load_stage(prep, "post")
        for w in sorted(pre):
            el = wv.active(pre[w])
            a, b = wv.halves(el)
            if len(a) < 6 or len(b) < 6:
                continue
            el = sorted(a[:6] + b[:6])                              # six electrodes per half, as the thresholds were set for six
            for name, rec in ((f"{lab}, baseline (all wells)", pre[w]),) + (((f"{lab}, after gabazine", post[w]),) if pre[w].condition == "Gabazine" else ()):
                k += 1
                out.append((name, f"{lab.lower()}|{w}", rec, el, SEED + k))
    return out


def run() -> None:
    todo = jobs()
    rows = []
    with ProcessPoolExecutor(10) as pool:
        for n, r in enumerate(pool.map(one, todo), 1):
            rows += r
            if n % 20 == 0:
                print(f"   {n}/{len(todo)} recordings", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "k_calibration.csv", index=False)


def both(d: pd.DataFrame, col: str, by) -> pd.Series:
    """Statement of a unit: the statement of its two halves when they agree, else 'halves disagree'."""
    return d.groupby(by, sort=False)[col].agg(lambda v: v.iloc[0] if v.nunique() == 1 else "halves disagree")


def count_table(t: pd.DataFrame, sg: int, by: str, unit: str) -> pd.DataFrame:
    d = t[(t.sigma_ms == sg) & (t.status == "ok")]
    out = {}
    for name, col in REFS:
        s = both(d, col, [by, unit]).reset_index()
        g = s.groupby(by, sort=False)[col]
        out[f"{name}: more"] = g.apply(lambda v: f"{int((v == 'more').sum())}/{len(v)}")
        out[f"{name}: fewer"] = g.apply(lambda v: int((v == "fewer").sum()))
        out[f"{name}: not scorable"] = g.apply(lambda v: int((v == "not scorable").sum()))
    return pd.DataFrame(out)


def tables() -> None:
    from scipy.stats import spearmanr
    t = pd.read_csv(OUT / "k_calibration.csv")
    ok = t[t.status == "ok"]
    u = ok.groupby(["group", "unit", "sigma_ms"], sort=False).mean(numeric_only=True).reset_index()
    print(f"== {t.unit.nunique()} wells, {t.groupby(['group', 'unit']).ngroups} recordings x 2 halves; rows with too few events: {int((t.status != 'ok').sum())} of {len(t)}")
    for sg in (10, 20, 40, 80):
        d = u[u.sigma_ms == sg]
        g = d.groupby("group", sort=False)
        r = lambda a, b: g.apply(lambda v: (v[a].sum() / v[b].sum()) if v[b].sum() > 0 else np.nan).round(2)       # noqa: E731
        tab = pd.DataFrame({"recordings": g.size(), "late peaks per event": (g["O late"].median() / g["events"].median()).round(2),
                            "O / E one hump": g.apply(lambda v: (v["O late"] / v["E late"]).median()).round(2), "O / E thinned": g.apply(lambda v: (v["O thin late"] / v["E thin late"]).median()).round(2),
                            "O / E native": g.apply(lambda v: (v["O segments late"] / v["E native late"]).median()).round(2), "pooled: one hump": r("O late", "E late"),
                            "pooled: thinned": r("O thin late", "E thin late"), "pooled: native": r("O segments late", "E native late"),
                            "read-out, same event": g["readout contrast"].median().round(3), "other event": g["readout other event"].median().round(3)})
        print(f"\n-- filter SD {sg} ms, late peaks (300 ms or more after the start); medians of wells, and the group pooled (sum of O / sum of E)")
        print(tab.to_string())
        print(count_table(t, sg, "group", "unit").to_string())
        v = d[(d["O late"] > 0) & (d["E native late"] > 0) & (d["E late"] > 0)]
        for name, o, e in (("one hump", "O late", "E late"), ("thinned", "O thin late", "E thin late"), ("native", "O segments late", "E native late")):
            w = v[(v[o] > 0) & (v[e] > 0)]
            err = np.log(w[o] / w[e])
            print(f"   {name}: rank correlation of O with E over {len(w)} recordings {spearmanr(w[o], w[e])[0]:+.2f}; ln(O / E) median {err.median():+.2f}, median absolute {err.abs().median():.2f}")
    print("\n== P5: the mean of the native surrogates (real single-electrode noise, no co-fluctuation inside an event) inside the 95 % interval of the one-hump reference? per half, late peaks")
    for sg in (10, 20, 40, 80):
        d = ok[ok.sigma_ms == sg]
        inside = (d["E native late"] >= d["E late lo"]) & (d["E native late"] <= d["E late hi"])
        print(f"   {sg} ms: " + "; ".join(f"{k}: {int(inside[v.index].sum())}/{len(v)}" for k, v in d.groupby("group", sort=False)))
    d = u[u.sigma_ms == 40]
    print("\n== where does the difference between real traces and native surrogates arise? (filter SD 40 ms, late peaks; real / surrogate: median of wells | group pooled)")
    cols = [c[6:] for c in d.columns if c.startswith("real: ")]
    g = d.groupby("group", sort=False)
    print(pd.DataFrame({k: g.apply(lambda v: f"{(v[f'real: {k}'] / v[f'surrogate: {k}']).median():.3f} | {v[f'real: {k}'].sum() / max(v[f'surrogate: {k}'].sum(), 1e-9):.3f}") for k in cols}).to_string())
    m = d[d.group == "mouse 2, bicuculline"]
    print("   second culture, bicuculline, well by well (prominence only; late peaks reported): " + ", ".join(
        f"{r.unit.split('|')[1]} {r['real: prominence only'] / max(r['surrogate: prominence only'], 1e-9):.2f} ({r['real: prominence only']:.0f})" for _, r in m.iterrows()))
    d = u[(u.sigma_ms == 40) & u["readout contrast"].notna() & (u["E native late"] > 0)]
    x, y = d["O segments late"] / d["E native late"], d["readout contrast"] - d["readout other event"]
    print(f"\n== excess over the native reference (40 ms, late) against the read-out on the other electrodes, same event minus other event: rank correlation over {len(d)} recordings {spearmanr(x, y)[0]:+.2f}")
    print("   by group, median of (same event - other event) [recordings with pairs]: " + "; ".join(f"{k}: {v.median():+.3f} [{len(v)}]" for k, v in y.groupby(d.group, sort=False)))
    s = both(ok[ok.sigma_ms == 40], "native: late", ["group", "unit"]).reset_index()
    s = s.merge(d.assign(diff=y)[["group", "unit", "diff"]], on=["group", "unit"], how="left")
    print("   read-out (same - other) by the statement against the native reference: " + "; ".join(f"{k}: {v['diff'].median():+.3f} [{int(v['diff'].notna().sum())} of {len(v)}]" for k, v in s.groupby("native: late")))


def truth() -> None:
    from netresp import bench
    rng = np.random.default_rng(SEED + 999)
    det = pn.Detector()
    rows = []
    kinds = (("single peaks, nothing after them", {}), ("smooth plateau of 1.5 s, no wave in it", {"plateau_s": 1.5}), ("four true inner waves, 200 ms apart", {"inner": 4}),
             ("four true inner waves, 400 ms apart", {"inner": 4, "inner_gap_s": 0.4}), ("plateau of 1.5 s and four true waves, 400 ms apart", {"inner": 4, "inner_gap_s": 0.4, "plateau_s": 1.5}))
    for name, par in kinds:
        for w in range(8):
            rec, _ = bench.synth_well(rng, **par)
            halves = wv.halves(wv.active(rec))
            for swap, (a, b) in enumerate((halves, halves[::-1])):
                for r in pn.calibrate_half(wv.binned(rec, a, det.bin_s), wv.binned(rec, b, det.bin_s), rng, pn.SIGMAS, det, SIMS):
                    rows.append({"truth": name, "well": w, "swap": swap, **r})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "k_truth.csv", index=False)
    print("\n== synthetic wells with known truth (8 per kind, both halves): late peaks against the three references; a well is 'more' when both halves say so")
    for sg in (10, 20, 40, 80):
        d = t[(t.sigma_ms == sg) & (t.status == "ok")]
        g = d.groupby("truth", sort=False)
        tab = pd.DataFrame({"late peaks per event": (g["O late"].median() / g["events"].median()).round(2), "O / E one hump": g.apply(lambda v: (v["O late"] / v["E late"]).median()).round(2),
                            "O / E thinned": g.apply(lambda v: (v["O thin late"] / v["E thin late"]).median()).round(2), "O / E native": g.apply(lambda v: (v["O segments late"] / v["E native late"]).median()).round(2),
                            "read-out: same - other event": g.apply(lambda v: (v["readout contrast"] - v["readout other event"]).median()).round(3)})
        print(f"-- filter SD {sg} ms")
        print(tab.join(count_table(t, sg, "truth", "well")).to_string())


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 360)
    pd.set_option("display.max_columns", 40)
    OUT.mkdir(parents=True, exist_ok=True)
    steps = {"run": run, "tables": tables, "truth": truth}
    for name in sys.argv[1:] or list(steps):
        steps[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
