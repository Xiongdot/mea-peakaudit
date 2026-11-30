#!/usr/bin/env python
"""Round 9, part 2 (B2, B3): how much do the statements depend on the numbers that were fixed beforehand, and how
often do they err where the truth is known? (discovery)

  margin   the margin of the statements (5, 10, 20 %) - recomputed from results/round9/k_calibration.csv, no new draws
  rerun    the calibration of the 113 development recordings and of the synthetic wells again with
             late peaks from 200 ms / from 400 ms (default 300 ms), and
             the detector's height and prominence x 0.75 / x 1.33 (default 1.5 and 1.0 spikes per bin)
           -> results/round9/k_sens_<setting>.csv, k_sens_truth_<setting>.csv
  null     false statements where there is nothing to find:
             synthetic wells without waves (three plateau lengths x two plateau rates, 20 wells each), and
             real recordings in which one native surrogate is taken as the data (real single-electrode noise,
             co-fluctuation inside an event removed) and tested against further surrogates
  power    true inner waves of four sizes, with and without a plateau: how often are they stated 'more'?
  show     tables of everything

    python -I analysis/141_r9_sensitivity.py margin rerun null power show
"""
from __future__ import annotations

import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netresp import bench, peaknull as pn, waves as wv          # noqa: E402
from netresp.config import project_path                         # noqa: E402

OUT = project_path("results", "round9")
SEED = 20261210
REFS = (("one hump", "one hump: late", "O late", "E late"), ("thinned", "thinned: late", "O thin late", "E thin late"), ("native", "native: late", "O segments late", "E native late"))
SETTINGS = {"late200": dict(late_from=20), "late400": dict(late_from=40), "thr075": dict(scale=0.75), "thr133": dict(scale=1.33)}
QUIET = ("mouse 1, control", "mouse 2, control", "hPSC, baseline (all wells)", "hPSC, after gabazine")


def m133():
    spec = importlib.util.spec_from_file_location("cal133", project_path("analysis", "133_r9_calibrate_wells.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cp(k: int, n: int):
    """Clopper-Pearson 95 % interval of a proportion."""
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return lo, hi


def agree(d: pd.DataFrame, col: str, by) -> pd.Series:
    return d.groupby(by, sort=False)[col].agg(lambda v: v.iloc[0] if v.nunique() == 1 else "halves disagree")


def restate(d: pd.DataFrame, o: str, e: str, margin: float) -> pd.Series:
    out = pd.Series("as expected", index=d.index)
    out[(d[o] > d[e + " hi"]) & (d[o] > (1 + margin) * d[e])] = "more"
    out[(d[o] < d[e + " lo"]) & (d[o] < (1 - margin) * d[e])] = "fewer"
    out[(d[e] < 10) & (d[o] < 10)] = "not scorable"
    return out


def by_group(t: pd.DataFrame, sg: int, key: str = "group", unit: str = "unit") -> pd.DataFrame:
    d = t[(t.status == "ok") & (t.sigma_ms == sg)]
    out = {}
    for name, col, _, _ in REFS:
        if col in d:
            s = agree(d, col, [key, unit]).reset_index()
            out[name] = s.groupby(key, sort=False)[col].apply(lambda v: f"{int((v == 'more').sum())}/{len(v)}")
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------ margin
def margin() -> None:
    t = pd.read_csv(OUT / "k_calibration.csv")
    print("== margin of the statements: recordings stated 'more' (both halves), filter SD 20 ms | 40 ms")
    for mg in (0.05, 0.10, 0.20):
        d = t[t.status == "ok"].copy()
        for name, col, o, e in REFS:
            d[col] = restate(d, o, e, mg)
        a, b = by_group(d, 20), by_group(d, 40)
        print(f"-- margin {int(100 * mg)} %")
        print(pd.concat({"20 ms": a, "40 ms": b}, axis=1).to_string())


# ------------------------------------------------------------------------------------------------ rerun
def one(args):
    group, unit, rec, electrodes, seed, par = args
    rng = np.random.default_rng(seed)
    det = pn.Detector(height=1.5 * par.get("scale", 1.0), prominence=1.0 * par.get("scale", 1.0))
    rows = []
    halves = wv.halves(electrodes)
    for swap, (a, b) in enumerate((halves, halves[::-1])):
        for r in pn.calibrate_half(wv.binned(rec, a, det.bin_s), None, rng, (2, 4), det, 100, with_readout=False, late_from=par.get("late_from", pn.LATE)):
            rows.append({"group": group, "unit": unit, "swap": swap, **r})
    return rows


KINDS = (("single peaks, nothing after them", {}), ("smooth plateau of 1.5 s, no wave in it", {"plateau_s": 1.5}), ("four true inner waves, 200 ms apart", {"inner": 4}),
         ("four true inner waves, 400 ms apart", {"inner": 4, "inner_gap_s": 0.4}), ("plateau of 1.5 s and four true waves, 400 ms apart", {"inner": 4, "inner_gap_s": 0.4, "plateau_s": 1.5}))


def synth_jobs(kinds, n, seed, par):
    rng = np.random.default_rng(seed)
    out = []
    for name, kw in kinds:
        for w in range(n):
            rec, _ = bench.synth_well(rng, **kw)
            out.append((name, f"{name}|{w}", rec, wv.active(rec), int(rng.integers(1 << 30)), par))
    return out


def rerun() -> None:
    base = m133().jobs()
    for tag, par in SETTINGS.items():
        with ProcessPoolExecutor(10) as pool:
            rows = [r for part in pool.map(one, [(g, u, rec, el, seed + 17, par) for g, u, rec, el, seed in base]) for r in part]
            pd.DataFrame(rows).to_csv(OUT / f"k_sens_{tag}.csv", index=False)
            rows = [r for part in pool.map(one, synth_jobs(KINDS, 8, SEED + 5, par)) for r in part]
            pd.DataFrame(rows).to_csv(OUT / f"k_sens_truth_{tag}.csv", index=False)
        print(f"   {tag}: done", flush=True)


# ------------------------------------------------------------------------------------------------ null
def surrogate_as_data(args):
    group, unit, rec, electrodes, seed = args
    rng = np.random.default_rng(seed)
    det = pn.Detector()
    rows = []
    halves = wv.halves(electrodes)
    for swap, (a, b) in enumerate((halves, halves[::-1])):
        c = wv.binned(rec, a, det.bin_s).astype(float)
        ev = pn.outer_events(c)
        if len(ev) < 10:
            continue
        na = pn.Native(c, ev)
        s = na.traces(na.permutations(rng))                         # one surrogate, taken as the data
        start = np.array([np.flatnonzero((na.rec == i) & (na.rel == 0))[0] for i in range(na.n)])
        ev2 = np.column_stack([start, start + (ev[:, 1] - ev[:, 0])])
        nb = pn.Native(s, ev2)
        ref = nb.expected(rng, (2, 4), det, 200)
        for sb in (2, 4):
            o = nb.count(nb.real, sb, det)[1]
            rows.append({"group": group, "unit": unit, "swap": swap, "sigma_ms": 10 * sb, "status": "ok", "O segments late": o, "E native late": float(ref[sb][:, 1].mean()),
                         "native: late": pn.statement(o, ref[sb][:, 1])})
    return rows


def null() -> None:
    kinds = [(f"plateau {d:g} s at {r} spikes per s", {"plateau_s": d, "plateau_rate": float(r)}) for d in (0.8, 1.5, 3.0) for r in (150, 400)]
    with ProcessPoolExecutor(10) as pool:
        rows = [r for part in pool.map(one, synth_jobs(kinds, 20, SEED + 6, {})) for r in part]
        pd.DataFrame(rows).to_csv(OUT / "k_null_synthetic.csv", index=False)
        print("   synthetic nulls: done", flush=True)
        base = m133().jobs()
        rows = [r for part in pool.map(surrogate_as_data, [(g, u, rec, el, seed + 99) for g, u, rec, el, seed in base]) for r in part]
        pd.DataFrame(rows).to_csv(OUT / "k_null_surrogate_as_data.csv", index=False)
        print("   surrogate as data: done", flush=True)


def power() -> None:
    kinds = [(f"four waves of {n} spikes{', on a plateau' if p else ''}", {"inner": 4, "inner_gap_s": 0.4, "inner_spikes": float(n), **({"plateau_s": 1.5} if p else {})}) for p in (0, 1) for n in (8, 15, 30, 60)]
    with ProcessPoolExecutor(10) as pool:
        rows = [r for part in pool.map(one, synth_jobs(kinds, 12, SEED + 7, {})) for r in part]
    pd.DataFrame(rows).to_csv(OUT / "k_power.csv", index=False)


# ------------------------------------------------------------------------------------------------ show
def rates(t: pd.DataFrame, what: str = "more") -> pd.DataFrame:
    out = {}
    for sg in (20, 40):
        d = t[(t.status == "ok") & (t.sigma_ms == sg)]
        for name, col, _, _ in REFS:
            if col not in d:
                continue
            s = agree(d, col, ["group", "unit"])
            sc = s[s != "not scorable"]
            k, n = int((sc == what).sum()), len(sc)
            lo, hi = cp(k, n) if n else (np.nan, np.nan)
            out[f"{name}, {sg} ms"] = f"{k}/{n} ({100 * lo:.0f}-{100 * hi:.0f} %)" if n else "none scorable"
    return pd.Series(out)


def show() -> None:
    print("\n== late threshold and detector thresholds: recordings stated 'more' (both halves) at 20 ms | 40 ms")
    base = pd.read_csv(OUT / "k_calibration.csv")
    q1 = []
    for tag, t in [("default (300 ms, x1)", base)] + [(k, pd.read_csv(OUT / f"k_sens_{k}.csv")) for k in SETTINGS if (OUT / f"k_sens_{k}.csv").exists()]:
        print(f"-- {tag}")
        tab = pd.concat({"20 ms": by_group(t, 20), "40 ms": by_group(t, 40)}, axis=1)
        print(tab.to_string())
        d = t[(t.status == "ok") & (t.sigma_ms == 20)]
        for name, col, _, _ in REFS:
            s = agree(d, col, ["group", "unit"]).reset_index()
            q1.append({"setting": tag, "reference": name, "quiet groups stated more (of 56)": int(((s[col] == "more") & s.group.isin(QUIET)).sum()),
                       "culture 2 BIC stated more (of 10)": int(((s[col] == "more") & (s.group == "mouse 2, bicuculline")).sum())})
    q = pd.DataFrame(q1)
    print("\n-- Q1: mouse controls and hPSC (56 recordings) against the bicuculline wells of the second culture, 20 ms")
    print(q.to_string(index=False))
    print("\n== synthetic truth under the same settings (8 wells per kind): wells stated 'more' at 20 ms | 40 ms")
    for tag in SETTINGS:
        f = OUT / f"k_sens_truth_{tag}.csv"
        if f.exists():
            t = pd.read_csv(f)
            print(f"-- {tag}")
            print(pd.concat({"20 ms": by_group(t, 20), "40 ms": by_group(t, 40)}, axis=1).to_string())
    f = OUT / "k_null_synthetic.csv"
    if f.exists():
        t = pd.read_csv(f)
        print(f"\n== Q2: false statements on {t.unit.nunique()} synthetic wells without waves (scorable wells; 95 % interval of the rate)")
        print(pd.DataFrame({"stated 'more'": rates(t, "more"), "stated 'fewer'": rates(t, "fewer")}).to_string())
        print("-- by kind, stated 'more':")
        print(pd.concat({"20 ms": by_group(t, 20), "40 ms": by_group(t, 40)}, axis=1).to_string())
    f = OUT / "k_null_surrogate_as_data.csv"
    if f.exists():
        t = pd.read_csv(f)
        print(f"\n== Q2: one native surrogate of a real recording taken as the data ({t.unit.nunique()} recordings), tested against further surrogates")
        for sg in (20, 40):
            d = t[t.sigma_ms == sg]
            s = agree(d, "native: late", ["group", "unit"])
            sc = s[s != "not scorable"]
            for what in ("more", "fewer"):
                k, n = int((sc == what).sum()), len(sc)
                lo, hi = cp(k, n)
                print(f"   {sg} ms, stated '{what}': {k}/{n} ({100 * lo:.0f}-{100 * hi:.0f} %); per half: {int((d['native: late'] == what).sum())}/{int((d['native: late'] != 'not scorable').sum())}")
            print(f"   {sg} ms, O / E median {(d['O segments late'] / d['E native late']).median():.3f}")
    f = OUT / "k_power.csv"
    if f.exists():
        t = pd.read_csv(f)
        print("\n== true inner waves of different size (12 wells each; the first peak of an event has 120 spikes): wells stated 'more'")
        print(pd.concat({"20 ms": by_group(t, 20), "40 ms": by_group(t, 40)}, axis=1).to_string())


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
    pd.set_option("display.max_columns", 40)
    OUT.mkdir(parents=True, exist_ok=True)
    steps = {"margin": margin, "rerun": rerun, "null": null, "power": power, "show": show}
    for name in sys.argv[1:] or list(steps):
        steps[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
