#!/usr/bin/env python
"""Round 10: the three exploratory recomputations of the round-9 review, repeated with the project's own event rule
and detector (Figshare plates, first 900 s; development data). (discovery)

    splits     24 random complementary 6+6 splits of the electrodes of the second plate, and the alternating one:
               ratio of group medians (bicuculline / control) of outer starts and of peaks per minute
    identity   peaks / time = starts / time x event time / start x peaks / event time, group totals and well medians;
               the same for the paired hPSC wells (after / before)
    crosstime  two halves of 450 s: a quantity measured WITHOUT counting peaks in one half (roughness of the 10-ms
               counts; the private dispersion; the mean rate) against the effect of deleting half of the spikes on the
               late peak count in the OTHER half; and ln(O/E) of one half against ln(O_q/O) of the other, which no
               longer share O

    python -I analysis/151_r10_review_checks.py splits identity crosstime
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netresp import peaknull as pn, waves as wv                 # noqa: E402
from netresp.config import project_path                         # noqa: E402

OUT = project_path("results", "round10")
SEED, FIRST_BINS, SB = 20261130, 90_000, 2.0


def wells():
    from netresp.io import figshare
    out = []
    for r in figshare.load():
        el = wv.active(r)
        c = wv.binned(r, el, 0.01)[:, :FIRST_BINS]
        out.append((int(r.meta["day"]), r.unit, "BIC" if r.condition == "BIC" else "control", c))
    return out


def count(c_det: np.ndarray, c_read: np.ndarray, det=pn.Detector()):
    ev = pn.outer_events(c_det.astype(float))
    pooled = c_read.sum(0).astype(float)
    return len(ev), float(sum(e - s for s, e in ev)) * det.bin_s, float(pn.observed(pooled, ev, SB, det).sum()), float(pn.observed(pooled, ev, SB, det, late_from=pn.LATE).sum())


# ------------------------------------------------------------------------------------------------ splits
def splits() -> None:
    rng = np.random.default_rng(SEED)
    data = [w for w in wells() if w[0] == 18]
    n_el = {w[3].shape[0] for w in data}
    print(f"second plate: {len(data)} wells; electrodes per well {sorted(n_el)}")
    rows = []
    for k in range(25):
        for day, unit, group, c in data:
            n = c.shape[0]
            a = np.arange(0, n, 2) if k == 0 else np.sort(rng.choice(n, n // 2, replace=False))
            b = np.setdiff1d(np.arange(n), a)
            for swap, (x, y) in enumerate(((a, b), (b, a))):
                for name, read in (("same half", x), ("other half", y)):
                    ev, dur, pk, late = count(c[x], c[read])
                    rows.append({"split": k, "unit": unit, "group": group, "swap": swap, "peaks counted on": name, "starts": ev, "peaks": pk, "late peaks": late})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "v_splits.csv", index=False)
    w = t.groupby(["peaks counted on", "split", "group", "unit"])[["starts", "peaks", "late peaks"]].mean().groupby(["peaks counted on", "split", "group"]).median()
    ratio = (w.xs("BIC", level="group") / w.xs("control", level="group"))
    print("== ratio of group medians, bicuculline / control, second plate (split 0 = alternating electrodes; 1-24 random 6+6)")
    for name, d in ratio.groupby(level=0):
        d = d.droplevel(0)
        print(f"-- peaks counted on the {name} as the events: alternating split  starts {d.loc[0, 'starts']:.3f}  peaks {d.loc[0, 'peaks']:.3f}  late peaks {d.loc[0, 'late peaks']:.3f}")
        print(d.iloc[1:].quantile([0, 0.5, 1]).round(3).rename(index={0.0: "min", 0.5: "median", 1.0: "max"}).to_string())


# ------------------------------------------------------------------------------------------------ identity
def identity() -> None:
    rows = []
    for day, unit, group, c in wells():
        a, b = np.arange(0, c.shape[0], 2), np.arange(1, c.shape[0], 2)
        for x in (a, b):
            ev, dur, pk, late = count(c[x], c[x])
            rows.append({"plate": day - 16, "unit": unit, "group": group, "n": ev, "d": dur, "k": pk})
    t = pd.DataFrame(rows).groupby(["plate", "unit", "group"]).mean().reset_index()
    t.to_csv(OUT / "v_identity_wells.csv", index=False)
    print("== peaks / time = starts / time x event time / start x peaks / event time (events and peaks on the same half of the electrodes, 1-s joining, 20 ms; bicuculline / control)")
    out = {}
    for plate, d in t.groupby("plate"):
        s = d.groupby("group")[["n", "d", "k"]].sum()
        r = s.loc["BIC"] / s.loc["control"] * (d.group.eq("control").sum() / d.group.eq("BIC").sum())
        out[(plate, "group totals per well")] = {"starts": r.n, "event time per start": (s.loc["BIC", "d"] / s.loc["BIC", "n"]) / (s.loc["control", "d"] / s.loc["control", "n"]),
                                                 "peaks per s of event": (s.loc["BIC", "k"] / s.loc["BIC", "d"]) / (s.loc["control", "k"] / s.loc["control", "d"]), "peaks per time": r.k}
        m = d.assign(a=d.d / d.n, b=d.k / d.d).groupby("group")[["n", "a", "b", "k"]].median()
        out[(plate, "ratio of well medians")] = {"starts": m.loc["BIC", "n"] / m.loc["control", "n"], "event time per start": m.loc["BIC", "a"] / m.loc["control", "a"],
                                                 "peaks per s of event": m.loc["BIC", "b"] / m.loc["control", "b"], "peaks per time": m.loc["BIC", "k"] / m.loc["control", "k"]}
    o = pd.DataFrame(out).T
    o["product of the three"] = o["starts"] * o["event time per start"] * o["peaks per s of event"]
    print(o.round(3).to_string())
    from netresp.io import tampere
    pre, post = tampere.load_stage("tampere_hpsc", "baseline"), tampere.load_stage("tampere_hpsc", "post")
    rows = []
    for w in sorted(pre):
        if pre[w].condition not in ("Gabazine", "Control"):
            continue
        el = wv.active(pre[w])
        if len(el) < 8:
            continue
        el = [el[i] for i in np.linspace(0, len(el) - 1, min(16, len(el))).round().astype(int)]
        r = {"unit": str(w), "group": "gabazine" if pre[w].condition == "Gabazine" else "vehicle"}
        for stage, rec in (("pre", pre[w]), ("post", post[w])):
            c = wv.binned(rec, el, 0.01)
            v = np.mean([count(c[i::2], c[i::2]) for i in (0, 1)], axis=0)
            minutes = rec.duration / 60.0
            r.update({f"starts/min {stage}": v[0] / minutes, f"s/start {stage}": v[1] / max(v[0], 1), f"peaks/s {stage}": v[2] / max(v[1], 1e-9), f"peaks/min {stage}": v[2] / minutes})
        rows.append(r)
    h = pd.DataFrame(rows)
    for k in ("starts/min", "s/start", "peaks/s", "peaks/min"):
        h[k + " x"] = h[k + " post"] / h[k + " pre"]
    h.to_csv(OUT / "v_identity_hpsc.csv", index=False)
    print("\n== the same identity within wells, after / before (Tampere hPSC, 20 ms)")
    print(h[["group", "unit", "starts/min x", "s/start x", "peaks/s x", "peaks/min x"]].round(2).to_string(index=False))
    print(h.groupby("group")[["starts/min x", "s/start x", "peaks/s x", "peaks/min x"]].median().round(2).to_string())


# ------------------------------------------------------------------------------------------------ crosstime
def one_crosstime(args, half=None):
    """`half`: bins of one half of the time. The mouse plates are cut into two halves of 450 s (the second half of a
    recording that is one bin short has one bin less); other recordings are cut in the middle."""
    day, unit, group, c, seed = args
    rng = np.random.default_rng(seed)
    det = pn.Detector()
    rows = []
    half = half or c.shape[1] // 2
    for t in (0, 1):
        x = c[:, t * half:(t + 1) * half]
        acc = []
        for i in (0, 1):
            ca = x[i::2].astype(float)
            ev = pn.outer_events(ca)
            if len(ev) < 5:
                continue
            pooled = ca.sum(0)
            late = np.zeros(pooled.size, bool)
            for s, e in ev:
                if e > s + pn.LATE:
                    late[s + pn.LATE:e] = True
            pos = np.flatnonzero(late[:-1] & late[1:])
            if pos.size < 50:
                continue
            rough = float(((ca[:, pos + 1] - ca[:, pos]) ** 2).sum() / (ca[:, pos].sum() + ca[:, pos + 1].sum()))
            o = float(pn.observed(pooled, ev, SB, det, late_from=pn.LATE).sum())
            oq = float(np.mean([pn.observed(rng.binomial(pooled.astype(np.int64), 0.5).astype(float), ev, SB, det, late_from=pn.LATE).sum() for _ in range(12)]))
            d = pn.dispersions(ca, ev, (SB,))
            lay, lay_late = pn.hump_layout(pooled, ev)
            e_h = float(pn.expected_parametric(lay, lay_late, d["private"][SB], SB, rng, det, 60)[:, 1].mean())
            acc.append({"rough": rough, "rate": float(pooled[pos].mean()), "phi private": d["private"][SB], "phi0": d["phi0"], "O": o, "Oq": oq, "E": e_h})
        if acc:
            m = pd.DataFrame(acc).mean()
            rows.append({"plate": day - 16, "unit": unit, "group": group, "time": t, **m.to_dict()})
    return rows


def crosstime() -> None:
    jobs = [(d, u, g, c, SEED + 17 * i) for i, (d, u, g, c) in enumerate(wells())]
    with ProcessPoolExecutor(8) as pool:
        rows = [r for part in pool.map(partial(one_crosstime, half=FIRST_BINS // 2), jobs) for r in part]
    t = pd.DataFrame(rows)
    t["fold"] = t.Oq / t.O
    t["ln O/E"] = np.log(t.O / t.E)
    t.to_csv(OUT / "v_crosstime.csv", index=False)
    print("== a quantity of one half of the time against the effect of deleting half of the spikes in the other half (late peaks, 20 ms; 48 wells of two plates)")
    out = {}
    for name, col in (("roughness of the 10-ms counts (no peak counted)", "rough"), ("private dispersion at 20 ms (no peak counted)", "phi private"), ("dispersion at 10 ms (no peak counted)", "phi0"),
                      ("mean rate in the late part of the events", "rate"), ("ln(O/E), one-hump reference", "ln O/E")):
        for a in (0, 1):
            p = t[t.time == a][["plate", "unit", "group", col, "rate"]].rename(columns={col: "z", "rate": "r"}) if col != "rate" else t[t.time == a][["plate", "unit", "group", "rate"]].assign(z=lambda v: v.rate, r=lambda v: v.rate)
            d = p.merge(t[t.time == 1 - a][["plate", "unit", "group", "fold", "O"]], on=["plate", "unit", "group"])
            d = d[np.isfinite(d.z) & np.isfinite(d.fold) & (d.O >= 5) & (d.fold > 0)]
            g = d.groupby(["plate", "group"])
            rk = g[["z", "fold", "r"]].rank(pct=True)
            rk = rk - rk.groupby([d.plate, d.group]).transform("mean")
            res = lambda v: v - rk.r * np.dot(v, rk.r) / np.dot(rk.r, rk.r)             # noqa: E731
            out[(name, f"predict from half {a + 1}")] = {"wells": len(d), "pooled rank correlation": round(spearmanr(d.z, d.fold)[0], 3), "within plate and treatment": round(float(np.corrcoef(rk.z, rk.fold)[0, 1]), 3),
                                                           "the same, rate of the predicting half removed": round(float(np.corrcoef(res(rk.z), res(rk.fold))[0, 1]), 3) if col != "rate" else np.nan,
                                                           "by group": " ".join(f"{spearmanr(v.z, v.fold)[0]:+.2f}" for _, v in g)}
    print(pd.DataFrame(out).T.to_string())
    print("\n-- within one and the same half (the round-9 form, where O is on both sides): ln(O/E) against ln(O_q/O)")
    for a in (0, 1):
        d = t[(t.time == a) & (t.O >= 5) & (t.fold > 0)]
        print(f"   half {a + 1}: {len(d)} wells, pooled rank correlation {spearmanr(d['ln O/E'], np.log(d.fold))[0]:+.3f}")


def crosstime_tampere() -> None:
    """Extension: the same prediction in recordings of another laboratory (hPSC and rat wells at baseline, 30 min each,
    cut into two halves of 15 min; twelve electrodes per well as in the calibration)."""
    from netresp.io import tampere
    jobs = []
    for prep, lab in (("tampere_hpsc", "hPSC, baseline"), ("tampere_rat", "rat, baseline")):
        pre = tampere.load_stage(prep, "baseline")
        for w in sorted(pre):
            el = wv.active(pre[w])
            a, b = wv.halves(el)
            if len(a) < 6 or len(b) < 6:
                continue
            c = wv.binned(pre[w], sorted(a[:6] + b[:6]), 0.01)
            jobs.append((17, f"{lab}|{w}", lab, c[:, : 2 * (c.shape[1] // 2)], SEED + 1000 + len(jobs)))
    with ProcessPoolExecutor(8) as pool:
        rows = [r for part in pool.map(one_crosstime, jobs) for r in part]
    t = pd.DataFrame(rows)
    t["fold"] = t.Oq / t.O
    t.to_csv(OUT / "v_crosstime_tampere.csv", index=False)
    print("== extension: roughness of one half of the time against the effect of deleting half of the spikes in the other half; Tampere wells at baseline (late peaks, 20 ms)")
    out = {}
    for grp, g in t.groupby("group"):
        for col in ("rough", "phi0", "rate"):
            for a in (0, 1):
                d = g[g.time == a][["unit", col, "rate"]].rename(columns={col: "z"} if col != "rate" else {}).assign(**({"z": g[g.time == a]["rate"].values} if col == "rate" else {}))
                d = d.merge(g[g.time == 1 - a][["unit", "fold", "O"]], on="unit")
                d = d[np.isfinite(d.z) & np.isfinite(d.fold) & (d.O >= 5) & (d.fold > 0)]
                if len(d) < 6:
                    out[(grp, col, f"predict from half {a + 1}")] = {"wells": len(d), "rank correlation": np.nan, "the same, rate removed": np.nan, "median fold": np.nan}
                    continue
                rk = d[["z", "fold", "rate"]].rank(pct=True)
                rk = rk - rk.mean()
                res = lambda v: v - rk.rate * np.dot(v, rk.rate) / np.dot(rk.rate, rk.rate)       # noqa: E731
                out[(grp, col, f"predict from half {a + 1}")] = {"wells": len(d), "rank correlation": round(spearmanr(d.z, d.fold)[0], 3),
                                                                  "the same, rate removed": round(float(np.corrcoef(res(rk.z), res(rk.fold))[0, 1]), 3) if col != "rate" else np.nan,
                                                                  "median fold": round(float(d.fold.median()), 2)}
    print(pd.DataFrame(out).T.to_string())
    print("   wells with fewer than 5 late peaks in the outcome half are left out; 'median fold' = late peaks after deleting half of the spikes / before")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
    pd.set_option("display.max_columns", 40)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ["splits", "identity", "crosstime"]:
        {"splits": splits, "identity": identity, "crosstime": crosstime, "tampere": crosstime_tampere}[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
