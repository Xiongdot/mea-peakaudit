#!/usr/bin/env python
"""Round 10: how often does each way of reading a peak count answer the question
"is there a common rise inside the events beyond one rise and fall?" correctly?  (discovery; src/netresp/challenge.py)

    synthetic   24 wells x 3 spike-train statistics x 9 versions (R; A; B and C at depth 0.1, 0.2, 0.4; N)
    real        the same A / B / C tails written into real wells (Figshare control wells, Tampere hPSC at baseline)
    score       tables

Predictions R1-R5 were written in docs/round10_progress.md before the first run.

    python -I analysis/150_r10_challenge.py synthetic real score
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netresp import challenge as ch, waves as wv               # noqa: E402
from netresp.config import project_path                         # noqa: E402

OUT = project_path("results", "round10")
WELLS, DEPTHS, FIRST_SEED = 24, (0.1, 0.2, 0.4), 1000
VERSIONS = [("R", 0.0), ("A", 0.0)] + [(s, m) for m in DEPTHS for s in ("B", "C")] + [("N", 0.0)]
METHODS = list(ch.SIMPLE) + ["one hump", "other half", "one hump + other half", "thinned", "native", "same minus other"]
STATS = {"peaks per min": "peaks per min (ratio)", "peaks per event": "peaks per event (ratio)", "peaks per active s": "peaks per active s (ratio)", "one hump": "O/E one hump", "other half": "excess over hump"}


def well_parameters(k: int):
    rng = np.random.default_rng([FIRST_SEED + k, 99])
    return int(rng.choice([2, 3, 4])), float(np.exp(rng.uniform(np.log(0.5), np.log(8.0))))


def synthetic_well(args):
    k, train = args
    seed = FIRST_SEED + k
    waves, density = well_parameters(k)
    out, base = [], None
    for sc, depth in VERSIONS:
        rec, truth = ch.challenge_well(seed, sc, train, waves=waves, density=density, depth=depth)
        rows = ch.readings(rec, wv.active(rec), seed)
        if sc == "R":
            base = rows
        for sg in (20, 40):
            out.append({"set": "synthetic", "background": train, "well": k, "version": sc, "depth": depth, "waves": waves, "density": density, "truth": ch.TRUTH[sc], "sigma_ms": sg,
                        "starts written": truth["starts"], **ch.decide(rows, base, sg)})
    return out


def real_jobs():
    from netresp import calibrate
    from netresp.io import figshare, tampere
    jobs = []
    for r in figshare.load():
        if r.condition != "BIC":
            jobs.append((f"Figshare culture {r.meta['day'] - 16}, control wells", r.unit, r, calibrate.choose(r, 8)))
    pre = tampere.load_stage("tampere_hpsc", "baseline")
    for w in sorted(pre):
        el = calibrate.choose(pre[w], 8)
        if len(el) >= 8:
            jobs.append(("Tampere hPSC, baseline", str(w), pre[w], el))
    return [(g, u, rec, el, 5000 + i) for i, (g, u, rec, el) in enumerate(jobs)]


def real_well(args):
    group, unit, rec, el, seed = args
    base = ch.readings(rec, el, seed)
    out = []
    for sg in (20, 40):
        out.append({"set": "real", "background": group, "well": unit, "version": "untouched", "depth": 0.0, "truth": "unknown", "sigma_ms": sg, **ch.decide(base, None, sg)})
    for sc, depth in [("A", 0.0), ("B", 0.2), ("C", 0.2), ("B", 0.4), ("C", 0.4)]:
        new, info = ch.write_tail(rec, el, sc, seed, depth=depth)
        rows = ch.readings(new, el, seed)
        for sg in (20, 40):
            out.append({"set": "real", "background": group, "well": unit, "version": sc, "depth": depth, "waves": 3, "density": info["rate"] / 200.0, "truth": ch.TRUTH[sc], "sigma_ms": sg,
                        "starts written": info["events"], **ch.decide(rows, base, sg)})
    return out


def synthetic() -> None:
    with ProcessPoolExecutor(10) as pool:
        rows = [r for part in pool.map(synthetic_well, [(k, t) for t in ch.TRAINS for k in range(WELLS)]) for r in part]
    pd.DataFrame(rows).to_csv(OUT / "d_challenge_synthetic.csv", index=False)


def real() -> None:
    with ProcessPoolExecutor(8) as pool:
        rows = [r for part in pool.map(real_well, real_jobs()) for r in part]
    pd.DataFrame(rows).to_csv(OUT / "d_challenge_real.csv", index=False)


# ------------------------------------------------------------------------------------------------ score
def any_width(t: pd.DataFrame) -> pd.DataFrame:
    """A third 'width': the reader looks at 20 and 40 ms and says yes if either does."""
    keys = [c for c in ("set", "background", "well", "version", "depth", "truth", "waves", "density") if c in t]
    rows = []
    for key, d in t.groupby(keys, sort=False, dropna=False):
        row = dict(zip(keys, key))
        for m in METHODS:
            v = list(d[m])
            row[m] = "yes" if "yes" in v else ("abstain" if all(x == "abstain" for x in v) else "no")
        row["sigma_ms"] = "20 or 40"
        rows.append(row)
    return pd.DataFrame(rows)


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def rate(v: pd.Series, what: str = "yes") -> str:
    return f"{int((v == what).sum())}/{len(v)}"


def table(t: pd.DataFrame, title: str) -> None:
    print(f"\n== {title}")
    for sg, d in t.groupby("sigma_ms", sort=False):
        a = d[d.version == "A"]
        rows = {}
        for m in METHODS:
            row = {"A: says yes (false)": rate(a[m]), "A: abstains": rate(a[m], "abstain")}
            for depth in sorted(x for x in d.depth.unique() if x > 0):
                for sc in ("B", "C"):
                    v = d[(d.version == sc) & (d.depth == depth)][m]
                    row[f"{sc} {depth:g}: yes"] = rate(v)
            v = d[d.version.isin(["B", "C"]) & (d.depth >= 0.2)][m]
            row["B, C at 0.2+: abstains"] = rate(v, "abstain")
            rows[m] = row
        print(f"-- filter {sg} ms" if sg != "20 or 40" else "-- the reader looks at 20 and 40 ms and says yes if either does")
        print(pd.DataFrame(rows).T.to_string())


def score() -> None:
    syn = pd.read_csv(OUT / "d_challenge_synthetic.csv")
    for train, t in syn.groupby("background", sort=False):
        table(pd.concat([t, any_width(t)]), f"synthetic wells, spike trains: {train} ({t.well.nunique()} wells; statements of each reading)")
    print("\n== R1: can the reading separate B and C (depth 0.2 and 0.4) from A?  area under the ROC curve of the statistic each reading thresholds; 20 ms | 40 ms")
    rows = {}
    for train, t in syn.groupby("background", sort=False):
        for m, col in STATS.items():
            vals = []
            for sg in (20, 40):
                d = t[t.sigma_ms == sg]
                vals.append(auc(d[d.version.isin(["B", "C"]) & (d.depth >= 0.2)][col].to_numpy(float), d[d.version == "A"][col].to_numpy(float)))
            rows[(train, m)] = {"AUC 20 ms": round(vals[0], 2), "AUC 40 ms": round(vals[1], 2)}
    print(pd.DataFrame(rows).T.to_string())
    print("\n-- the same for the simple readings by density of the plateau (thirds of the wells; all spike-train statistics pooled; 20 ms)")
    d = syn[syn.sigma_ms == 20].copy()
    d["third"] = pd.qcut(d.density, 3, labels=["sparse", "middle", "dense"])
    rows = {}
    for third, v in d.groupby("third", observed=True):
        rows[f"{third} ({v.density.min():.1f}-{v.density.max():.1f} spikes per bin)"] = {m: round(auc(v[v.version.isin(['B', 'C']) & (v.depth >= 0.2)][c].to_numpy(float), v[v.version == 'A'][c].to_numpy(float)), 2)
                                                                                         for m, c in STATS.items()}
    print(pd.DataFrame(rows).T.to_string())
    print("\n== sensitivity at the same false-positive rate: threshold of each statistic set so that 1 of the 24 A wells (per spike-train statistic) is called yes; share of B and C wells above it")
    rows = {}
    for train, t in syn.groupby("background", sort=False):
        for sg in (20, 40):
            d = t[t.sigma_ms == sg]
            row = {}
            for m, col in STATS.items():
                neg = np.sort(d[d.version == "A"][col].dropna().to_numpy(float))
                if len(neg) < 2:
                    continue
                thr = neg[-2]
                for depth in (0.2, 0.4):
                    pos = d[d.version.isin(["B", "C"]) & (d.depth == depth)][col].to_numpy(float)
                    row[f"{m}, depth {depth:g}"] = f"{int(np.nansum(pos > thr))}/{len(pos)}"
            rows[(train, f"{sg} ms")] = row
    print(pd.DataFrame(rows).T.to_string())
    print("\n== old reading wrong -> new right, old right -> new wrong (new = one hump + other half; wells A and B, C at depth 0.2 and 0.4; all spike-train statistics)")
    for sg in (20, 40):
        d = syn[(syn.sigma_ms == sg) & (syn.version.isin(["A", "B", "C"])) & ((syn.depth >= 0.2) | (syn.version == "A"))]
        rows = {}
        for old in list(ch.SIMPLE) + ["one hump", "other half", "same minus other", "native"]:
            for new in ("one hump + other half", "other half"):
                if old == new:
                    continue
                o_ok, n_ok, n_abs = d[old] == d.truth, d[new] == d.truth, d[new] == "abstain"
                rows[(old, new)] = {"both right": int((o_ok & n_ok).sum()), "old wrong, new right": int((~o_ok & n_ok).sum()), "old right, new wrong": int((o_ok & ~n_ok & ~n_abs).sum()),
                                    "both wrong": int((~o_ok & ~n_ok & ~n_abs).sum()), "new abstains": int(n_abs.sum()), "judgments": len(d)}
        print(f"-- {sg} ms")
        print(pd.DataFrame(rows).T.to_string())
    print("\n== R4: label of the read-out among the wells that the other half recognises (depth 0.2 and 0.4)")
    for sg in (20, 40):
        d = syn[(syn.sigma_ms == sg) & syn.version.isin(["B", "C"]) & (syn.depth >= 0.2) & (syn["other half"] == "yes")]
        print(f"-- {sg} ms")
        print(pd.crosstab([d.background, d.version], d.label).to_string())
    print("\n== R5: outer starts per minute, version / R of the same well (20 ms rows; the events do not depend on the filter)")
    d = syn[syn.sigma_ms == 20]
    g = d[d.version != "R"].groupby(["background", "version"])["starts (ratio)"]
    print(pd.DataFrame({"median": g.median().round(3), "within 0.8-1.25": g.apply(lambda v: f"{int(((v > 0.8) & (v < 1.25)).sum())}/{len(v)}"), "within 1.4-1.6": g.apply(lambda v: f"{int(((v > 1.4) & (v < 1.6)).sum())}/{len(v)}")}).to_string())
    print("\n-- what the simple readings say about N (only the number of events rose 1.5-fold; truth for 'more common rises inside events': no)")
    print(pd.DataFrame({m: d[d.version == "N"].groupby("background")[m].apply(rate) for m in ch.SIMPLE}).to_string())
    f = OUT / "d_challenge_real.csv"
    if f.exists():
        real_t = pd.read_csv(f)
        print("\n== real backgrounds: statements on the untouched recordings (yes = a common rise beyond one rise and fall is stated before anything is written)")
        u = real_t[real_t.version == "untouched"]
        print(pd.DataFrame({(m, sg): u[u.sigma_ms == sg].groupby("background")[m].apply(rate) for m in ("one hump", "other half", "one hump + other half", "native") for sg in (20, 40)}).to_string())
        print(pd.crosstab([u.background, u.sigma_ms], u.label).to_string())
        for bg, t in real_t[real_t.version != "untouched"].groupby("background", sort=False):
            table(pd.concat([t, any_width(t)]), f"tails written into real wells: {bg} ({t.well.nunique()} wells)")
        print("\n-- the same, only wells whose untouched recording the other half does NOT call a shared rise at that width")
        keep = u[u["other half"] != "yes"][["background", "well", "sigma_ms"]]
        t = real_t[real_t.version != "untouched"].merge(keep, on=["background", "well", "sigma_ms"])
        for bg, v in t.groupby("background", sort=False):
            table(v, f"{bg} ({v.well.nunique()} wells with a quiet read-out before writing)")
        print("\n== real backgrounds, label of the read-out among recognised wells")
        d = real_t[real_t.version.isin(["B", "C"]) & (real_t["other half"] == "yes")]
        print(pd.crosstab([d.background, d.sigma_ms, d.version], d.label).to_string())


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 400)
    pd.set_option("display.max_columns", 60)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ["synthetic", "real", "score"]:
        {"synthetic": synthetic, "real": real, "score": score}[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
