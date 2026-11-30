#!/usr/bin/env python
"""Round 8, extension (third idea of the round-7 review): can the number of peaks that a peak detector reports
on a stretch of sustained firing be computed beforehand, from how long the stretch is, how fast it fires and
how wide the smoothing filter is - with no discrete re-activation anywhere? (discovery)

  theory   Smoothed white Gaussian noise: local maxima per second against sqrt(3/2) / (2 pi sigma) (Rice's
           formula for a Gaussian kernel of standard deviation sigma); and the share of those maxima that
           pass a prominence threshold and a minimum distance, as a function of prominence / noise SD.
  lookup   The detector of the round-6 review (10-ms bins, Gaussian smoothing, height 1.5, prominence 1.0
           spikes per bin, peaks at least 80 ms apart) on plateaus of independent counts: expected peaks as
           a function of plateau length D, mean count per bin mu and dispersion phi (variance / mean).
           Nothing recorded enters this table.
  predict  For every outer event of a recording (cut by the causal rule, which does not look for peaks), on
           the detection half of the electrodes. Three nulls, none of them fitted to a peak count:
             flat      the event as a plateau of its own length D and mean count mu: a(mu, phi) + b(mu, phi) D
                       from the table, phi = phi_0;
             one hump  the counts of the event replaced by their best fit that rises to one mode and falls
                       after it; independent counts of dispersion phi_0 drawn around it 20 times; the same
                       detector counts the peaks;
             one hump, matched  the same with the dispersion measured at the width of the filter in use;
             one hump, private  the same with only that part of the single-electrode fluctuation at the width
                       of the filter which the other electrodes of the half do not show (the principal null).
           phi_0 = the dispersion the pooled 10-ms count would have if the electrodes were independent: sum
           of the single-electrode variances around their own slow envelopes (Gaussian, SD 250 ms) / sum of
           their means, over all bins of the events. It ignores serial correlation (refractoriness, private
           bursts) and contains the onset, which a 250-ms envelope cannot follow.
           phi_s (matched) = the same sum of single-electrode variances after smoothing with the filter of
           the detector, inside the events only (from 300 ms after the start to 100 ms before the end, events
           of at least 0.6 s), divided by what white noise of unit dispersion would leave after the same two
           filters. Refractoriness lowers it, private bursts raise it - and so does every wave that the
           electrodes share, which is the thing under test.
           phi_p (private) = each electrode's smoothed count inside the events regressed (through the origin)
           on the smoothed count of the other electrodes; the residual variances, corrected for the private
           noise of the others that the regressor carries, summed, and divided by what white noise of unit
           dispersion keeps after the filter. Shared waves drop out; an electrode whose share of the firing
           changes in the course of an event still counts as private fluctuation.
           The reported and the computed peaks are also split into the first 300 ms of an event and the rest.
           Figshare (48 wells, two cultures) and Tampere hPSC wells; four filter widths.
  truth    The nulls on synthetic wells whose truth is known: single peaks, a smooth plateau, true inner
           waves 200 ms and 400 ms apart.
  readout  The peaks beyond the null against an independent read-out: the firing of the other half of the
           electrodes at the later peaks of each event, relative to 100 ms before and after (round 7,
           results/round7/u_surrogates_*.csv, computed before this null existed).

    python -I analysis/127_r8_peak_null.py theory lookup predict truth readout
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netresp import waves as wv                                 # noqa: E402
from netresp.config import project_path                         # noqa: E402

OUT = project_path("results", "round8")
SEED = 20261130
BIN = 0.010
SIGMAS = (1, 2, 4, 8)                       # bins: 10, 20, 40, 80 ms
HEIGHT, PROM, DIST = 1.5, 1.0, 8            # the review's detector
SLOW = 25                                   # bins: the slow envelope of a single electrode (250 ms)
MUS = np.array([0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32])
PHIS = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0])
DS = np.array([20, 60, 150, 400])           # plateau lengths in bins: 0.2, 0.6, 1.5, 4 s
NULLS = (("flat", "flat plateau"), ("hump", "one hump"), ("humps", "one hump, matched dispersion"), ("humpp", "one hump, private dispersion"))
MAIN = "humpp"


def detect(x: np.ndarray, sb: int) -> np.ndarray:
    return find_peaks(gaussian_filter1d(x, sb), height=HEIGHT, prominence=PROM, distance=DIST)[0]


def theory() -> None:
    rng = np.random.default_rng(SEED)
    n = 2_000_000
    x = rng.normal(size=n)
    rows = []
    for sb in SIGMAS:
        y = gaussian_filter1d(x, sb)
        mx = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:])).size
        rows.append({"sigma (ms)": int(1000 * sb * BIN), "maxima per second, simulated": mx / (n * BIN), "sqrt(3/2) / (2 pi sigma)": np.sqrt(1.5) / (2 * np.pi * sb * BIN),
                     "SD of the smoothed noise, simulated": y.std(), "1 / sqrt(2 sqrt(pi) sigma_bins)": 1 / np.sqrt(2 * np.sqrt(np.pi) * sb)})
    t = pd.DataFrame(rows)
    print("== smoothed white Gaussian noise: every local maximum (10-ms samples; the formula is for continuous time)")
    print(t.round(3).to_string(index=False))
    # share of the maxima that survive a prominence threshold and the minimum distance (sigma = 20 ms, distance 80 ms)
    y = gaussian_filter1d(x, 2)
    s = y.std()
    all_max = find_peaks(y)[0].size
    rows = []
    for z in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
        rows.append({"prominence / noise SD": z, "share of maxima kept (prominence only)": find_peaks(y, prominence=z * s if z else None)[0].size / all_max,
                     "with peaks at least 80 ms apart": find_peaks(y, prominence=z * s if z else None, distance=DIST)[0].size / all_max})
    g = pd.DataFrame(rows)
    g.to_csv(OUT / "p_prominence_curve.csv", index=False)
    print("\n-- sigma = 20 ms: what a prominence threshold and a minimum distance leave of the maxima")
    print(g.round(3).to_string(index=False))
    t.to_csv(OUT / "p_theory.csv", index=False)


def draw(rng, mean: np.ndarray, phi: float) -> np.ndarray:
    """Independent counts with the given means and variance = phi x mean: binomial below 1 (the number of
    trials is rounded up or down at random so that the mean is kept), Poisson at 1, negative binomial above."""
    mean = np.asarray(mean, float)
    if abs(phi - 1.0) < 0.02:
        return rng.poisson(mean).astype(float)
    if phi < 1.0:
        n = mean / (1.0 - phi)
        n = np.floor(n) + (rng.random(mean.shape) < (n - np.floor(n)))
        return rng.binomial(n.astype(np.int64), 1.0 - phi).astype(float)
    out = np.zeros(mean.shape)
    pos = mean > 0
    out[pos] = rng.negative_binomial(mean[pos] / (phi - 1.0), 1.0 / phi)
    return out


def one_hump(x: np.ndarray) -> np.ndarray:
    """Least-squares fit to the counts of an event that rises to one mode and falls after it (the mode is
    placed at the maximum of the counts smoothed over 50 ms)."""
    from sklearn.isotonic import isotonic_regression
    x = np.asarray(x, float)
    if x.size < 3:
        return x
    k = int(np.argmax(gaussian_filter1d(x, 5, mode="constant")))        # silence outside the event, not its mirror image
    up, down = isotonic_regression(x[:k + 1], increasing=True), isotonic_regression(x[k:], increasing=False)
    return np.concatenate([up[:-1], [max(up[-1], down[0])], down[1:]])


def white_left(sb: int, slow: int = SLOW) -> float:
    """Variance that white noise of unit variance keeps after 'smoothed with sb' minus 'smoothed with slow'."""
    return 1 / (2 * np.sqrt(np.pi) * sb) - 2 / np.sqrt(2 * np.pi * (sb ** 2 + slow ** 2)) + 1 / (2 * np.sqrt(np.pi) * slow)


def private_dispersion(c: np.ndarray, use: np.ndarray, sb: int) -> float:
    """Dispersion of the pooled count that the electrode-private fluctuations at filter width sb amount to."""
    y = np.array([gaussian_filter1d(ce, sb)[use] for ce in c])
    tot, n = y.sum(0), len(y)
    a, res = np.zeros(n), np.zeros(n)
    for e in range(n):
        o = tot - y[e]
        a[e] = (y[e] @ o) / (o @ o) if (o @ o) > 0 else 0.0
        res[e] = np.mean((y[e] - a[e] * o) ** 2)
    v = np.clip(np.linalg.solve(np.eye(n) + (a ** 2)[:, None] * (1 - np.eye(n)), res), 0, None)
    return float(v.sum() * 2 * np.sqrt(np.pi) * sb / tot.mean())


def lookup(reps: int = 400) -> None:
    rng = np.random.default_rng(SEED + 1)
    rows = []
    for sb in SIGMAS:
        for mu in MUS:
            for phi in PHIS:
                for d in DS:
                    gap = 150
                    x = np.zeros((reps, d + gap), dtype=float)
                    x[:, :d] = draw(rng, np.full((reps, d), mu), phi)
                    rows.append({"sigma_bins": sb, "mu": mu, "phi": phi, "D_bins": d, "peaks": detect(x.ravel(), sb).size / reps})
    t = pd.DataFrame(rows)
    # peaks = a + b * D (seconds), fitted over the four lengths
    fit = []
    for (sb, mu, phi), d in t.groupby(["sigma_bins", "mu", "phi"]):
        b, a = np.polyfit(d.D_bins * BIN, d.peaks, 1)
        fit.append({"sigma_bins": sb, "mu": mu, "phi": phi, "a": a, "b": b, "worst misfit": float(np.abs(a + b * d.D_bins * BIN - d.peaks).max())})
    f = pd.DataFrame(fit)
    t.to_csv(OUT / "p_lookup_raw.csv", index=False)
    f.to_csv(OUT / "p_lookup.csv", index=False)
    q = f[f.sigma_bins == 2]
    print("\n== plateaus of independent counts through the review's detector (sigma 20 ms): peaks per second of plateau (b); rows = mean count per 10-ms bin, columns = variance / mean")
    print(q.pivot(index="mu", columns="phi", values="b").round(2).to_string())
    print("-- peaks at zero length (a), Poisson: " + ", ".join(f"mu {m:g}: {v:.2f}" for m, v in q[q.phi == 1.0].set_index("mu").a.items()))
    print(f"   largest departure from a straight line in D: {f['worst misfit'].max():.2f} peaks")
    # closed form against the table: rate of maxima x share kept at prominence / SD, SD = sqrt(phi mu / (2 sqrt(pi) sigma_bins))
    g = pd.read_csv(OUT / "p_prominence_curve.csv")
    z = PROM / np.sqrt(q.phi * q.mu / (2 * np.sqrt(np.pi) * 2))
    approx = np.sqrt(1.5) / (2 * np.pi * 2 * BIN) * np.interp(z, g["prominence / noise SD"], g["with peaks at least 80 ms apart"])
    for lo, hi, lab in ((3, 99, "mu >= 3"), (1, 2.5, "mu 1 to 2"), (0, 0.75, "mu below 1")):
        ok = (q.mu >= lo) & (q.mu <= hi) & (q.b > 0.05)
        print(f"   closed form (Rice rate x share kept) against the table, {lab}: median ratio {np.median(approx[ok] / q.b[ok]):.2f}, range {np.min(approx[ok] / q.b[ok]):.2f}-{np.max(approx[ok] / q.b[ok]):.2f}")
    print("\n-- the same for the four filter widths, Poisson counts: peaks per second of plateau")
    print(f[f.phi == 1.0].pivot(index="mu", columns="sigma_bins", values="b").rename(columns=lambda s: f"{int(10 * s)} ms").round(2).to_string())


class Null:
    def __init__(self):
        f = pd.read_csv(OUT / "p_lookup.csv")
        from scipy.interpolate import RegularGridInterpolator
        self.fa, self.fb = {}, {}
        for sb, d in f.groupby("sigma_bins"):
            a = d.pivot(index="mu", columns="phi", values="a").to_numpy()
            b = d.pivot(index="mu", columns="phi", values="b").to_numpy()
            self.fa[sb] = RegularGridInterpolator((np.log(MUS), PHIS), a)
            self.fb[sb] = RegularGridInterpolator((np.log(MUS), PHIS), b)

    def peaks(self, sb: int, mu, phi, d_s):
        mu = np.clip(np.asarray(mu, float), MUS[0], MUS[-1])
        phi = np.clip(np.asarray(phi, float), PHIS[0], PHIS[-1])
        pts = np.column_stack([np.log(mu), np.broadcast_to(phi, mu.shape)])
        return np.maximum(self.fa[sb](pts) + self.fb[sb](pts) * np.asarray(d_s, float), 0.0)


def one_recording(rec, half, null: Null, rng, sims: int = 20) -> dict | None:
    P = wv.WaveParams()
    c = wv.binned(rec, half, BIN).astype(float)
    pooled = c.sum(0)
    bouts = wv.detect_waves(c.astype(np.int32), P)
    if len(bouts) < 5:
        return None
    new = np.concatenate(([True], (bouts[1:, 0] - bouts[:-1, 1]) >= 100))
    ev_id = np.cumsum(new) - 1
    ev = np.array([(max(bouts[ev_id == k][0, 0] - 5, 0), bouts[ev_id == k][-1, 1]) for k in range(1, ev_id[-1])])       # first and last dropped
    if len(ev) < 10:
        return None
    mask, inner = np.zeros(pooled.size, bool), np.zeros(pooled.size, bool)
    for s, e in ev:
        mask[s:e] = True
        if e - s >= 60:
            inner[s + 30:e - 10] = True
    slow = [gaussian_filter1d(ce, SLOW) for ce in c]
    mean_all = pooled[mask].mean()
    phi0 = sum(np.var((ce - sl)[mask]) for ce, sl in zip(c, slow)) / mean_all
    phi_pool = np.var((pooled - np.sum(slow, 0))[mask]) / mean_all
    use = inner if inner.sum() >= 300 else mask
    phis = {sb: sum(np.var((gaussian_filter1d(ce, sb) - sl)[use]) for ce, sl in zip(c, slow)) / (white_left(sb) * pooled[use].mean()) for sb in SIGMAS}
    phip = {sb: private_dispersion(c, use, sb) for sb in SIGMAS}
    d_s = (ev[:, 1] - ev[:, 0]) * BIN
    mu = np.array([pooled[s:e].mean() for s, e in ev])
    out = {"events": len(ev), "minutes": rec.duration / 60.0, "duration": float(np.median(d_s)), "mu": float(np.median(mu)), "phi0": float(phi0), "phi_pool": float(phi_pool),
           "inside share": float(inner.sum() / mask.sum()), **{f"phis {sb}": float(v) for sb, v in phis.items()}, **{f"phip {sb}": float(v) for sb, v in phip.items()}}
    # one hump per event, laid out one after the other with silences in between
    hump = np.concatenate([np.concatenate([np.zeros(10), one_hump(pooled[s:e]), np.zeros(30)]) for s, e in ev])
    early = np.concatenate([np.concatenate([np.zeros(10, bool), np.arange(e - s) < 30, np.zeros(30, bool)]) for s, e in ev])       # first 300 ms of each event
    base = [draw(rng, hump, float(np.clip(phi0, 0.2, 4.0))) for _ in range(sims)]
    for sb in SIGMAS:
        pk = detect(pooled, sb)
        out[f"obs {sb}"] = float(np.mean([int(((pk >= s) & (pk < e + 5)).sum()) for s, e in ev]))
        out[f"obs early {sb}"] = float(np.mean([int(((pk >= s) & (pk < min(s + 30, e))).sum()) for s, e in ev]))
        out[f"flat {sb}"] = float(null.peaks(sb, mu, phi0, d_s).mean())
        out[f"hump {sb}"] = float(np.mean([detect(x, sb).size for x in base]) / len(ev))
        ph = float(np.clip(phis[sb], 0.2, 4.0))
        out[f"humps {sb}"] = float(np.mean([detect(draw(rng, hump, ph), sb).size for _ in range(sims)]) / len(ev))
        found = [detect(draw(rng, hump, float(np.clip(phip[sb], 0.2, 4.0))), sb) for _ in range(sims)]
        out[f"humpp {sb}"] = float(np.mean([f.size for f in found]) / len(ev))
        out[f"humpp early {sb}"] = float(np.mean([early[f].sum() for f in found]) / len(ev))
    return out


def predict() -> None:
    from scipy.stats import spearmanr
    from netresp.io import figshare, tampere
    null = Null()
    rng = np.random.default_rng(SEED + 2)
    rows = []
    for r in figshare.load():
        el = wv.active(r)
        for swap, half in enumerate(wv.halves(el)):
            o = one_recording(r, half, null, rng)
            if o:
                rows.append({"group": f"mouse {r.meta['day'] - 16}, {'bicuculline' if r.condition == 'BIC' else 'control'}", "unit": r.unit, "swap": swap, **o})
    for prep, lab in (("tampere_hpsc", "hPSC"), ("tampere_rat", "rat")):
        pre, post = tampere.load_stage(prep, "baseline"), tampere.load_stage(prep, "post")
        for w in sorted(pre):
            el = wv.active(pre[w])
            for name, rec in ((f"{lab}, baseline (all wells)", pre[w]),) + (((f"{lab}, after gabazine", post[w]),) if pre[w].condition == "Gabazine" else ()):
                for swap, half in enumerate(wv.halves(el)):
                    if len(half) >= 6:
                        o = one_recording(rec, half[:6], null, rng)    # six electrodes, as the thresholds were set for six
                        if o:
                            rows.append({"group": name, "unit": f"{lab.lower()}|{w}", "swap": swap, **o})
    t = pd.DataFrame(rows)
    u = t.groupby(["group", "unit"], sort=False).mean(numeric_only=True).reset_index()
    u.to_csv(OUT / "p_predicted_wells.csv", index=False)
    g = u.groupby("group", sort=False)
    print("\n== what the events look like (medians over wells; detection half of the electrodes)")
    print(pd.DataFrame({"wells": g.size(), "event length (s)": g["duration"].median().round(2), "count per 10-ms bin": g["mu"].median().round(1), "dispersion, 10-ms bins (phi_0)": g["phi0"].median().round(2),
                        "of the pooled count": g["phi_pool"].median().round(2), **{f"matched, {10 * sb} ms": g[f"phis {sb}"].median().round(2) for sb in SIGMAS},
                        **{f"private, {10 * sb} ms": g[f"phip {sb}"].median().round(2) for sb in SIGMAS},
                        "share of event time used for the matched one": g["inside share"].median().round(2)}).to_string())
    for sb in SIGMAS:
        print(f"\n== peaks per outer event, filter SD {10 * sb} ms: reported by the detector, and computed with no second rise in any event (medians over wells)")
        tab = pd.DataFrame({"reported": g[f"obs {sb}"].median().round(2), **{f"computed, {lab}": g[f"{k} {sb}"].median().round(2) for k, lab in NULLS}})
        for k, lab in NULLS:
            tab[f"reported / {lab}"] = g.apply(lambda d: (d[f"obs {sb}"] / d[f"{k} {sb}"]).median()).round(2)
        tab["wells above 1.25 x private"] = g.apply(lambda d: f"{int((d[f'obs {sb}'] > 1.25 * d[f'{MAIN} {sb}']).sum())}/{len(d)}")
        tab["wells below 0.8 x private"] = g.apply(lambda d: f"{int((d[f'obs {sb}'] < 0.8 * d[f'{MAIN} {sb}']).sum())}/{len(d)}")
        print(tab.to_string())
        print("   first 300 ms of an event / the rest: " + "; ".join(f"{k}: reported {d[f'obs early {sb}'].median():.2f} / {(d[f'obs {sb}'] - d[f'obs early {sb}']).median():.2f}, "
                                                                   f"computed {d[f'{MAIN} early {sb}'].median():.2f} / {(d[f'{MAIN} {sb}'] - d[f'{MAIN} early {sb}']).median():.2f}" for k, d in g))
        const = np.abs(np.log(u[f"obs {sb}"] / u[f"obs {sb}"].median())).median()
        for k, lab in NULLS:
            err = np.log(u[f"obs {sb}"] / u[f"{k} {sb}"])
            print(f"   all {len(u)} wells, {lab}: rank correlation {spearmanr(u[f'obs {sb}'], u[f'{k} {sb}'])[0]:+.2f}; ln(reported / computed) median {err.median():+.2f}, "
                  f"quartiles {err.quantile(.25):+.2f} to {err.quantile(.75):+.2f}; median absolute {err.abs().median():.2f}")
        print(f"   one number for every well (the median of the reported) would leave a median absolute ln error of {const:.2f}")
    # the three sources of wells separately (mouse culture 1, mouse culture 2, hPSC plate), principal null
    print("\n-- by source, principal null (one hump, private dispersion): rank correlation / median absolute ln error / median ln(reported / computed)")
    for name, d in (("mouse 1", u[u.group.str.startswith("mouse 1")]), ("mouse 2", u[u.group.str.startswith("mouse 2")]), ("hPSC", u[u.group.str.startswith("hPSC")]), ("rat", u[u.group.str.startswith("rat")])):
        d = d[(d[[f"obs {sb}" for sb in SIGMAS]] > 0).all(axis=1)]
        print(f"   {name}, {len(d)} wells: " + "; ".join(f"{10 * sb} ms {spearmanr(d[f'obs {sb}'], d[f'{MAIN} {sb}'])[0]:+.2f} / {np.log(d[f'obs {sb}'] / d[f'{MAIN} {sb}']).abs().median():.2f} / "
                                                           f"{np.log(d[f'obs {sb}'] / d[f'{MAIN} {sb}']).median():+.2f}" for sb in SIGMAS))
    print("\n-- 'more bursts' per minute, bicuculline wells / control wells (ratio of medians): reported by the detector, and computed with no second rise in any event")
    res = []
    for day in (1, 2):
        a, b = u[u.group == f"mouse {day}, bicuculline"], u[u.group == f"mouse {day}, control"]
        for sb in SIGMAS:
            rate = lambda d, k: (d["events"] / d["minutes"] * d[f"{k} {sb}"]).median()     # noqa: E731
            res.append({"culture": day, "sigma (ms)": int(10 * sb), "reported": rate(a, "obs") / rate(b, "obs"), "computed, flat": rate(a, "flat") / rate(b, "flat"),
                        "computed, one hump": rate(a, "hump") / rate(b, "hump"), "computed, matched": rate(a, "humps") / rate(b, "humps"), "computed, private": rate(a, MAIN) / rate(b, MAIN),
                        "outer events": (a["events"] / a["minutes"]).median() / (b["events"] / b["minutes"]).median(),
                        "peaks per event, bicuculline: reported": a[f"obs {sb}"].median(), "private": a[f"{MAIN} {sb}"].median(), "control: reported": b[f"obs {sb}"].median(), "control: private": b[f"{MAIN} {sb}"].median()})
    r = pd.DataFrame(res)
    r.to_csv(OUT / "p_ratio_by_filter.csv", index=False)
    print(r.round(2).to_string(index=False))


def truth() -> None:
    from netresp import bench
    null = Null()
    rng = np.random.default_rng(SEED + 3)
    rows = []
    for name, par in (("single peaks, nothing after them", {}), ("smooth plateau of 1.5 s, no wave in it", {"plateau_s": 1.5}), ("four true inner waves, 200 ms apart", {"inner": 4}),
                      ("four true inner waves, 400 ms apart", {"inner": 4, "inner_gap_s": 0.4}), ("plateau of 1.5 s and four true waves, 400 ms apart", {"inner": 4, "inner_gap_s": 0.4, "plateau_s": 1.5})):
        for _ in range(8):
            rec, _truth = bench.synth_well(rng, **par)
            o = one_recording(rec, wv.halves(wv.active(rec))[0], null, rng)
            if o:
                rows.append({"truth": name, **o})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "p_truth_wells.csv", index=False)
    g = t.groupby("truth", sort=False)
    print("\n== the nulls on synthetic wells with known truth (medians of 8 wells; six electrodes read)")
    print(pd.DataFrame({"dispersion, 10-ms bins": g["phi0"].median().round(2), **{f"matched, {10 * sb} ms": g[f"phis {sb}"].median().round(2) for sb in SIGMAS},
                        **{f"private, {10 * sb} ms": g[f"phip {sb}"].median().round(2) for sb in SIGMAS}}).to_string())
    for sb in SIGMAS:
        print(f"-- filter SD {10 * sb} ms")
        print(pd.DataFrame({"reported": g[f"obs {sb}"].median().round(2), **{f"computed, {lab}": g[f"{k} {sb}"].median().round(2) for k, lab in NULLS},
                            "reported / private": g.apply(lambda d: (d[f"obs {sb}"] / d[f"{MAIN} {sb}"]).median()).round(2),
                            "wells above 1.25 x private": g.apply(lambda d: f"{int((d[f'obs {sb}'] > 1.25 * d[f'{MAIN} {sb}']).sum())}/{len(d)}")}).to_string())


def readout() -> None:
    from scipy.stats import spearmanr
    u = pd.read_csv(OUT / "p_predicted_wells.csv")
    col = "peaks: unseen electrodes at later peaks"
    r7 = pd.concat([pd.read_csv(project_path("results", "round7", f"u_surrogates_{f}.csv")) for f in ("figshare", "tampere")])
    r7 = r7[r7.kind == "real"]
    names = {"figshare DIV17 Control": "mouse 1, control", "figshare DIV17 BIC": "mouse 1, bicuculline", "figshare DIV18 Control": "mouse 2, control", "figshare DIV18 BIC": "mouse 2, bicuculline",
             "tampere_hpsc baseline, all wells": "hPSC, baseline (all wells)", "tampere_hpsc Gabazine after": "hPSC, after gabazine"}
    r7 = r7[r7.group.isin(names)].assign(group=lambda d: d.group.map(names), unit=lambda d: d.unit.str.replace("tampere_hpsc|", "hpsc|", regex=False))[["group", "unit", col]].rename(columns={col: "unseen"})
    m = u.merge(r7, on=["group", "unit"], how="inner")
    m.to_csv(OUT / "p_readout_wells.csv", index=False)
    print(f"\n== the peaks beyond the null against an independent read-out ({len(m)} of {len(u)} wells have the round-7 number)")
    print("   read-out = firing of the other half of the electrodes at the later peaks of an event / 100 ms before and after (1 = the other electrodes show nothing)")
    g = m.groupby("group", sort=False)
    print(pd.DataFrame({"wells": g.size(), "other electrodes at later peaks": g["unseen"].median().round(3), **{f"reported / private, {10 * sb} ms": g.apply(lambda d: (d[f"obs {sb}"] / d[f"{MAIN} {sb}"]).median()).round(2) for sb in SIGMAS},
                        "reported peaks per event, 20 ms": g["obs 2"].median().round(2)}).to_string())
    rows = []
    for name, d in [("all wells", m), ("mouse wells", m[m.group.str.startswith("mouse")]), ("mouse 1", m[m.group.str.startswith("mouse 1")]), ("mouse 2", m[m.group.str.startswith("mouse 2")]),
                    ("mouse 2, bicuculline", m[m.group == "mouse 2, bicuculline"]), ("hPSC wells", m[m.group.str.startswith("hPSC")])]:
        d = d.dropna(subset=["unseen"])
        row = {"wells": name, "n": len(d), "reported peaks per event (20 ms)": spearmanr(d["obs 2"], d["unseen"])[0]}
        for sb in SIGMAS:
            row[f"reported / private, {10 * sb} ms"] = spearmanr(d[f"obs {sb}"] / d[f"{MAIN} {sb}"], d["unseen"])[0]
        rows.append(row)
    print("-- rank correlation with the read-out of the other electrodes, across wells")
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    # the simplest use: call a well 'has inner waves' when the reported count is above 1.25 x the null
    for k, lab in NULLS[1:]:
        for sb in (2, 4, 8):
            flag = m[f"obs {sb}"] > 1.25 * m[f"{k} {sb}"]
            print(f"   wells above 1.25 x '{lab}' at {10 * sb} ms: {int(flag.sum())}; read-out of the other electrodes, median {m.unseen[flag].median():.3f} "
                  f"against {m.unseen[~flag].median():.3f} in the other {int((~flag).sum())}; by group: " + ", ".join(f"{g_} {int(v)}" for g_, v in flag.groupby(m.group, sort=False).sum().items() if v))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 360)
    pd.set_option("display.max_columns", 40)
    OUT.mkdir(exist_ok=True)
    steps = {"theory": theory, "lookup": lookup, "predict": predict, "truth": truth, "readout": readout}
    for name in sys.argv[1:] or list(steps):
        steps[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
