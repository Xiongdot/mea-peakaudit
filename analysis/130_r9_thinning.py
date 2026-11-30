#!/usr/bin/env python
"""Round 9, V1: deleting spikes at random inside fixed events - does the peak detector report MORE peaks? (discovery)

  replicate  The experiment of the round-8 review, recomputed from the raw Figshare files with our own code:
             first 900 s, 10-ms bins, the 12 electrodes of a well in the order of their channel label; one
             half of the electrodes (every second one) fixes the events (at least 3 electrodes active within
             the last 50 ms to start, at most 1 to end, joined when less than 1 s apart), the other half is
             smoothed (Gaussian, SD 20 or 40 ms) and searched for peaks inside the events (height 1.5,
             prominence 1.0, at least 80 ms apart); the halves are swapped. Three read-outs: all spikes; the
             smoothed count multiplied by q; every spike kept with probability q (five times).
             Compared well by well with the review's own table (read as data).
  predict    Two predictions written in docs/round9_progress.md before this script was run:
             P2  random deletion moves the counts towards independence (dispersion q*phi + 1 - q), so the
                 parametric null of round 8 should fit the thinned record better than the full one where it
                 was too high (control wells of the first culture);
             P3  the more the null overstates a well, the more its peak count rises when spikes are deleted.
             Events and peaks on the same half of the electrodes, whole recording, as in round 8.

    python -I analysis/130_r9_thinning.py replicate predict
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netresp import peaknull as pn, waves as wv                 # noqa: E402
from netresp.config import project_path                         # noqa: E402

OUT = project_path("results", "round9")
SEED = 20261201
LABEL_ORDER = np.argsort([5, 4, 1, 0, 3, 2, 6, 7, 10, 11, 8, 9])   # position by channel id -> order by channel label (checked on all 48 wells)


def group(r) -> str:
    return f"DIV{r.meta['day']} {'BIC' if r.condition == 'BIC' else 'control'}"


def bins900(r) -> np.ndarray:
    keys = [sorted(r.trains, key=int)[i] for i in LABEL_ORDER]
    out = np.zeros((len(keys), 90000), dtype=np.int64)
    for k, e in enumerate(keys):
        us = np.round(r.trains[e] * 1e6).astype(np.int64)
        out[k] = np.bincount(us[us < 900_000_000] // 10000, minlength=90000)[:90000]
    return out


def review_windows(detect: np.ndarray) -> list:
    """Events of the review: electrodes with a spike in the last 50 ms; start at >= 3, end at <= 1, join < 1 s."""
    cs = np.concatenate([np.zeros((detect.shape[0], 1), dtype=np.int64), np.cumsum(detect, axis=1)], axis=1)
    t = np.arange(detect.shape[1])
    act = ((cs[:, t + 1] - cs[:, np.maximum(t - 4, 0)]) > 0).sum(0)
    start = np.flatnonzero((act >= 3) & ~np.concatenate(([False], act[:-1] >= 3)))
    off = np.flatnonzero(act <= 1)
    k = np.searchsorted(off, start)
    start, end = start[k < len(off)], off[k[k < len(off)]]
    if not len(start):
        return []
    keep = np.concatenate(([True], np.diff(end) != 0))
    start, end = start[keep], end[keep]
    new = np.flatnonzero(start[1:] - end[:-1] >= 100) + 1
    return list(zip(start[np.concatenate(([0], new))], end[np.concatenate((new - 1, [len(end) - 1]))]))


def peaks_in(smooth: np.ndarray, windows: list, scale: float = 1.0) -> int:
    return sum(len(find_peaks(smooth[s:e], height=1.5 * scale, prominence=1.0 * scale, distance=8)[0]) for s, e in windows)


def replicate() -> None:
    from netresp.io import figshare
    rng = np.random.default_rng(SEED)
    rows = []
    for r in figshare.load():
        x = bins900(r)
        for fold in (0, 1):
            w = review_windows(x[fold::2])
            read = x[1 - fold::2].sum(0)
            for sg in (20, 40):
                sm = gaussian_filter1d(read.astype(float), sg / 10)
                full = peaks_in(sm, w)
                for q in (0.75, 0.5, 0.25):
                    rnd = np.mean([peaks_in(gaussian_filter1d(rng.binomial(read, q).astype(float), sg / 10), w) for _ in range(5)])
                    rows.append({"group": group(r), "day": r.meta["day"], "well": r.meta["well"], "fold": fold, "sigma_ms": sg, "q": q, "windows": len(w), "full": full,
                                 "scaled": peaks_in(q * sm, w), "random": rnd})
    t = pd.DataFrame(rows)
    u = t.groupby(["group", "day", "well", "sigma_ms", "q"], sort=False)[["windows", "full", "scaled", "random"]].mean().reset_index()
    u.to_csv(OUT / "t_thinning_wells.csv", index=False)
    print("== deleting spikes inside fixed events (peaks per 900 s; mean of the two halves and five deletions per well, median of wells)")
    for sg in (20, 40):
        d = u[(u.sigma_ms == sg) & (u.q == 0.5)]
        g = d.groupby("group", sort=False)
        tab = pd.DataFrame({"wells": g.size(), "all spikes": g["full"].median(), "count x 0.5": g["scaled"].median(), "half the spikes at random": g["random"].median(),
                            "random half / all, median of wells": g.apply(lambda v: (v["random"] / v["full"]).median()).round(3),
                            "wells: random half > all": g.apply(lambda v: int((v["random"] > v["full"]).sum())), "wells: random half > count x 0.5": g.apply(lambda v: int((v["random"] > v["scaled"]).sum()))})
        print(f"-- filter SD {sg} ms, half the spikes kept")
        print(tab.round(2).to_string())
    print("-- the same at other shares kept, filter SD 20 ms: random / all (median of wells); wells with random > all")
    for q in (0.75, 0.25):
        d = u[(u.sigma_ms == 20) & (u.q == q)]
        print(f"   q = {q}: " + "; ".join(f"{k}: {(v['random'] / v['full']).median():.2f}, {int((v['random'] > v['full']).sum())}/{len(v)}" for k, v in d.groupby("group", sort=False)))
    print("-- bicuculline / control (ratio of group medians), filter SD 20 ms, by share kept: " + "; ".join(
        f"day {day}: " + ", ".join(f"q {q:g}: {u[(u.day == day) & (u.sigma_ms == 20) & (u.q == q) & u.group.str.endswith('BIC')]['random'].median() / u[(u.day == day) & (u.sigma_ms == 20) & (u.q == q) & u.group.str.endswith('control')]['random'].median():.2f}"
                                    for q in (0.75, 0.5, 0.25)) for day in (17, 18)))
    # the review's own per-well numbers, read as data
    ref = project_path("results", "round9", "review_paired_measurement.csv")
    if ref.exists():
        e = pd.read_csv(ref).rename(columns={"p": "q", "peaks": "random_rev", "deterministic": "scaled_rev", "full": "full_rev"})
        m = u.merge(e[["day", "well", "q", "sigma_ms", "random_rev", "scaled_rev", "full_rev"]], on=["day", "well", "q", "sigma_ms"])
        print(f"-- against the review's table ({len(m)} well x setting rows): identical 'all spikes' in {int((m.full == m.full_rev).sum())}, identical 'count x q' in {int((m.scaled == m.scaled_rev).sum())}; "
              f"largest difference all spikes {np.abs(m.full - m.full_rev).max():.2f}, count x q {np.abs(m.scaled - m.scaled_rev).max():.2f}; "
              f"random deletion: median |ln ratio| {np.abs(np.log((m['random'] + 0.5) / (m.random_rev + 0.5))).median():.3f} (different random numbers)")


def predict() -> None:
    from netresp.io import figshare
    rng = np.random.default_rng(SEED + 1)
    det = pn.Detector()
    rows = []
    for r in figshare.load():
        el = wv.active(r)
        for swap, half in enumerate(wv.halves(el)):
            c = wv.binned(r, half, det.bin_s).astype(float)
            pooled = c.sum(0)
            ev = pn.outer_events(c)
            if len(ev) < 10:
                continue
            d = pn.dispersions(c, ev, (2,))
            base = {"group": group(r), "unit": r.unit, "swap": swap, "events": len(ev), "phi0": d["phi0"], "phip": d["private"][2]}
            for q in (1.0, 0.5, 0.25):
                lay, late = pn.hump_layout(pooled, ev, q=q)
                o = pn.observed(pooled, ev, 2, det).sum() if q == 1.0 else np.mean([pn.observed(rng.binomial(pooled.astype(np.int64), q), ev, 2, det).sum() for _ in range(5)])
                row = {**base, "q": q, "O": float(o), "O scaled": float(pn.observed(pooled, ev, 2, det, scale=1.0 / q).sum())}
                for name, phi in (("phi0", d["phi0"]), ("private", d["private"][2])):
                    row[f"E {name}"] = float(pn.expected_parametric(lay, late, q * phi + 1.0 - q, 2, rng, det, 40)[:, 0].mean())
                rows.append(row)
    t = pd.DataFrame(rows)
    u = t.groupby(["group", "unit", "q"], sort=False).mean(numeric_only=True).reset_index()
    u.to_csv(OUT / "t_thinning_null.csv", index=False)
    print("\n== P2: does the parametric null fit the record better after random deletion? (filter SD 20 ms; reported / computed, median of wells; median |ln|)")
    for name in ("private", "phi0"):
        print(f"-- dispersion: {name}")
        tab = {}
        for q in (1.0, 0.5, 0.25):
            d = u[u.q == q]
            g = d.groupby("group", sort=False)
            tab[f"q {q:g}: O / E"] = g.apply(lambda v: (v["O"] / v[f"E {name}"]).median()).round(2)
            tab[f"q {q:g}: |ln|"] = g.apply(lambda v: np.abs(np.log(v["O"] / v[f"E {name}"])).median()).round(2)
        print(pd.DataFrame(tab).to_string())
    full, half = u[u.q == 1.0].set_index("unit"), u[u.q == 0.5].set_index("unit")
    x = np.log(full["O"] / full["E private"])
    y = np.log(half["O"] / full["O"])
    ok = np.isfinite(x) & np.isfinite(y)
    print(f"\n== P3: wells where the null is too high are the wells where deletion adds peaks? rank correlation of ln(O / E) with ln(random half / all) over {int(ok.sum())} wells: "
          f"{spearmanr(x[ok], y[ok])[0]:+.2f} (private dispersion); {spearmanr(np.log(full['O'] / full['E phi0'])[ok], y[ok])[0]:+.2f} (dispersion at 10 ms)")
    for k, v in full.groupby("group", sort=False):
        idx = v.index
        print(f"   {k}: {len(idx)} wells; random half / all {np.exp(y[idx]).median():.2f}; wells with more peaks after deletion {int((y[idx] > 0).sum())}; O / E {np.exp(x[idx]).median():.2f}; within-group rank correlation {spearmanr(x[idx], y[idx])[0]:+.2f}")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 40)
    OUT.mkdir(parents=True, exist_ok=True)
    steps = {"replicate": replicate, "predict": predict}
    for name in sys.argv[1:] or list(steps):
        steps[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
