#!/usr/bin/env python
"""Round 10: one population-peak rule as published, run unchanged on the challenge and on the two real examples.

The rule (Sharf et al., Nat. Commun. 2022, Methods, "Population-averaged spike rate and population bursts"): spikes of
all electrodes summed in 1-ms bins, averaged over a 20-ms sliding window, smoothed with "a 100 ms Gaussian kernel";
peaks where the rate exceeds twice its rms, "minimum peak distance of 1 s". The width of the kernel is read in two
ways: standard deviation 100 ms, and a 100-ms window (standard deviation 20 ms).

For comparison: the detector of this project (20-ms smoothing, peaks at least 80 ms apart) applied to the whole
population rate - "peaks per minute of the smoothed population rate" as a burst count.

    python -I analysis/155_r10_published_rule.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netresp import challenge as ch, peaknull as pn, waves as wv  # noqa: E402
from netresp.config import project_path                         # noqa: E402

OUT = project_path("results", "round10")
RULES = {"published rule, kernel SD 100 ms": 0.100, "published rule, kernel window 100 ms (SD 20 ms)": 0.020}


def published(rec, electrodes, sd_s: float, dt: float = 0.001) -> float:
    """Population-burst peaks per minute by the published rule."""
    n = int(rec.duration / dt)
    x = np.zeros(n)
    for e in electrodes:
        idx = np.floor((rec.trains[e] - rec.t0) / dt).astype(np.int64)
        np.add.at(x, idx[(idx >= 0) & (idx < n)], 1.0)
    y = gaussian_filter1d(uniform_filter1d(x, int(round(0.020 / dt))), sd_s / dt)
    pk = find_peaks(y, height=2.0 * float(np.sqrt(np.mean(y ** 2))), distance=int(round(1.0 / dt)))[0]
    return pk.size / (rec.duration / 60.0)


def ours(rec, electrodes) -> dict:
    det = pn.Detector()
    c = wv.binned(rec, electrodes, det.bin_s).astype(float)
    minutes = rec.duration / 60.0
    a, b = wv.halves(electrodes)
    starts = np.mean([len(pn.outer_events(wv.binned(rec, h, det.bin_s).astype(float))) for h in (a, b)]) / minutes
    half = np.mean([det.peaks(wv.binned(rec, h, det.bin_s).sum(0), 2.0).size for h in (a, b)]) / minutes
    return {"outer starts (this work)": starts, "peaks of the 20-ms population rate, 80 ms apart (halves)": half}


def read(rec, electrodes) -> dict:
    return {**{k: published(rec, electrodes, sd) for k, sd in RULES.items()}, **ours(rec, electrodes)}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
    pd.set_option("display.max_columns", 40)
    OUT.mkdir(parents=True, exist_ok=True)
    cols = list(RULES) + ["outer starts (this work)", "peaks of the 20-ms population rate, 80 ms apart (halves)"]
    # ---- the challenge (Poisson trains; 24 wells): ratio of each version to the single-peak version of the same well
    rows = []
    for k in range(24):
        rng = np.random.default_rng([1000 + k, 99])
        waves, density = int(rng.choice([2, 3, 4])), float(np.exp(rng.uniform(np.log(0.5), np.log(8.0))))
        base, written0 = None, None
        for sc, depth in (("R", 0.0), ("A", 0.0), ("B", 0.4), ("C", 0.4), ("N", 0.0)):
            rec, truth = ch.challenge_well(1000 + k, sc, "poisson", waves=waves, density=density, depth=depth)
            r = read(rec, wv.active(rec))
            if sc == "R":
                base, written0 = r, truth["starts"]
                continue
            rows.append({"well": k, "version": sc, "written starts (ratio)": truth["starts"] / written0, **{c: r[c] / base[c] if base[c] > 0 else np.nan for c in cols}})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "d_published_rule_challenge.csv", index=False)
    print("== challenge wells (Poisson trains, 24 wells): count of each rule, version / single-peak version of the same well; median [min, max]")
    g = t.groupby("version", sort=False)
    print(pd.DataFrame({c: g[c].apply(lambda v: f"{v.median():.2f} [{v.min():.2f}, {v.max():.2f}]") for c in ["written starts (ratio)"] + cols}).to_string())
    n = t[t.version == "N"]
    print("   N (only the number of events rises): count ratio / written ratio, median [min, max]: " + "; ".join(f"{c}: {(n[c] / n['written starts (ratio)']).median():.3f} "
                                                                                                                       f"[{(n[c] / n['written starts (ratio)']).min():.2f}, {(n[c] / n['written starts (ratio)']).max():.2f}]" for c in cols))
    # ---- Figshare plates
    from netresp.io import figshare, tampere
    rows = []
    for r in figshare.load():
        rows.append({"plate": r.meta["day"] - 16, "group": "BIC" if r.condition == "BIC" else "control", "unit": r.unit, **read(r, wv.active(r))})
    f = pd.DataFrame(rows)
    f.to_csv(OUT / "d_published_rule_figshare.csv", index=False)
    m = f.groupby(["plate", "group"])[cols].median()
    print("\n== Figshare plates: group medians per minute, and bicuculline / control")
    print(m.round(2).to_string())
    print((m.xs("BIC", level="group") / m.xs("control", level="group")).round(2).to_string())
    # ---- Tampere hPSC, paired
    pre, post = tampere.load_stage("tampere_hpsc", "baseline"), tampere.load_stage("tampere_hpsc", "post")
    rows = []
    from netresp import calibrate as cal
    for w in sorted(pre):
        if pre[w].condition not in ("Gabazine", "Control"):
            continue
        el = cal.choose(pre[w], 6)
        if len(el) < 12:
            continue
        a, b = read(pre[w], el), read(post[w], el)
        rows.append({"group": "gabazine" if pre[w].condition == "Gabazine" else "vehicle", "unit": str(w), **{c: b[c] / a[c] if a[c] > 0 else np.nan for c in cols}, **{c + " (before, per min)": a[c] for c in cols[:2]}})
    h = pd.DataFrame(rows)
    h.to_csv(OUT / "d_published_rule_hpsc.csv", index=False)
    print("\n== Tampere hPSC wells, after / before (the twelve electrodes of round 9)")
    print(h[["group", "unit"] + cols + [c + " (before, per min)" for c in cols[:2]]].round(2).to_string(index=False))
    print(h.groupby("group")[cols].median().round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
