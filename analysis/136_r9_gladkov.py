#!/usr/bin/env python
"""Round 9, X2: six hippocampal cultures with long superbursts (Gladkov et al. 2018) - real fast structure inside
long events, as a test of what the choice of filter width removes. (discovery)

  spectral  The review's independent reading recomputed with our own code: 4-s windows of 5-ms bins, the tenth of the
            windows with most spikes on electrode half A (at least 50); A picks the strongest frequency in 4-14 Hz;
            half B is read at that frequency against the larger of its two shoulders (0.75-2 Hz away).
  tool      The calibration of analysis/133, unchanged, at filter widths 10, 20, 40 and 80 ms. Sixteen active
            electrodes evenly spaced over the array, eight per half.
            Prediction written before the run (P7): a Gaussian filter of SD 40 ms keeps 4 % of a 10-Hz modulation
            (exp(-2 pi^2 sigma^2 f^2)), so at 40 ms no culture shows an excess; at 10 ms (82 % kept) the four
            cultures with a narrow band do and the two weak ones do not. At 12 Hz the period (83 ms) is next to
            the smallest peak distance of the detector (80 ms): that culture may fail.

    python -I analysis/136_r9_gladkov.py spectral tool
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import detrend

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netresp import peaknull as pn, waves as wv                 # noqa: E402
from netresp.config import project_path                         # noqa: E402
from netresp.io import external                                 # noqa: E402

OUT = project_path("results", "round9")
SEED = 20261204


def spectral() -> None:
    rows = []
    for name, rec in external.gladkov().items():
        el = sorted(rec.trains)
        n = int(rec.duration / 0.005) // 800 * 800
        x = np.zeros((2, n))
        for e in el:
            b = np.floor(rec.trains[e] / 0.005).astype(int)
            np.add.at(x[int(e) % 2], b[b < n], 1)
        x = x.reshape(2, -1, 800)
        f = np.fft.rfftfreq(800, 0.005)
        band = (f >= 4) & (f <= 14)
        for split in (0, 1):
            A, B = (x[0], x[1]) if split == 0 else (x[1], x[0])
            mass = A.sum(1)
            pick = (mass >= np.quantile(mass, 0.9)) & (mass >= 50)
            if not pick.any():
                continue
            FA = np.fft.rfft(detrend(A[pick], axis=1) * np.hanning(800), axis=1)
            FB = np.fft.rfft(detrend(B[pick], axis=1) * np.hanning(800), axis=1)
            k = np.abs(FA[:, band]).argmax(1)
            hz = f[band][k]
            ratio = []
            for j in range(len(hz)):
                left, right = (f >= hz[j] - 2) & (f <= hz[j] - 0.75), (f >= hz[j] + 0.75) & (f <= hz[j] + 2)
                p = np.abs(FB[j, np.flatnonzero(band)[k[j]]]) ** 2
                ratio.append(p / max(np.mean(np.abs(FB[j, left]) ** 2), np.mean(np.abs(FB[j, right]) ** 2), 1e-12))
            rows.append({"culture": name, "split": split, "windows": int(pick.sum()), "frequency (Hz), median": float(np.median(hz)), "power at it / larger shoulder, median": float(np.median(ratio)),
                         "share of windows above 3": float(np.mean(np.array(ratio) > 3))})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "x_gladkov_spectral.csv", index=False)
    print("== narrow-band structure seen by the other half of the electrodes (the review's reading, recomputed)")
    print(t.round(3).to_string(index=False))
    ref = OUT / "review_gladkov_spectral.csv"
    if ref.exists():
        e = pd.read_csv(ref)
        e["culture"] = e.culture.str.replace("gladkov_", "")
        m = t.merge(e, on=["culture", "split"])
        print(f"-- against the review's table ({len(m)} rows): same number of windows in {int((m.windows_x == m.windows_y).sum())}; same median frequency in {int(np.isclose(m['frequency (Hz), median'], m.median_hz_from_A).sum())}; "
              f"largest relative difference of the power ratio {np.max(np.abs(m['power at it / larger shoulder, median'] / m.median_power_vs_larger_local_shoulder - 1)):.4f}")


def tool() -> None:
    rng = np.random.default_rng(SEED)
    det = pn.Detector()
    rows = []
    for name, rec in external.gladkov().items():
        act = wv.active(rec)
        el = [act[i] for i in np.linspace(0, len(act) - 1, 16).round().astype(int)]
        halves = wv.halves(el)
        for swap, (a, b) in enumerate((halves, halves[::-1])):
            for r in pn.calibrate_half(wv.binned(rec, a, det.bin_s), wv.binned(rec, b, det.bin_s), rng, pn.SIGMAS, det, 200):
                rows.append({"culture": name, "minutes": rec.duration / 60.0, "active electrodes": len(act), "swap": swap, **r})
        print(f"   culture {name}: done", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "x_gladkov_tool.csv", index=False)


def show() -> None:
    t = pd.read_csv(OUT / "x_gladkov_tool.csv")
    sp = pd.read_csv(OUT / "x_gladkov_spectral.csv").groupby("culture").mean(numeric_only=True)
    print("\n== the calibration on the six cultures (late peaks; mean of the two halves; statement when both halves agree)")
    ok = t[t.status == "ok"]
    for sg in (10, 20, 40, 80):
        d = ok[ok.sigma_ms == sg]
        u = d.groupby("culture", sort=False).agg(events=("events", "mean"), length=("event length (s)", "mean"), O=("O late", "mean"), E=("E late", "mean"), Ot=("O thin late", "mean"), Et=("E thin late", "mean"),
                                                En=("E native late", "mean"), same=("readout contrast", "mean"), other=("readout other event", "mean"))
        for nm, col in (("one hump", "one hump: late"), ("thinned", "thinned: late"), ("native", "native: late")):
            u[nm] = d.groupby("culture", sort=False)[col].agg(lambda v: v.iloc[0] if v.nunique() == 1 else "halves disagree")
        u["O/E hump"], u["O/E thin"], u["O/E native"] = u.O / u.E, u.Ot / u.Et, u.O / u.En
        u["narrow band (B)"] = [sp.loc[int(k), "power at it / larger shoulder, median"] if int(k) in sp.index else np.nan for k in u.index]
        u["Hz"] = [sp.loc[int(k), "frequency (Hz), median"] if int(k) in sp.index else np.nan for k in u.index]
        print(f"-- filter SD {sg} ms (kept of a 10-Hz modulation: {100 * np.exp(-2 * np.pi ** 2 * (sg / 1000) ** 2 * 100):.1f} %)")
        print(u[["events", "length", "O", "E", "O/E hump", "one hump", "O/E thin", "thinned", "En", "O/E native", "native", "same", "other", "narrow band (B)", "Hz"]].round(2).to_string())
    bad = t[t.status != "ok"].groupby("culture").size()
    if len(bad):
        print("   not scored:", bad.to_dict())


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
    pd.set_option("display.max_columns", 40)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ["spectral", "tool", "show"]:
        {"spectral": spectral, "tool": tool, "show": show}[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
