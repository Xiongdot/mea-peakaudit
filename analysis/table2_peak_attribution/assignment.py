"""Descriptive per-window attribution for the first 900 seconds of the DIV18 plate."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import find_peaks

from event_windows import events

repo = Path(__file__).resolve().parents[2]
derived = repo / "data" / "derived"
out = repo / "results" / "work" / "paper"
out.mkdir(parents=True, exist_ok=True)
pooled = np.load(derived / "div18_pooled_1ms.npz")
channels = np.load(derived / "div18_channels_10ms.npz")
rows = []
for well in sorted(pooled.files):
    spikes = pooled[well]
    counts = channels[well]
    assert spikes.size == 900_000 and counts.shape == (12, 90_000)
    assert np.array_equal(spikes.reshape(-1,10).sum(axis=1),counts.sum(axis=0))
    condition = "BIC" if well[0] in "AB" and int(well[1:]) >= 2 else "control"
    mean_signal = uniform_filter1d(spikes.astype(float), 20)
    for sigma in (20, 100):
        signal = gaussian_filter1d(mean_signal, sigma)
        peaks = find_peaks(signal, height=2*np.sqrt(np.mean(signal**2)), distance=1000)[0]
        for role in (0,1):
            windows_ms = 10 * np.asarray(events(counts[role::2], 100, 3))
            starts, ends = windows_ms.T
            durations = ends - starts
            for pad in (0,50):
                found = np.searchsorted(peaks, ends+pad) - np.searchsorted(peaks, starts-pad)
                outside = len(peaks) - found.sum()
                assert len(peaks) == len(found) - (found == 0).sum() + np.maximum(0, found-1).sum() + outside
                groups = {"all": np.ones(found.size, dtype=bool), "lt1":durations<1000,
                          "1to2": (durations>=1000)&(durations<2000), "ge2":durations>=2000}
                for band, select in groups.items():
                    k = found[select]
                    rows.append((well, condition, sigma, role, pad, band, len(k), (k==0).sum(), (k==1).sum(),
                                 (k>=2).sum(), np.maximum(0,k-1).sum(), outside, len(peaks)))
table = pd.DataFrame(rows, columns="well condition sd_ms role pad_ms band windows zero one multi extra outside_total peaks_total".split())
table.to_csv(out / "window_counts.csv", index=False)
nominal = table.query("pad_ms == 0 and band == 'all'")
within = nominal.groupby(["condition","sd_ms","well"])[["windows","peaks_total","extra"]].mean()
print("Per well, average the two role assignments; report group medians")
print(within.groupby(["condition","sd_ms"]).median().to_string())
print("Window counts across both role assignments (may include the same biological event twice)")
print(table.query("pad_ms == 0").groupby(["condition","sd_ms","band"])[["windows","multi","extra"]].sum().to_string())
