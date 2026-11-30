"""A bench for the direction of a drug effect on "burst frequency" (round 7, engineering line).

Synthetic wells in which three things are set independently and are therefore known:
  the number of OUTER events (starts after a long silence),
  the number of INNER waves that each outer event contains (true re-activations shared by all electrodes),
  a smooth PLATEAU of firing after the first peak (more spikes, no further shared wave).
Several ways of counting bursts are then run on a "control" and a "drug" set of wells and their verdict on
the direction of the change is compared with each of the three truths.

Detectors (all on spike times only):
  network_maxinterval   pooled inter-spike interval <= 100 ms, >= 10 spikes, >= 25 % of electrodes (plate-reader rule)
  electrode_maxinterval mean over electrodes of the single-electrode bursts (<= 100 ms, >= 5 spikes)
  network_logisi        the pooled train cut at the valley of its log-ISI histogram (after Pasquale et al. 2010, simplified)
  network_isin          N = 10 consecutive pooled spikes within a threshold taken from the valley of the
                        log histogram of that span (after Bakkum et al. 2013, simplified)
  rate_peaks            peaks of the smoothed pooled rate with a fixed prominence (as in the round-6 review)
  outer_events          this project's outer events: causal bouts merged across silences shorter than 1 s
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from . import eventmatrix as em, events as ev, waves as wv
from .data import Recording


# ----------------------------------------------------------------------------------------------- synthetic wells
def synth_well(rng, minutes: float = 10.0, n_el: int = 12, outer_per_min: float = 6.0, inner: int = 0, inner_gap_s: float = 0.2, plateau_s: float = 0.0,
               first_spikes: float = 120.0, inner_spikes: float = 60.0, plateau_rate: float = 300.0, background_hz: float = 0.2, share_cv: float = 0.6) -> Tuple[Recording, Dict[str, float]]:
    """One synthetic well and its truth. An outer event = a first peak (Gaussian, SD 15 ms, with an
    exponential tail of 60 ms holding a quarter of its spikes), then `inner` further waves of the same shape
    every `inner_gap_s` (+-20 %), and, if `plateau_s` > 0, Poisson firing at `plateau_rate` (spikes per
    second, all electrodes) for that long with no shared wave in it. Outer events come at irregular
    intervals (gamma, shape 3) never shorter than 2.5 s plus the event length. Every spike falls on an
    electrode with a fixed share."""
    T = 60.0 * minutes
    s2 = np.log(1 + share_cv ** 2)
    w = rng.lognormal(0, np.sqrt(s2), n_el)
    w /= w.sum()
    times, t, n_outer, n_inner = [], 5.0, 0, 0
    length = 0.1 + inner * inner_gap_s + plateau_s
    mean_gap = max(60.0 / outer_per_min - length, 2.6)
    while True:
        t += max(rng.gamma(3.0, mean_gap / 3.0), 2.5)
        if t + length + 3.0 > T:
            break

        def wave(t0, n):
            k = rng.poisson(n)
            body = rng.normal(t0, 0.015, int(round(0.75 * k)))
            tail = t0 + rng.exponential(0.06, k - body.size)
            return np.concatenate([body, tail])
        times.append(wave(t, first_spikes))
        n_outer += 1
        tk = t
        for _ in range(inner):
            tk += inner_gap_s * rng.uniform(0.8, 1.2)
            times.append(wave(tk, inner_spikes))
            n_inner += 1
        if plateau_s > 0:
            times.append(t + 0.05 + rng.uniform(0, plateau_s, rng.poisson(plateau_rate * plateau_s)))
        t += length
    times.append(rng.uniform(0, T, rng.poisson(background_hz * n_el * T)))
    x = np.sort(np.concatenate(times))
    x = x[(x >= 0) & (x < T)]
    lab = rng.choice(n_el, x.size, p=w)
    trains = {f"e{k:02d}": x[lab == k] for k in range(n_el)}
    truth = {"outer_per_min": n_outer / minutes, "inner_per_min": n_inner / minutes, "spikes_per_min": x.size / minutes}
    return Recording("synthetic", "w", "single", "synthetic", trains, 0.0, T, {}), truth


# ----------------------------------------------------------------------------------------------- detectors
def _valley(x_log: np.ndarray, short_below: float = -1.0) -> float | None:
    """Threshold (log10 seconds) at the valley between the short-interval mode and the next mode of a
    histogram of log intervals; None if there is no clear valley (void parameter 0.7, Pasquale et al. 2010)."""
    if x_log.size < 50:
        return None
    from scipy.ndimage import gaussian_filter1d
    edges = np.arange(-4.0, 2.01, 0.1)
    h = gaussian_filter1d(np.histogram(x_log, edges)[0].astype(float), 1.0)
    c = 0.5 * (edges[1:] + edges[:-1])
    pk = [i for i in range(1, len(h) - 1) if h[i] > h[i - 1] and h[i] >= h[i + 1] and h[i] > 0.01 * h.max()]
    short = [i for i in pk if c[i] < short_below]
    if not short:
        return None
    i0 = max(short, key=lambda i: h[i])
    for i1 in [i for i in pk if i > i0]:
        j = i0 + int(np.argmin(h[i0:i1 + 1]))
        if 1 - h[j] / np.sqrt(h[i0] * h[i1]) > 0.7:
            return float(c[j])
    return None


def _runs(t: np.ndarray, lab: np.ndarray, thr: float, min_spikes: int, min_el: int) -> int:
    if t.size < min_spikes:
        return 0
    cut = np.flatnonzero(np.diff(t) > thr) + 1
    b = np.concatenate(([0], cut, [t.size]))
    n = 0
    for a, e in zip(b[:-1], b[1:]):
        if e - a >= min_spikes and np.unique(lab[a:e]).size >= min_el:
            n += 1
    return n


def count_all(rec: Recording, electrodes: List[str] | None = None) -> Dict[str, float]:
    """Events per minute by every detector, plus this project's layered read-out."""
    el = sorted(electrodes) if electrodes is not None else wv.active(rec)
    minutes = rec.duration / 60.0
    out: Dict[str, float] = {}
    if len(el) < 4:
        return out
    t, lab = rec.pooled_with_ids(el)
    lab = np.asarray(lab)
    min_el = int(np.ceil(0.25 * len(el)))
    e = ev.detect_isi(rec, el)
    out["network_maxinterval"] = float((~e["truncated"]).sum()) / minutes if len(e) else 0.0
    out["electrode_maxinterval"] = float(np.mean([em.local_burst_sizes(rec.trains.get(k, np.empty(0)), 0.1, 5).size for k in el])) / minutes
    isi = np.diff(t)
    v = _valley(np.log10(isi[isi > 0])) if isi.size else None
    thr = min(10 ** v, 1.0) if v is not None else 0.1
    out["network_logisi"] = _runs(t, lab, thr, 10, min_el) / minutes
    out["logisi_threshold_ms"] = 1000 * thr
    n_w = 10
    if t.size > 2 * n_w:
        span = t[n_w - 1:] - t[:-(n_w - 1)]
        v = _valley(np.log10(span[span > 0]), short_below=-0.5)
        thr_n = min(10 ** v, 2.0) if v is not None else 0.1
        inb = np.zeros(t.size, bool)
        for i in np.flatnonzero(span <= thr_n):
            inb[i:i + n_w] = True
        d = np.diff(np.concatenate(([0], inb.astype(int), [0])))
        on, off = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        out["network_isin"] = sum(1 for a, b in zip(on, off) if np.unique(lab[a:b]).size >= min_el) / minutes
    else:
        out["network_isin"] = 0.0
    ca = wv.binned(rec, el, 0.010)
    scale = len(el) / 6.0                                           # the review's thresholds were set for six electrodes
    pk = wv.detect_peaks(ca, height=1.5 * scale, prominence=1.0 * scale)
    out["rate_peaks"] = len(pk) / minutes
    # layered read-out: outer events on all electrodes, bouts inside them, and what electrodes that did not cut the bouts see
    bouts = wv.detect_waves(ca)
    if len(bouts):
        new = np.concatenate(([True], (bouts[1:, 0] - bouts[:-1, 1]) >= 100))
        out["outer_events"] = float(new.sum()) / minutes
        out["bouts_per_outer_event"] = len(bouts) / float(new.sum())
    else:
        out["outer_events"], out["bouts_per_outer_event"] = 0.0, np.nan
    out["spikes"] = t.size / minutes
    h0, h1 = wv.halves(el)
    cs = [wv.wave_contrast(rec, a, b, detector="peaks") for a, b in ((h0, h1), (h1, h0)) if len(a) >= 3 and len(b) >= 2]
    vals = [c["contrast_later"] for c in cs if c and np.isfinite(c.get("contrast_later", np.nan)) and c.get("n_later", 0) >= 20]
    out["later_peaks_on_unseen_electrodes"] = float(np.mean(vals)) if vals else np.nan
    return out


def verdict(drug: np.ndarray, control: np.ndarray, band: float = 1.25, alpha: float = 0.05) -> Tuple[str, float]:
    """'up', 'down' or 'no call' from two sets of wells: the ratio of medians must leave the band and a
    rank-sum test must reject equality."""
    from scipy.stats import mannwhitneyu
    a, b = np.asarray(drug, float), np.asarray(control, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size < 3 or b.size < 3 or np.median(b) <= 0:
        return "no call", np.nan
    r = float(np.median(a) / np.median(b))
    if np.ptp(np.concatenate([a, b])) == 0:
        return "no call", r
    p = mannwhitneyu(a, b, alternative="two-sided").pvalue
    if p < alpha and r > band:
        return "up", r
    if p < alpha and r < 1 / band:
        return "down", r
    return "no call", r
