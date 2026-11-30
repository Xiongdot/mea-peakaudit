"""Waves inside network events, read on electrodes that did not define them (round 7).

The question of the round: once a network event has started, why does it sometimes produce another wave
of firing and sometimes stop? Everything here keeps two things apart.

  * WHO DEFINES AN EVENT AND WHO IS READ. The active electrodes are split into two halves by sorted label
    (alternating). Waves and outer events are cut on half A; all outputs are counted on half B. Then the
    halves are swapped. A detector that likes a certain shape has to be confirmed by electrodes it never saw.
  * WHAT IS KNOWN AT THE MOMENT OF A DECISION. The default detector is causal: a wave starts in the first
    10-ms bin in which at least `on_frac` of the A electrodes fired within the trailing 50 ms, and ends in
    the first bin in which at most `off_frac` of them did. Nothing after the bin is used. Every feature
    attached to a wave end (ordinal, age, cumulative output, current output, slow envelope, last interval,
    silence before the event) uses spikes up to that bin only.

Outer event = waves separated by less than `outer_gap_s` (1 s) from the end of one to the start of the next.
A wave is `terminal` if no further wave starts within that gap; the first and last outer event of a
recording are dropped, so every decision has its full window inside the recording.

A second, non-causal detector (`detect_peaks`: smoothed pooled rate, prominence) reproduces the one used in
the round-6 review and serves as a check that results do not hinge on the detector.

Two surrogates give the "one continuous event, chopped by fluctuations" explanation its chance:
  `surrogate_shift`     every electrode keeps its own spike train inside an outer event (its own sub-bursts,
                        refractoriness, spike count) and is shifted in time by its own random lag;
  `surrogate_resample`  every spike inside an outer event is moved to the time of a random spike of the
                        event plus Gaussian jitter: only the pooled envelope at that width and the counts
                        per electrode and event survive.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .data import Recording


@dataclass(frozen=True)
class WaveParams:
    bin_s: float = 0.010
    win_bins: int = 5            # trailing window: 50 ms
    on_frac: float = 0.5         # share of the A electrodes active in the window that starts a wave ...
    on_min: int = 3              # ... and never fewer than this
    off_frac: float = 0.2        # at or below this share the wave is over
    outer_gap_s: float = 1.0
    env_tau_s: float = 0.25      # time constant of the causal slow envelope
    min_rate_hz: float = 0.1     # electrodes below this rate are not used


def active(rec: Recording, electrodes: Sequence[str] | None = None, min_rate: float = 0.1) -> List[str]:
    keys = sorted(electrodes) if electrodes is not None else rec.electrodes
    return [e for e in keys if rec.trains.get(e, np.empty(0)).size / rec.duration >= min_rate]


def halves(electrodes: Sequence[str]) -> Tuple[List[str], List[str]]:
    e = sorted(electrodes)
    return e[0::2], e[1::2]


def binned(rec: Recording, electrodes: Sequence[str], bin_s: float) -> np.ndarray:
    n = int(np.floor(rec.duration / bin_s))
    out = np.zeros((len(electrodes), n), dtype=np.int32)
    for k, e in enumerate(electrodes):
        tr = rec.trains.get(e, np.empty(0))
        if tr.size:
            idx = np.floor((tr - rec.t0) / bin_s).astype(np.int64)
            idx = idx[(idx >= 0) & (idx < n)]
            out[k] = np.bincount(idx, minlength=n)
    return out


def detect_waves(counts_a: np.ndarray, p: WaveParams = WaveParams()) -> np.ndarray:
    """Causal waves on the detection half: array of (onset_bin, end_bin), end exclusive."""
    n_el, n = counts_a.shape
    if n_el < p.on_min or n <= p.win_bins:
        return np.empty((0, 2), dtype=np.int64)
    c = np.concatenate([np.zeros((n_el, 1), dtype=np.int64), np.cumsum(counts_a > 0, axis=1)], axis=1)
    lo = np.maximum(np.arange(n) + 1 - p.win_bins, 0)
    part = ((c[:, np.arange(n) + 1] - c[:, lo]) > 0).sum(0)          # electrodes active in the trailing window
    n_on = max(p.on_min, int(np.ceil(p.on_frac * n_el)))
    n_off = int(np.floor(p.off_frac * n_el))
    mark = np.where(part >= n_on, 1, np.where(part <= n_off, 0, -1))
    idx = np.where(mark >= 0, np.arange(n), -1)
    np.maximum.accumulate(idx, out=idx)
    state = np.where(idx >= 0, mark[np.maximum(idx, 0)], 0)
    d = np.diff(np.concatenate(([0], state, [0])))
    on, off = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return np.column_stack([on, off]).astype(np.int64)


def detect_peaks(counts_a: np.ndarray, height: float = 1.5, prominence: float = 1.0, distance_bins: int = 8, sigma_bins: float = 2.0) -> np.ndarray:
    """The detector of the round-6 review (not causal): peaks of the pooled A count smoothed with a Gaussian
    of 20 ms. Returned as (peak_bin - 2, peak_bin + 3), a window of five bins around each peak."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks
    s = gaussian_filter1d(counts_a.sum(0).astype(float), sigma_bins)
    pk = find_peaks(s, height=height, prominence=prominence, distance=distance_bins)[0]
    return np.column_stack([pk - 2, pk + 3]).astype(np.int64)


def detect_zigzag(counts_a: np.ndarray, height_per_el: float = 0.25, prom_per_el: float = 1.0 / 6.0, win_bins: int = 5) -> np.ndarray:
    """Causal counterpart of `detect_peaks`. The pooled A count is averaged over the trailing 50 ms; a peak is
    declared at the bin in which the trace has fallen by the prominence from its running maximum (which must
    reach the height), and the next peak can only be sought after the trace has risen by the prominence from
    its running minimum. Thresholds scale with the number of electrodes (6 electrodes: height 1.5, prominence
    1.0 spikes per bin, as in the review). Returned as (peak_bin - 2, confirmation_bin + 1): the decision time
    is the confirmation, a few bins after the peak, and nothing later is used."""
    n_el = counts_a.shape[0]
    x = counts_a.sum(0).astype(float)
    c = np.concatenate(([0.0], np.cumsum(x)))
    idx = np.arange(1, x.size + 1)
    s = ((c[idx] - c[np.maximum(idx - win_bins, 0)]) / win_bins).tolist()
    h, d = height_per_el * n_el, prom_per_el * n_el
    out, seeking, m, tm, lo = [], True, 0.0, 0, 0.0
    for t, v in enumerate(s):
        if seeking:
            if v > m:
                m, tm = v, t
            elif m >= h and m - v >= d:
                out.append((tm - 2, t + 1))
                seeking, lo = False, v
            elif v == 0.0:
                m, tm = 0.0, t
        else:
            if v < lo:
                lo = v
            elif v - lo >= d:
                seeking, m, tm = True, v, t
    return np.array(out, dtype=np.int64).reshape(-1, 2)


def build(rec: Recording, a: Sequence[str], b: Sequence[str], p: WaveParams = WaveParams(), detector: str = "causal"):
    """Wave table, outer-event table and the B trace of every outer event.

    waves:  one row per wave (decision at its end). events: one row per outer event. traces: {event id:
    B spike counts per bin from `pad` bins before the first onset to `pad` bins after the last end}.
    detector: "causal" (bouts between near-silences), "zigzag" (causal peaks), "peaks" (the review's, not causal)."""
    ca, cb = binned(rec, a, p.bin_s), binned(rec, b, p.bin_s)
    n = ca.shape[1]
    w = {"causal": lambda: detect_waves(ca, p), "peaks": lambda: detect_peaks(ca), "zigzag": lambda: detect_zigzag(ca, win_bins=p.win_bins)}[detector]()
    empty = (pd.DataFrame(), pd.DataFrame(), {})
    if len(w) < 3:
        return empty
    w = w[(w[:, 0] >= 0) & (w[:, 1] <= n)]
    gap = int(round(p.outer_gap_s / p.bin_s))
    pad = p.win_bins
    peaks = detector != "causal"
    pad_out = 0 if peaks else pad                                  # a peak window already holds the bins around the peak
    # causal bouts: silence from the end of one to the onset of the next of at least the gap; peaks: peak-to-peak distance above the gap
    new = np.concatenate(([True], (w[1:, 0] - w[:-1, 0]) > gap if peaks else (w[1:, 0] - w[:-1, 1]) >= gap))
    ev_id = np.cumsum(new) - 1
    n_ev = int(ev_id[-1]) + 1
    if n_ev < 3:
        return empty
    nb = max(len(b), 1)
    pooled_b = cb.sum(0).astype(float)
    cum_b = np.concatenate(([0.0], np.cumsum(pooled_b)))
    # causal slow envelope of the B rate (spikes per electrode per second), exponential memory
    alpha = np.exp(-p.bin_s / p.env_tau_s)
    from scipy.signal import lfilter
    env = lfilter([1 - alpha], [1, -alpha], pooled_b / nb / p.bin_s)
    rows, erows, traces = [], [], {}
    first_on = np.array([w[ev_id == k, 0][0] for k in range(n_ev)])
    last_off = np.array([w[ev_id == k, 1][-1] for k in range(n_ev)])
    for k in range(1, n_ev - 1):                                   # first and last outer event dropped
        ww = w[ev_id == k]
        s0 = max(ww[0, 0] - pad, 0)
        if ww[-1, 1] + gap > n:
            continue
        total = (cum_b[min(ww[-1, 1], n)] - cum_b[s0]) / nb
        prior = (ww[0, 0] - last_off[k - 1]) * p.bin_s
        nxt = (first_on[k + 1] - ww[-1, 1]) * p.bin_s
        prev_total = (cum_b[min(last_off[k - 1], n)] - cum_b[max(first_on[k - 1] - pad, 0)]) / nb
        first_out = (cum_b[ww[0, 1]] - cum_b[s0]) / nb
        erows.append({"event": k, "start_s": ww[0, 0] * p.bin_s, "end_s": ww[-1, 1] * p.bin_s, "K": len(ww), "S": total, "T": (ww[-1, 1] - ww[0, 0]) * p.bin_s,
                      "prior_silence": prior, "next_silence": nxt, "prev_S": prev_total, "first_out": first_out, "t_frac": ww[0, 0] / n})
        traces[k] = pooled_b[s0:min(ww[-1, 1] + pad, n)] / nb
        for j, (on, off) in enumerate(ww, start=1):
            rows.append({"event": k, "j": j, "K": len(ww), "onset_s": on * p.bin_s, "end_s": off * p.bin_s, "age": (off - ww[0, 0]) * p.bin_s,
                         "out": (cum_b[off] - cum_b[max(on - pad_out, 0)]) / nb, "cum": (cum_b[off] - cum_b[s0]) / nb, "env": float(env[off - 1]),
                         "ipi": (on - ww[j - 2, 0]) * p.bin_s if j > 1 else np.nan, "gap_before": (on - ww[j - 2, 1]) * p.bin_s if j > 1 else np.nan,
                         "first_out": first_out, "prior_silence": prior, "prev_S": prev_total, "terminal": j == len(ww), "t_frac": ww[0, 0] / n})
    return pd.DataFrame(rows), pd.DataFrame(erows), traces


def both_swaps(rec: Recording, electrodes: Sequence[str] | None = None, p: WaveParams = WaveParams(), detector: str = "causal", fixed: bool = False):
    """`build` with the two halves in both roles; rows carry `swap` (0, 1). Electrodes below the minimum rate
    are left out unless `fixed` (then the given set is used as it is, e.g. the electrodes active at baseline)."""
    el = sorted(electrodes) if fixed else active(rec, electrodes, p.min_rate_hz)
    h0, h1 = halves(el)
    out_w, out_e, out_t = [], [], {}
    for swap, (a, b) in enumerate(((h0, h1), (h1, h0))):
        if len(a) < p.on_min or len(b) < 2:
            continue
        w, e, t = build(rec, a, b, p, detector)
        if len(w):
            out_w.append(w.assign(swap=swap, n_a=len(a), n_b=len(b)))
            out_e.append(e.assign(swap=swap, n_a=len(a), n_b=len(b)))
            out_t.update({(swap, k): v for k, v in t.items()})
    if not out_w:
        return pd.DataFrame(), pd.DataFrame(), {}
    return pd.concat(out_w, ignore_index=True), pd.concat(out_e, ignore_index=True), out_t


# ----------------------------------------------------------------------------------------------- surrogates
def _event_windows(events: pd.DataFrame, pad_s: float) -> np.ndarray:
    if events.empty:
        return np.empty((0, 2))
    return np.column_stack([events["start_s"].to_numpy() - pad_s, events["end_s"].to_numpy() + pad_s])


def outer_windows(rec: Recording, electrodes: Sequence[str], p: WaveParams = WaveParams()) -> np.ndarray:
    """Outer events cut on ALL the given electrodes together (used only to place the surrogates): (start, end) in s."""
    ca = binned(rec, electrodes, p.bin_s)
    w = detect_waves(ca, p)
    if len(w) == 0:
        return np.empty((0, 2))
    gap = int(round(p.outer_gap_s / p.bin_s))
    new = np.concatenate(([True], (w[1:, 0] - w[:-1, 1]) >= gap))
    ev_id = np.cumsum(new) - 1
    st = np.array([w[ev_id == k, 0][0] for k in range(ev_id[-1] + 1)]) * p.bin_s + rec.t0 - p.win_bins * p.bin_s
    en = np.array([w[ev_id == k, 1][-1] for k in range(ev_id[-1] + 1)]) * p.bin_s + rec.t0
    return np.column_stack([st, en])


def surrogate_shift(rec: Recording, electrodes: Sequence[str], windows: np.ndarray, sigma_s: float, rng) -> Recording:
    """Inside each window every electrode's spikes are shifted together by one lag ~ N(0, sigma), wrapped
    around the window. Spike counts per electrode and window, and each electrode's own intervals, are kept."""
    trains = {e: v.copy() for e, v in rec.trains.items()}
    for e in electrodes:
        tr = trains.get(e)
        if tr is None or tr.size == 0:
            continue
        lo, hi = np.searchsorted(tr, windows[:, 0]), np.searchsorted(tr, windows[:, 1])
        for (a, b), i, j in zip(windows, lo, hi):
            if j > i and b > a:
                x = tr[i:j] + rng.normal(0.0, sigma_s)
                tr[i:j] = np.sort(a + np.mod(x - a, b - a))
        trains[e] = np.sort(tr)
    return Recording(rec.dataset, rec.unit, rec.stage, rec.condition, trains, rec.t0, rec.t1, dict(rec.meta))


def surrogate_resample(rec: Recording, electrodes: Sequence[str], windows: np.ndarray, sigma_s: float, rng, refractory_s: float = 0.002) -> Recording:
    """Inside each window every spike is moved to the time of a random spike of the window (any electrode)
    plus N(0, sigma) jitter, reflected at the window edges; intervals shorter than the refractory time are
    stretched to it. Counts per electrode and window and the pooled envelope at width sigma are kept."""
    trains = {e: v.copy() for e, v in rec.trains.items()}
    el = [e for e in electrodes if trains.get(e, np.empty(0)).size]
    lo = {e: np.searchsorted(trains[e], windows[:, 0]) for e in el}
    hi = {e: np.searchsorted(trains[e], windows[:, 1]) for e in el}
    for k, (a, b) in enumerate(windows):
        pool = np.concatenate([rec.trains[e][lo[e][k]:hi[e][k]] for e in el]) if el else np.empty(0)
        if pool.size < 2 or b <= a:
            continue
        for e in el:
            i, j = lo[e][k], hi[e][k]
            if j <= i:
                continue
            x = rng.choice(pool, j - i) + rng.normal(0.0, sigma_s, j - i)
            x = np.abs(x - a) + a                                   # reflect at the start
            x = b - np.abs(b - x)                                   # and at the end
            x = np.sort(np.clip(x, a, b))
            for m in range(1, x.size):
                if x[m] - x[m - 1] < refractory_s:
                    x[m] = x[m - 1] + refractory_s
            trains[e][i:j] = x
    trains = {e: np.sort(v) for e, v in trains.items()}
    return Recording(rec.dataset, rec.unit, rec.stage, rec.condition, trains, rec.t0, rec.t1, dict(rec.meta))


# ----------------------------------------------------------------------------------------------- read-outs
def wave_contrast(rec: Recording, a: Sequence[str], b: Sequence[str], p: WaveParams = WaveParams(), detector: str = "causal") -> Dict[str, float]:
    """Do the electrodes that did not define the waves see them? B spikes in the 50 ms before each wave onset
    of half A (the bins that made it start), relative to the mean B count per 50 ms in the surrounding
    250 ms, for first waves and for later waves of an outer event. 1 = no fine structure shared with B."""
    ca, cb = binned(rec, a, p.bin_s), binned(rec, b, p.bin_s)
    w = detect_waves(ca, p) if detector == "causal" else detect_peaks(ca)
    n = ca.shape[1]
    if len(w) < 5:
        return {}
    gap = int(round(p.outer_gap_s / p.bin_s))
    new = np.concatenate(([True], (w[1:, 0] - w[:-1, 1]) >= gap))
    pooled = cb.sum(0).astype(float)
    cum = np.concatenate(([0.0], np.cumsum(pooled)))
    ref = w[:, 0] + 1 if detector == "causal" else w[:, 0] + 5      # end (exclusive) of the five bins: the trailing window that started the wave, or the window around the peak
    ok = (ref - 15 >= 0) & (ref + 10 <= n)
    near = cum[np.clip(ref, 0, n)] - cum[np.clip(ref - 5, 0, n)]
    wide = (cum[np.clip(ref + 10, 0, n)] - cum[np.clip(ref - 15, 0, n)]) / 5.0
    out = {}
    for name, sel in (("first", new & ok), ("later", (~new) & ok)):
        out[f"contrast_{name}"] = float(near[sel].sum() / wide[sel].sum()) if wide[sel].sum() > 0 else np.nan
        out[f"n_{name}"] = int(sel.sum())
    return out
