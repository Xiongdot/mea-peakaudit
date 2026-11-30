"""Network-event detection.

Two detectors that rest on different principles, so that a result can be checked against the way
events are cut:

  detect_participation  — an event is a stretch of time in which many electrodes fire *more than
                          their own usual rate would produce by chance*, together. Each electrode
                          gets a count threshold from a Poisson model of its reference rate, so a
                          tonically active electrode does not count as participating all the time.
                          The event criteria are fractions of the electrode set.
  detect_rate           — an event is a stretch in which the pooled firing rate exceeds an absolute
                          threshold, set robustly (median + k·MAD) from a reference recording so
                          that the bursts themselves do not inflate the threshold.

Reference rates / thresholds can come from the recording itself (each recording judged against its
own background) or from another recording of the same unit (one ruler for before and after).
Both detectors return one row per event with the same columns. Nothing here looks at treatment labels.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from math import ceil
from typing import Dict, Iterable, List, Mapping, Tuple

import numpy as np
import pandas as pd
from scipy.stats import poisson

from .data import Recording, binned_counts

EVENT_COLUMNS = ["start", "end", "duration", "n_spikes", "n_electrodes", "peak", "truncated"]


@dataclass(frozen=True)
class ParticipationParams:
    bin_s: float = 0.010          # time step
    win_s: float = 0.100          # window in which an electrode's spike count is judged
    p_chance: float = 0.05        # an electrode participates if its count in the window would occur
                                  # with probability < p_chance under a Poisson process at its reference rate
    hi_frac: float = 0.50         # an event must reach this fraction of electrodes participating
    lo_frac: float = 0.25         # ... and extends while at least this fraction participates
    min_electrodes: int = 3       # absolute floor for the `hi` criterion
    edge_win_s: float = 0.050     # shorter window used only to place the event's onset and offset
    merge_gap_s: float = 0.100    # silences shorter than this do not separate events

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class RateParams:
    bin_s: float = 0.010
    smooth_s: float = 0.025       # Gaussian sigma of the pooled-rate smoother
    k_mad: float = 6.0            # threshold = median + k_mad * robust SD of the smoothed pooled rate
    min_rate_per_electrode_hz: float = 5.0   # floor: threshold >= this * number of electrodes
    merge_gap_s: float = 0.100
    min_dur_s: float = 0.030

    def as_dict(self) -> dict:
        return asdict(self)


def _empty() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="float64") for c in EVENT_COLUMNS}).astype(
        {"n_spikes": "int64", "n_electrodes": "int64", "truncated": "bool"})


def _runs(mask: np.ndarray) -> np.ndarray:
    """Start/stop indices [start, stop) of True runs in a 1-D boolean array, shape (n_runs, 2)."""
    if mask.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    d = np.diff(np.concatenate(([0], mask.view(np.int8), [0])))
    return np.column_stack((np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def count_thresholds(rates_hz: Iterable[float], win_s: float, p_chance: float) -> np.ndarray:
    """Smallest count c with P(Poisson(rate * win) >= c) < p_chance, per electrode (at least 1)."""
    out = []
    for r in rates_hz:
        lam = max(float(r), 0.0) * win_s
        c = 1
        while poisson.sf(c - 1, lam) >= p_chance and c < 10_000:
            c += 1
        out.append(c)
    return np.asarray(out, dtype=np.int64)


def reference_rates(rec: Recording, electrodes: Iterable[str]) -> Dict[str, float]:
    """Mean rate of each electrode over a recording — the reference for count thresholds."""
    d = rec.duration
    return {e: (rec.trains[e].size / d if (e in rec.trains and d > 0) else 0.0) for e in electrodes}


def _windowed_participation(counts: np.ndarray, rates: np.ndarray, bin_s: float, win_s: float,
                            p_chance: float) -> np.ndarray:
    """participates[e, b]: electrode e's spike count in the window of length `win_s` centred on bin b
    reaches the count threshold for its reference rate."""
    n, n_bins = counts.shape
    wb = max(1, int(round(win_s / bin_s)))
    thr = count_thresholds(rates, wb * bin_s, p_chance)
    cs = np.concatenate((np.zeros((n, 1), dtype=np.int64), np.cumsum(counts, axis=1, dtype=np.int64)), axis=1)
    left = np.clip(np.arange(n_bins) - wb // 2, 0, n_bins)
    right = np.clip(np.arange(n_bins) - wb // 2 + wb, 0, n_bins)
    return (cs[:, right] - cs[:, left]) >= thr[:, None]


def participation_trace(rec: Recording, electrodes: Iterable[str], params: ParticipationParams,
                        ref_rates: Mapping[str, float] | None = None, win_s: float | None = None
                        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """(part[n_bins], participates[n_elec, n_bins], bin edges, electrode order) for a centred window
    of length `win_s` (default params.win_s)."""
    keys = sorted(electrodes)
    counts, edges, keys = binned_counts(rec, params.bin_s, keys)
    rates = ref_rates if ref_rates is not None else reference_rates(rec, keys)
    r = np.array([rates.get(k, 0.0) for k in keys])
    participates = _windowed_participation(counts, r, params.bin_s, win_s or params.win_s, params.p_chance)
    return participates.sum(axis=0), participates, edges, keys


def detect_participation(rec: Recording, electrodes: Iterable[str],
                         params: ParticipationParams = ParticipationParams(),
                         ref_rates: Mapping[str, float] | None = None) -> pd.DataFrame:
    """Events defined by many electrodes firing above their own chance level together.

    Step 1 (which stretches are events): runs in which at least `lo` electrodes participate, judged
    in a window of `win_s`, and which reach `hi` electrodes at some point.
    Step 2 (where exactly they start and stop): within each run, the first and last moment at which
    `lo` electrodes participate when judged in the shorter window `edge_win_s`. This places onsets
    to within about half of `edge_win_s`, instead of half of `win_s`.
    Step 3: events separated by a silence shorter than `merge_gap_s` are merged.
    """
    keys = sorted(electrodes)
    n = len(keys)
    if n < 2:
        return _empty()
    counts, edges, keys = binned_counts(rec, params.bin_s, keys)
    n_bins = counts.shape[1]
    if n_bins == 0:
        return _empty()
    rates = ref_rates if ref_rates is not None else reference_rates(rec, keys)
    r = np.array([rates.get(k, 0.0) for k in keys])
    wide = _windowed_participation(counts, r, params.bin_s, params.win_s, params.p_chance)
    part = wide.sum(axis=0)
    edge_part = _windowed_participation(counts, r, params.bin_s, params.edge_win_s, params.p_chance).sum(axis=0)
    hi = max(params.min_electrodes, ceil(params.hi_frac * n))
    lo = min(hi, max(2, ceil(params.lo_frac * n)))
    gap_bins = params.merge_gap_s / params.bin_s
    spans: List[List[int]] = []                     # refined [b0, b1) in bins
    cores: List[List[int]] = []                     # the coarse runs they came from (merged alongside)
    for c0, c1 in _runs(part >= lo):
        if part[c0:c1].max() < hi:
            continue
        inside = np.flatnonzero(edge_part[c0:c1] >= lo)
        b0, b1 = (c0 + inside[0], c0 + inside[-1] + 1) if inside.size else (c0, c1)
        if spans and (b0 - spans[-1][1]) < gap_bins:
            spans[-1][1] = max(spans[-1][1], int(b1))
            cores[-1][1] = int(c1)
        else:
            spans.append([int(b0), int(b1)])
            cores.append([int(c0), int(c1)])
    if not spans:
        return _empty()
    pooled_cs = np.concatenate(([0], np.cumsum(counts.sum(axis=0))))
    rows = []
    for (b0, b1), (c0, c1) in zip(spans, cores):
        rows.append((float(edges[b0]), float(edges[b1]), float(edges[b1] - edges[b0]),
                     int(pooled_cs[b1] - pooled_cs[b0]),
                     int(wide[:, c0:c1].any(axis=1).sum()),
                     float(part[c0:c1].max() / n),
                     bool(b0 == 0 or b1 >= n_bins)))
    return pd.DataFrame(rows, columns=EVENT_COLUMNS)


def _smooth(x: np.ndarray, sigma_bins: float) -> np.ndarray:
    if x.size == 0 or sigma_bins <= 0:
        return x
    radius = max(1, int(round(3 * sigma_bins)))
    k = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (k / sigma_bins) ** 2)
    kernel /= kernel.sum()
    return np.convolve(np.pad(x, radius, mode="reflect"), kernel, mode="valid")


def pooled_rate(rec: Recording, electrodes: Iterable[str], params: RateParams = RateParams()):
    """(smoothed pooled rate in spikes/s, bin edges)."""
    counts, edges, _ = binned_counts(rec, params.bin_s, electrodes)
    rate = counts.sum(axis=0).astype(np.float64) / params.bin_s
    return _smooth(rate, params.smooth_s / params.bin_s), edges


def rate_threshold(reference: Recording, electrodes: Iterable[str],
                   params: RateParams = RateParams()) -> float:
    """Absolute pooled-rate threshold (spikes/s) from a reference recording:
    median + k_mad * 1.4826 * MAD of the smoothed pooled rate, not below a per-electrode floor.
    Median and MAD describe the background between events, so strong or frequent bursts in the
    reference do not raise the threshold the way a mean + SD rule does."""
    keys = sorted(electrodes)
    sm, _ = pooled_rate(reference, keys, params)
    if sm.size == 0:
        return float("inf")
    med = float(np.median(sm))
    mad = float(np.median(np.abs(sm - med))) * 1.4826
    return max(med + params.k_mad * mad, params.min_rate_per_electrode_hz * len(keys))


def detect_rate(rec: Recording, electrodes: Iterable[str], threshold_hz: float,
                params: RateParams = RateParams()) -> pd.DataFrame:
    """Events defined by the smoothed pooled rate exceeding a fixed absolute threshold."""
    keys = sorted(electrodes)
    if not keys or not np.isfinite(threshold_hz):
        return _empty()
    counts, edges, keys = binned_counts(rec, params.bin_s, keys)
    n_bins = counts.shape[1]
    if n_bins == 0:
        return _empty()
    pooled = counts.sum(axis=0)
    sm = _smooth(pooled.astype(np.float64) / params.bin_s, params.smooth_s / params.bin_s)
    gap_bins = params.merge_gap_s / params.bin_s
    spans: List[List[int]] = []
    for b0, b1 in _runs(sm >= threshold_hz):
        if spans and (b0 - spans[-1][1]) < gap_bins:
            spans[-1][1] = int(b1)
        else:
            spans.append([int(b0), int(b1)])
    pooled_cs = np.concatenate(([0], np.cumsum(pooled)))
    active = counts > 0
    rows = []
    for b0, b1 in spans:
        dur = float(edges[b1] - edges[b0])
        if dur < params.min_dur_s:
            continue
        rows.append((float(edges[b0]), float(edges[b1]), dur, int(pooled_cs[b1] - pooled_cs[b0]),
                     int(active[:, b0:b1].any(axis=1).sum()), float(sm[b0:b1].max()),
                     bool(b0 == 0 or b1 >= n_bins)))
    if not rows:
        return _empty()
    return pd.DataFrame(rows, columns=EVENT_COLUMNS)


@dataclass(frozen=True)
class IsiParams:
    """Network bursts as the plate reader's software cuts them (inter-spike-interval rule on the pooled
    spike train of a well). Values of the EPA screen (Kosnik et al. 2020, Methods)."""
    max_isi_s: float = 0.100      # a pooled inter-spike interval longer than this ends the burst
    min_spikes: int = 10          # fewest spikes in a burst
    min_frac: float = 0.25        # fewest electrodes taking part, as a fraction of the electrode set

    def as_dict(self) -> dict:
        return asdict(self)


def detect_isi(rec: Recording, electrodes: Iterable[str], params: IsiParams = IsiParams()) -> pd.DataFrame:
    """Events = maximal runs of pooled spikes whose successive intervals are all <= max_isi_s, with at
    least `min_spikes` spikes on at least `min_frac` of the electrodes. `peak` is the share of electrodes
    taking part. An emulation of the vendor rule from its published description, not the vendor's code."""
    keys = sorted(electrodes)
    t, e = rec.pooled_with_ids(keys)
    if t.size < params.min_spikes:
        return _empty()
    cut = np.flatnonzero(np.diff(t) > params.max_isi_s) + 1
    starts = np.concatenate(([0], cut))
    stops = np.concatenate((cut, [t.size]))
    need = max(1, ceil(params.min_frac * len(keys)))
    rows = []
    for a, b in zip(starts, stops):
        if b - a < params.min_spikes:
            continue
        n_el = np.unique(e[a:b]).size
        if n_el < need:
            continue
        rows.append((float(t[a]), float(t[b - 1]), float(t[b - 1] - t[a]), int(b - a), int(n_el), float(n_el / len(keys)),
                     bool(t[a] - rec.t0 < params.max_isi_s or rec.t1 - t[b - 1] < params.max_isi_s)))
    if not rows:
        return _empty()
    return pd.DataFrame(rows, columns=EVENT_COLUMNS)


def agreement(a: pd.DataFrame, b: pd.DataFrame, t0: float, t1: float, tol_s: float = 0.25) -> dict:
    """How similarly two detectors cut the same recording.

    matched_a / matched_b : share of events in one list whose onset lies within `tol_s` of an onset
                            in the other list (event-level agreement, insensitive to event length)
    dice                  : overlap of in-event time
    count_ratio           : len(a) / len(b)
    """
    sa, sb = a["start"].to_numpy(), b["start"].to_numpy()

    def matched(x, y):
        if x.size == 0:
            return float("nan")
        if y.size == 0:
            return 0.0
        j = np.searchsorted(y, x)
        left = np.abs(x - y[np.clip(j - 1, 0, y.size - 1)])
        right = np.abs(x - y[np.clip(j, 0, y.size - 1)])
        return float((np.minimum(left, right) <= tol_s).mean())

    step = 0.010
    n = int(np.floor((t1 - t0) / step))
    ma, mb = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    for df, m in ((a, ma), (b, mb)):
        for s, e in zip(df["start"].to_numpy(), df["end"].to_numpy()):
            m[max(0, int((s - t0) / step)):min(n, int(np.ceil((e - t0) / step)))] = True
    inter, denom = float((ma & mb).sum()), float(ma.sum() + mb.sum())
    return {"matched_a": matched(sa, sb), "matched_b": matched(sb, sa),
            "dice": (2 * inter / denom) if denom > 0 else float("nan"),
            "n_a": int(len(a)), "n_b": int(len(b)),
            "count_ratio": (len(a) / len(b)) if len(b) else float("nan")}
