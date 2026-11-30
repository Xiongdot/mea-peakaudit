"""The second wave inside a network event: which electrodes, in what order, at what time - and what the trough
between two waves is. (Round 9, extensions 2 and 3; after the alternative hypotheses of the round-8 review.)

`second_wave`   For every event its main peak (highest point of the smoothed pooled count), the valley 140-280 ms and
                the late peak 300-500 ms after it. Events "with a late rise" are those in which the pooled count
                rises from the valley to the late peak by at least 10 % of the main peak.
                  order          per electrode, the mean time of its spikes within +-60 ms of a peak, relative to
                                 the peak. The order of the electrodes is learnt on every second event and compared
                                 with the order in the other events (rank correlation over electrodes), for the main
                                 peak, for the late peak, and from main (learnt) to late (tested). Reference: the
                                 electrode labels of the test half permuted.
                  pattern        the share of each electrode in the spikes within +-50 ms of a peak. Cosine between
                                 the late pattern of an event and the main pattern of the same event, of another
                                 (matched) event, and between late patterns of different events.
                  timing         the first peak the detector reports 150 ms or more after the main peak (no window):
                                 its latency L, against the length D of the event - a fixed latency (clock) or a
                                 latency that scales with the event (phase)?
`trough_silence` Troughs between consecutive late peaks are chosen on one half of the electrodes; on the other half:
                the share of electrodes without a spike within +-20 ms, for the same event, for another event, and
                what the number of spikes found there would give if they fell on the electrodes independently with
                their usual shares - is the trough a common silence or only a lower rate?
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr

from . import peaknull as pn


def _lat(trains: Sequence[np.ndarray], t: float, half: float = 0.06) -> np.ndarray:
    out = np.full(len(trains), np.nan)
    for j, tr in enumerate(trains):
        a, b = np.searchsorted(tr, [t - half, t + half])
        if b > a:
            out[j] = tr[a:b].mean() - t
    return out


def _pattern(c: np.ndarray, k: int, half: int = 5) -> np.ndarray:
    v = c[:, max(k - half, 0):k + half + 1].sum(1).astype(float)
    return v / v.sum() if v.sum() > 0 else v


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d > 0 else np.nan


def _order(lat: np.ndarray, rng, perms: int = 499):
    """lat: events x electrodes (NaN where the electrode did not fire). Learn on events 0, 2, 4, ..., test on the rest."""
    a, b = lat[0::2], lat[1::2]
    ok = (np.sum(np.isfinite(a), 0) >= 3) & (np.sum(np.isfinite(b), 0) >= 3)
    if ok.sum() < 5:
        return np.nan, np.nan, np.nan, int(ok.sum())
    ma, mb = np.nanmean(a[:, ok], 0), np.nanmean(b[:, ok], 0)
    rho = spearmanr(ma, mb)[0]
    null = [spearmanr(ma, rng.permutation(mb))[0] for _ in range(perms)]
    return float(rho), float(np.quantile(null, 0.95)), float(1000 * np.nanstd(np.concatenate([ma, mb]))), int(ok.sum())


def second_wave(c: np.ndarray, trains: Sequence[np.ndarray], ev: np.ndarray, rng, bin_s: float = 0.010, sb: float = 2.0, valley=(14, 28), late=(30, 50), rise_min: float = 0.1,
                det: pn.Detector = pn.Detector()) -> Dict[str, float]:
    c = np.asarray(c, float)
    pooled = c.sum(0)
    y = gaussian_filter1d(pooled, sb)
    n = y.size
    t0, tv, t1, dur, rise, kept = [], [], [], [], [], []
    for s, e in ev:
        p = int(s) + int(np.argmax(y[s:min(e, n)]))
        if p + late[1] + 1 >= n or y[p] <= 0:
            continue
        v = p + valley[0] + int(np.argmin(y[p + valley[0]:p + valley[1] + 1]))
        q = p + late[0] + int(np.argmax(y[p + late[0]:p + late[1] + 1]))
        t0.append(p), tv.append(v), t1.append(q), dur.append(e - s), rise.append((y[q] - y[v]) / y[p]), kept.append((int(s), int(e)))
    out: Dict[str, float] = {"events": len(t0)}
    if len(t0) < 8:
        return out
    t0, t1, dur, rise, kept = np.array(t0), np.array(t1), np.array(dur), np.array(rise), np.array(kept)
    has = rise >= rise_min
    out.update({"with a late rise": int(has.sum()), "share with a late rise": float(has.mean()), "event length, median (s)": float(np.median(dur) * bin_s)})
    # order of the electrodes at the main peak (all events) and at the late peak (events with a late rise)
    lat0 = np.array([_lat(trains, (p + 0.5) * bin_s) for p in t0])
    rho, null, spread, k = _order(lat0, rng)
    out.update({"order, main peak": rho, "order, main peak: shuffled 95 %": null, "spread of latencies, main peak (ms)": spread, "electrodes in the order": k})
    if has.sum() >= 8:
        l0, l1 = lat0[has], np.array([_lat(trains, (q + 0.5) * bin_s) for q in t1[has]])
        rho, null, spread, _ = _order(l1, rng)
        out.update({"order, late peak": rho, "order, late peak: shuffled 95 %": null, "spread of latencies, late peak (ms)": spread})
        a, b = l0[0::2], l1[1::2]
        ok = (np.sum(np.isfinite(a), 0) >= 3) & (np.sum(np.isfinite(b), 0) >= 3)
        if ok.sum() >= 5:
            out["order, main (learnt) to late (tested)"] = float(spearmanr(np.nanmean(a[:, ok], 0), np.nanmean(b[:, ok], 0))[0])
        # spatial pattern of the late wave
        pm, pl = np.array([_pattern(c, p) for p in t0[has]]), np.array([_pattern(c, q) for q in t1[has]])
        perm = pn.match_events(kept[has], pooled[t0[has]] + 1.0, rng)
        if perm is not None:
            out.update({"late pattern vs main pattern, same event": float(np.nanmean([_cos(pl[i], pm[i]) for i in range(len(pl))])),
                        "late pattern vs main pattern, other event": float(np.nanmean([_cos(pl[i], pm[perm[i]]) for i in range(len(pl))])),
                        "late pattern vs late pattern, other event": float(np.nanmean([_cos(pl[i], pl[perm[i]]) for i in range(len(pl))])),
                        "mean late pattern vs mean main pattern": _cos(pl.mean(0), pm.mean(0)),
                        "mean late pattern vs mean main pattern, electrodes permuted": float(np.mean([_cos(pl.mean(0), rng.permutation(pm.mean(0))) for _ in range(200)]))})
    # timing of the first reported peak after the main one
    pk = det.of_smooth(gaussian_filter1d(pooled, 4.0))
    lag, length = [], []
    for p, (s, e) in zip(t0, kept):
        nxt = pk[(pk >= p + 15) & (pk < e + 5)]
        if nxt.size:
            lag.append((nxt[0] - p) * bin_s), length.append((e - s) * bin_s)
    if len(lag) >= 8:
        lag, length = np.array(lag), np.array(length)
        out.update({"events with a later peak": len(lag), "share of events with a later peak": len(lag) / len(t0), "latency of the next peak, median (s)": float(np.median(lag)), "CV of the latency": float(lag.std() / lag.mean()),
                    "CV of latency / event length": float((lag / length).std() / (lag / length).mean()), "latency against event length (rank correlation)": float(spearmanr(lag, length)[0])})
    return out


def trough_silence(na: pn.Native, nb: pn.Native, sb: float, rng, det: pn.Detector = pn.Detector(), sims: int = 50, half: int = 2) -> Dict[str, float]:
    a_s = gaussian_filter1d(na.real, sb)
    pk = det.of_smooth(a_s)
    pk = pk[na.late[pk]]
    tr = [pk[k] + 1 + int(np.argmin(a_s[pk[k] + 1:pk[k + 1]])) for k in range(len(pk) - 1) if na.rec[pk[k]] == na.rec[pk[k + 1]] and pk[k + 1] - pk[k] >= 2]
    out: Dict[str, float] = {"troughs": len(tr)}
    if len(tr) < 10 or na.n < 4:
        return out
    tr = np.array(tr)
    use = [k for k in range(len(pk) - 1) if na.rec[pk[k]] == na.rec[pk[k + 1]] and pk[k + 1] - pk[k] >= 2]
    peaks = np.unique(np.concatenate([pk[use], pk[np.array(use) + 1]]))
    idx_t, idx_p = tr[:, None] + np.arange(-half, half + 1), peaks[:, None] + np.arange(-half, half + 1)

    def read(b):                                                     # electrodes x layout -> silent share and spikes at troughs and peaks
        ct, cp = b[:, idx_t].sum(2), b[:, idx_p].sum(2)              # electrodes x instants
        return float((ct == 0).mean()), float(ct.sum(0).mean()), float((cp == 0).mean()), ct
    real = nb.traces(None)
    st, nt, sp, ct = read(real)
    shares = real[:, nb.score].sum(1)
    shares = shares / shares.sum() if shares.sum() > 0 else np.full(len(shares), 1.0 / len(shares))
    expect = float(np.mean([np.mean((1.0 - shares) ** int(k)) for k in ct.sum(0)]))      # the same numbers of spikes, electrodes independent
    other = [read(nb.traces(nb.permutations(rng, block=True)))[:3] for _ in range(sims)]
    o = np.array(other).mean(0)
    out.update({"silent share at troughs": st, "silent share at troughs, other event": float(o[0]), "silent share at troughs, same spikes spread independently": expect,
                "spikes at troughs": nt, "spikes at troughs, other event": float(o[1]), "silent share at peaks": sp, "silent share at peaks, other event": float(o[2])})
    return out
