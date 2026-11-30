"""Is there a chance of another wave, and is it taken?  (science branch of round 9, after the round-8 review)

For every network event: its main peak - the highest point of the smoothed count of one half of the electrodes (A)
inside the event; with `first` the search is limited to that many bins from the start - is located. Two things are
then read ("first peak" below means this peak):

  still active   the raw count of A 200-280 ms after the first peak, as a share of its count around the peak
                 (+-25 ms): is there activity left when the late window begins?
  late rise      A also gives the instant of its lowest point 140-280 ms and of its highest point 300-500 ms after
                 the first peak; the other half of the electrodes (B) is read at these two instants; the rise of B
                 from the one to the other is expressed as a share of B's response at the first peak.

The rise is reported for all events, for those still active and for those that had fallen silent ("re-ignition").
Reference: B taken from another event at the same offsets from that event's own first peak (matched as in
`peaknull.match_events`), which keeps whatever every event does at these latencies and removes what the two halves
share in one particular event.

The windows are those of the review's reading of Trujillo et al. (second peak at 300-500 ms); they are not tuned to
any other preparation.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .peaknull import match_events


def late_rise(c_a: np.ndarray, c_b: np.ndarray, ev: np.ndarray, rng, sb: float = 2.0, first: int | None = None, valley: Sequence[int] = (14, 28), late: Sequence[int] = (30, 50),
              alive: Sequence[int] = (20, 28), thresholds: Sequence[float] = (0.1, 0.2), sims: int = 200, rise_min: float = 0.1) -> Dict[str, float]:
    a_raw, b_raw = np.asarray(c_a, float).sum(0), np.asarray(c_b, float).sum(0)
    a, b = gaussian_filter1d(a_raw, sb), gaussian_filter1d(b_raw, sb)
    n = a.size
    t0, lo, hi, live, keep = [], [], [], [], []
    for k, (s, e) in enumerate(ev):
        p = int(s) + int(np.argmax(a[s:min(e, n)] if first is None else a[s:min(s + first, n)]))
        if p < 3 or p + late[1] + 1 >= n:
            continue
        init = a_raw[p - 2:p + 3].mean()
        if init <= 0:
            continue
        t0.append(p)
        lo.append(valley[0] + int(np.argmin(a[p + valley[0]:p + valley[1] + 1])))
        hi.append(late[0] + int(np.argmax(a[p + late[0]:p + late[1] + 1])))
        live.append(a_raw[p + alive[0]:p + alive[1] + 1].mean() / init)
        keep.append(k)
    out: Dict[str, float] = {"events read": len(t0)}
    if len(t0) < 4:
        return out
    t0, lo, hi, live = np.array(t0), np.array(lo), np.array(hi), np.array(live)
    init_b = np.array([b[p - 2:p + 3].mean() for p in t0])
    scale = float(init_b.mean())
    if scale <= 0:
        return out
    rise = b[t0 + hi] - b[t0 + lo]
    out.update({"first peak on B (spikes per bin)": scale, "late rise / first peak": float(rise.mean() / scale), "events with a rise": float(np.mean(rise > rise_min * scale)),
                "activity left, median": float(np.median(live))})
    for th in thresholds:
        on = live >= th
        tag = f"{int(100 * th)} %"
        out[f"still active ({tag})"] = float(on.mean())
        out[f"n active ({tag})"], out[f"n silent ({tag})"] = int(on.sum()), int((~on).sum())
        out[f"late rise, active ({tag})"] = float(rise[on].mean() / scale) if on.any() else float("nan")
        out[f"late rise, silent ({tag})"] = float(rise[~on].mean() / scale) if (~on).any() else float("nan")
        out[f"with a rise, active ({tag})"] = float(np.mean(rise[on] > rise_min * scale)) if on.any() else float("nan")
        out[f"with a rise, silent ({tag})"] = float(np.mean(rise[~on] > rise_min * scale)) if (~on).any() else float("nan")
    # the other half from another event, at the same offsets from that event's own first peak
    evk = np.asarray(ev)[keep]
    output = np.array([a_raw[s:e].sum() for s, e in evk])
    null = []
    for _ in range(sims):
        p = match_events(evk, output, rng)
        if p is None:
            break
        hi_i, lo_i = np.clip(t0[p] + hi, 0, n - 1), np.clip(t0[p] + lo, 0, n - 1)
        null.append(float((b[hi_i] - b[lo_i]).mean() / scale))
    if null:
        out.update({"other event": float(np.mean(null)), "other lo": float(np.quantile(null, 0.025)), "other hi": float(np.quantile(null, 0.975))})
    return out


def two_clocks(c_a: np.ndarray, c_b: np.ndarray, ev: np.ndarray, rng, sb: float = 2.0, valley: Sequence[int] = (14, 28), late: Sequence[int] = (30, 50), alive: Sequence[int] = (20, 28),
               lead: int = 5, sims: int = 100, phi_b: float = 1.0, rise_min: float = 0.1) -> Dict[str, Dict[str, float]]:
    """The targeted read-out of the second wave on ONE list of events, with two clocks: latencies counted from the
    start of the event (its first bout) and from its main peak on the locating electrodes A. For each clock:

      events                   all events of the list
      reach the window         the event has not ended 300 ms after the reference instant
      still active             A at 200-280 ms holds at least 10 % of its count around the main peak
      readable pairs           A rises from its lowest point at 140-280 ms to its highest at 300-500 ms by at least
                               `rise_min` of its main peak
      rise on B                B (the other electrodes) at these two instants, highest minus lowest, in spikes per
                               10-ms bin: mean over all events, over those still active, over the readable pairs
      first peak on B          the divisor used to express the rise as a share
      other event              B taken from another, matched event at the same offsets from its own reference
      one hump                 B replaced, event by event, by its single rise and fall with independent noise
    """
    from .peaknull import draw, one_hump
    a_raw, b_raw = np.asarray(c_a, float).sum(0), np.asarray(c_b, float).sum(0)
    a, b = gaussian_filter1d(a_raw, sb), gaussian_filter1d(b_raw, sb)
    n = a.size
    ev = np.asarray(ev)
    out: Dict[str, Dict[str, float]] = {}
    if len(ev) < 4:
        return out
    peak = np.array([int(s) + int(np.argmax(a[s:min(e, n)])) for s, e in ev])
    hump = np.zeros(n)
    for s, e in ev:
        hump[s:e] = one_hump(b_raw[s:e])
    perm = match_events(ev, np.array([a_raw[s:e].sum() for s, e in ev]) + 1.0, rng)
    for clock, ref in (("start", ev[:, 0] + lead), ("main peak", peak)):
        ok = (ref >= 3) & (ref + late[1] + 1 < n) & (peak >= 3)
        idx = np.flatnonzero(ok)
        if idx.size < 4:
            continue
        r, pk, end = ref[idx], peak[idx], ev[idx, 1]
        init_a = np.array([a_raw[p - 2:p + 3].mean() for p in pk])
        init_b = np.array([b[p - 2:p + 3].mean() for p in pk])
        lo = np.array([valley[0] + int(np.argmin(a[x + valley[0]:x + valley[1] + 1])) for x in r])
        hi = np.array([late[0] + int(np.argmax(a[x + late[0]:x + late[1] + 1])) for x in r])
        reach = end >= r + late[0]
        live = np.array([a_raw[x + alive[0]:x + alive[1] + 1].mean() for x in r]) >= 0.1 * np.maximum(init_a, 1e-9)
        pair = (a[r + hi] - a[r + lo]) >= rise_min * np.array([a[p] for p in pk])
        rise = b[r + hi] - b[r + lo]
        scale = float(init_b.mean())
        row = {"events": int(len(ev)), "events read": int(idx.size), "reach the window": int(reach.sum()), "still active": int(live.sum()), "readable pairs": int(pair.sum()),
               "first peak on B": scale, "rise on B, all events": float(rise.mean()), "rise on B, still active": float(rise[live].mean()) if live.any() else float("nan"),
               "rise on B, readable pairs": float(rise[pair].mean()) if pair.any() else float("nan"), "rise / first peak": float(rise.mean() / scale) if scale > 0 else float("nan")}
        if perm is not None:
            pos = {k: j for j, k in enumerate(idx)}
            oth = []
            for j, k in enumerate(idx):
                d = perm[k]
                base = ref[d]
                if 0 <= base + lo[j] and base + hi[j] < n:
                    oth.append(b[base + hi[j]] - b[base + lo[j]])
            row["rise on B, other event"] = float(np.mean(oth)) if oth else float("nan")
        ph = float(np.clip(phi_b, 0.2, 4.0))
        null = []
        for _ in range(sims):
            z = gaussian_filter1d(draw(rng, hump, ph), sb)
            null.append(float((z[r + hi] - z[r + lo]).mean()))
        row.update({"rise on B, one hump": float(np.mean(null)), "one hump lo": float(np.quantile(null, 0.025)), "one hump hi": float(np.quantile(null, 0.975))})
        out[clock] = row
    return out

