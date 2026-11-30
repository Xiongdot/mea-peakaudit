"""A matched challenge for the question "is there a common rise inside the events beyond one rise and fall?"
(round 10; after the round-9 review).

For one well - the same event times, the same shares of the electrodes - five versions are generated:

    R   every event is one peak
    A   the peak is followed by a smooth plateau: no further common rise
    B   a share `depth` of the plateau's spikes is moved into waves, one every `gap_s`, at the SAME latency in
        every event (a stable, event-locked template); the rest stays a plateau
    C   the same waves, each displaced by up to +-`jitter_s` anew in every event (common to all electrodes, specific
        to the event)
    N   as R, with `starts_factor` times as many events (nothing else changes)

A, B and C have the same number of starts, the same event length and the same expected number of spikes on every
electrode. Three statistics of the spike trains: 'poisson' (independent spikes - the generating rule of the one-hump
reference), 'regular' (gamma renewal of shape 4 in operational time - refractory-like, counts less variable than
Poisson) and 'bursty' (every spike brings on average one more within a few ms - counts more variable).

`write_tail` writes the same A / B / C tails after every event of a REAL recording, whose own firing (temporal
correlation, regularity, whatever structure it has) is left as it is.

`readings` computes, for one recording, what the simple read-outs and the calibration report; `decide` turns the
readings of a version (and of the R version of the same well) into statements.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import peaknull as pn, waves as wv
from .data import Recording

SCENARIOS = ("R", "A", "B", "C", "N")
TRAINS = ("poisson", "regular", "bursty")
TRUTH = {"R": "no", "A": "no", "B": "yes", "C": "yes", "N": "no"}


# ------------------------------------------------------------------------------------------------ generator
def _tail_rate(t: np.ndarray, t0: float, scenario: str, rate: float, waves: int, gap_s: float, depth: float, wave_sd: float, shifts: np.ndarray) -> np.ndarray:
    """Pooled rate (spikes per s) of the tail of one event that has its main peak at t0."""
    if scenario in ("R", "N"):
        return np.zeros(t.size)
    a, b = t0, t0 + (waves + 0.5) * gap_s                         # the plateau begins under the main peak: no dip, no second rise at its onset
    m = 0.0 if scenario == "A" else depth
    out = np.where((t >= a) & (t < b), (1.0 - m) * rate, 0.0)
    if m > 0:
        per_wave = m * rate * (waves + 0.5) * gap_s / waves
        for k in range(waves):
            c = t0 + gap_s * (k + 1) + (shifts[k] if scenario == "C" else 0.0)
            out += per_wave * np.exp(-0.5 * ((t - c) / wave_sd) ** 2) / (wave_sd * np.sqrt(2 * np.pi))
    return out


def _train(rng, lam: np.ndarray, dt: float, kind: str) -> np.ndarray:
    """Spike times of one electrode with rate `lam` (per s, on a grid of step dt)."""
    cum = np.concatenate([[0.0], np.cumsum(lam) * dt])
    grid = np.arange(cum.size) * dt
    total = cum[-1]
    if total <= 0:
        return np.empty(0)
    if kind == "poisson":
        u = np.sort(rng.uniform(0, total, rng.poisson(total)))
    elif kind == "regular":                                         # gamma renewal, shape 4, mean interval 1 in operational time
        n = int(total + 6 * np.sqrt(total / 4 + 1) + 20)
        u = np.cumsum(rng.gamma(4.0, 0.25, n)) - rng.uniform(0, 1)
        u = u[(u >= 0) & (u < total)]
    elif kind == "bursty":                                          # parents at half the rate, each with Poisson(1) followers within a few ms
        u = np.sort(rng.uniform(0, total, rng.poisson(total / 2.0)))
    else:
        raise ValueError(kind)
    x = np.interp(u, cum, grid)
    if kind == "bursty" and x.size:
        k = rng.poisson(1.0, x.size)
        x = np.sort(np.concatenate([x, np.repeat(x, k) + rng.exponential(0.003, int(k.sum()))]))
    return x


def challenge_well(seed: int, scenario: str, train: str = "poisson", minutes: float = 15.0, n_el: int = 16, outer_per_min: float = 5.0, waves: int = 3, density: float = 2.0,
                   depth: float = 0.2, gap_s: float = 0.4, wave_sd: float = 0.04, jitter_s: float = 0.15, starts_factor: float = 1.5, background_hz: float = 0.2,
                   share_cv: float = 0.6) -> Tuple[Recording, Dict[str, float]]:
    """One version of one well. `density`: spikes per 10-ms bin on HALF of the electrodes during the tail.
    The event times and the shares of the electrodes depend on `seed` only (and on N for the number of events);
    the spikes are drawn anew for every version."""
    assert scenario in SCENARIOS and train in TRAINS
    lay = np.random.default_rng([seed, 1])
    T = 60.0 * minutes
    w = lay.lognormal(0, np.sqrt(np.log(1 + share_cv ** 2)), n_el)
    w /= w.sum()
    length = 0.1 + (waves + 0.5) * gap_s
    per_min = outer_per_min * (starts_factor if scenario == "N" else 1.0)
    lay_t = np.random.default_rng([seed, 2 if scenario == "N" else 1, 7])
    starts, t = [], 5.0
    mean_gap = max(60.0 / per_min - length, 2.6)
    while True:
        t += max(lay_t.gamma(3.0, mean_gap / 3.0), 2.5)
        if t + length + 3.0 > T:
            break
        starts.append(t)
        t += length
    starts = np.array(starts)
    shifts = np.random.default_rng([seed, 3]).uniform(-jitter_s, jitter_s, (len(starts), waves))
    rate = 2.0 * density * 100.0                                    # all electrodes, spikes per s
    first = max(120.0, 25.0 * density)
    dt = 0.001
    grid = (np.arange(int(T / dt)) + 0.5) * dt
    lam = np.zeros(grid.size)
    for i, t0 in enumerate(starts):
        a, b = np.searchsorted(grid, [t0 - 0.15, t0 + length + 0.6])
        g = grid[a:b]
        main = 0.75 * first * np.exp(-0.5 * ((g - t0) / 0.015) ** 2) / (0.015 * np.sqrt(2 * np.pi)) + 0.25 * first * np.where(g >= t0, np.exp(-(g - t0) / 0.06) / 0.06, 0.0)
        lam[a:b] += main + _tail_rate(g, t0, scenario, rate, waves, gap_s, depth, wave_sd, shifts[i])
    rng = np.random.default_rng([seed, 11, SCENARIOS.index(scenario), TRAINS.index(train), int(round(1000 * depth))])
    trains = {}
    for j in range(n_el):
        x = _train(rng, w[j] * lam, dt, train)
        bg = rng.uniform(0, T, rng.poisson(background_hz * T))
        x = np.sort(np.concatenate([x, bg]))
        trains[f"e{j:02d}"] = x[(x >= 0) & (x < T)]
    truth = {"scenario": scenario, "train": train, "starts": len(starts), "starts per min": len(starts) / minutes, "waves": waves, "density": density, "depth": 0.0 if scenario in ("R", "A", "N") else depth,
             "tail spikes": 0.0 if scenario in ("R", "N") else rate * (waves + 0.5) * gap_s}
    return Recording("challenge", f"s{seed}", "single", scenario, trains, 0.0, T, {}), truth


# ------------------------------------------------------------------------------------------------ tails written into real recordings
def write_tail(rec: Recording, electrodes: Sequence[str], scenario: str, seed: int, waves: int = 3, depth: float = 0.2, factor: float = 1.0, gap_s: float = 0.4, wave_sd: float = 0.04,
               jitter_s: float = 0.15, bin_s: float = 0.010) -> Tuple[Recording, Dict[str, float]]:
    """A / B / C tails after the main peak of every outer event of a real recording. The plateau has `factor` times
    the recording's own median count per bin inside its events; every electrode receives its own share of the spikes
    of the events. The written spikes are independent (Poisson); the recording's own spikes are untouched."""
    assert scenario in ("A", "B", "C")
    c = wv.binned(rec, electrodes, bin_s).astype(float)
    ev = pn.outer_events(c)
    pooled = c.sum(0)
    y = gaussian_filter1d(pooled, 2.0)
    inside = np.concatenate([pooled[s:e] for s, e in ev]) if len(ev) else np.zeros(1)
    rate = factor * float(np.median(inside)) / bin_s                # spikes per s, all electrodes
    mask = np.zeros(pooled.size, bool)
    for s_, e_ in ev:
        mask[s_:e_] = True
    share = c[:, mask].sum(1) if mask.any() else np.ones(len(electrodes))
    share = share / share.sum() if share.sum() > 0 else np.full(len(electrodes), 1.0 / len(electrodes))
    peaks = np.array([(s + int(np.argmax(y[s:e])) + 0.5) * bin_s for s, e in ev])
    shifts = np.random.default_rng([seed, 3]).uniform(-jitter_s, jitter_s, (len(ev), waves))
    rng = np.random.default_rng([seed, 13, "ABC".index(scenario), int(round(1000 * depth))])
    dt, T = 0.001, rec.duration
    grid = (np.arange(int(T / dt)) + 0.5) * dt
    lam = np.zeros(grid.size)
    for i, t0 in enumerate(peaks):
        a, b = np.searchsorted(grid, [t0, t0 + (waves + 0.5) * gap_s + 0.4])
        lam[a:b] += _tail_rate(grid[a:b], t0, scenario, rate, waves, gap_s, depth, wave_sd, shifts[i])
    trains = dict(rec.trains)
    for j, e in enumerate(electrodes):
        x = _train(rng, share[j] * lam, dt, "poisson") + rec.t0
        trains[e] = np.sort(np.concatenate([rec.trains[e], x]))
    out = Recording(rec.dataset, rec.unit, rec.stage, scenario, trains, rec.t0, rec.t1, dict(rec.meta))
    return out, {"scenario": scenario, "events": len(ev), "rate": rate, "depth": 0.0 if scenario == "A" else depth, "written spikes": rate * (waves + 0.5) * gap_s * len(ev)}


# ------------------------------------------------------------------------------------------------ readings and statements
def readings(rec: Recording, electrodes: Sequence[str], seed: int, sigmas: Sequence[float] = (2.0, 4.0), sims: int = 200, with_native: bool = True, with_thinned: bool = True) -> List[dict]:
    """Rows (half x filter width) with the simple read-outs and the calibration of one recording."""
    det = pn.Detector()
    rng, extra = np.random.default_rng([seed, 21]), np.random.default_rng([seed, 22])
    a, b = wv.halves(electrodes)
    minutes = rec.duration / 60.0
    rows = []
    for swap, (x, y) in enumerate(((a, b), (b, a))):
        cx, cy = wv.binned(rec, x, det.bin_s), wv.binned(rec, y, det.bin_s)
        for r in pn.calibrate_half(cx, cy, rng, sigmas, det, sims, with_native=with_native, with_thinned=with_thinned, extra_rng=extra):
            if r.get("status") == "ok":
                r.update({"peaks per min": r["O"] / minutes, "peaks per event": r["O"] / max(r["events"], 1), "peaks per active s": r["O"] / max(r["active time (s)"], 1e-9)})
            rows.append({"half": swap, **r})
    return rows


SIMPLE = ("peaks per min", "peaks per event", "peaks per active s")


def _both(rows: List[dict], col: str) -> str:
    v = [r.get(col, "not scorable") for r in rows]
    if len(v) < 2 or any(x == "not scorable" for x in v):
        return "abstain"
    return "yes" if all(x == "more" for x in v) else "no"


def decide(rows: List[dict], base: List[dict] | None, sigma_ms: int, band: float = 1.25, margin: float = 0.10, min_pairs: int = 10) -> Dict[str, object]:
    """Statements of every way of reading at one filter width. `rows`: readings of the recording; `base`: readings
    of the comparison recording of the same well (R version, or the untouched real recording) for the simple
    read-outs, which need one. 'yes' = there is a common rise inside the events beyond one rise and fall."""
    r = [x for x in rows if x.get("sigma_ms") == sigma_ms and x.get("status") == "ok"]
    out: Dict[str, object] = {}
    if len(r) < 2:
        return {k: "abstain" for k in SIMPLE + ("one hump", "other half", "one hump + other half", "thinned", "native", "same minus other", "label")}
    mean = lambda rr, k: float(np.mean([x[k] for x in rr]))            # noqa: E731
    out["starts per min"] = mean(r, "starts per min")
    if base is not None:
        bb = [x for x in base if x.get("sigma_ms") == sigma_ms and x.get("status") == "ok"]
        for k in SIMPLE:
            if len(bb) == 2 and mean(bb, k) > 0:
                out[k + " (ratio)"] = mean(r, k) / mean(bb, k)
                out[k] = "yes" if out[k + " (ratio)"] > band else "no"
            else:
                out[k] = "abstain"
        if len(bb) == 2 and mean(bb, "starts per min") > 0:
            out["starts (ratio)"] = out["starts per min"] / mean(bb, "starts per min")
    out["one hump"] = _both(r, "one hump: late")
    out["thinned"] = _both(r, "thinned (unit): late") if "thinned (unit): late" in r[0] else "abstain"
    out["native"] = _both(r, "native: late") if "native: late" in r[0] else "abstain"
    out["O/E one hump"] = float(np.mean([x["O late"] / x["E late"] if x["E late"] > 0 else np.nan for x in r]))
    lab = [x.get("readout label", "not scorable") for x in r]
    if any(v == "not scorable" for v in lab):
        out["other half"] = "abstain"
    else:
        out["other half"] = "yes" if all(v in ("stable template", "event-specific") for v in lab) else "no"
    out["label"] = lab[0] if lab[0] == lab[1] else ("not scorable" if "not scorable" in lab else "halves disagree")
    for k in ("readout contrast", "readout other event", "readout other event (peak-aligned)", "readout hump", "readout pairs"):
        out[k] = float(np.nanmean([x.get(k, np.nan) for x in r]))
    out["excess over hump"] = out["readout contrast"] - out["readout hump"]
    a, b = out["one hump"], out["other half"]
    out["one hump + other half"] = "yes" if (a == "yes" and b == "yes") else ("no" if (a == "no" or b == "no") else "abstain")
    old = []
    for x in r:
        if not np.isfinite(x.get("readout contrast", np.nan)) or x.get("readout pairs", 0) < min_pairs or not np.isfinite(x.get("readout other hi", np.nan)):
            old.append("abstain")
        else:
            old.append("yes" if (x["readout contrast"] > x["readout other hi"] and x["readout contrast"] - x["readout other event"] > margin) else "no")
    out["same minus other"] = "abstain" if "abstain" in old else ("yes" if all(v == "yes" for v in old) else "no")
    return out
