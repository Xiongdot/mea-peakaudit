"""How many peaks a smoothed-rate peak detector reports inside network events, and how many it would report anyway.

A network event is cut on a set of electrodes by a rule that does not look for peaks (`outer_events`). Inside the
events a peak detector (Gaussian smoothing of the pooled 10-ms count, then height, prominence and a smallest
distance) reports O peaks. Two references say how many peaks to expect when nothing but one rise and fall
happens in an event:

  parametric   every event is replaced by the best fit to its own counts that rises to one mode and falls after
               it; independent counts of a given dispersion are drawn around it (`expected_parametric`). It asks:
               "is there more than one rise and fall, beyond independent fluctuation?" A second peak that comes
               at the same latency in every event is NOT part of this reference and will show as excess.
  native       every electrode keeps a whole trace of its own, taken from another event of the same recording
               that is close in time, length and output (`Native`). The traces keep refractoriness, private
               bursts and every time course that repeats from event to event; what is cut is the co-fluctuation
               of the electrodes within one and the same event. A second peak at a fixed latency IS part of
               this reference. (Idea of the round-8 review; implementation ours.)

`thinning` is the observation control of the review: the same events, the same thresholds, a share q of the spikes
kept at random, against the smoothed count multiplied by q. `readout` asks whether the electrodes that did not
choose the peaks rise at the peaks and fall at the troughs, and whether they do so for the same event only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

from . import waves as wv

SIGMAS = (1, 2, 4, 8)           # bins of 10 ms
SLOW = 25                       # bins: slow envelope of one electrode (250 ms)
LATE = 30                       # bins: 'late' peaks lie 300 ms or more after the start of their event


@dataclass(frozen=True)
class Detector:
    """The peak detector of the round-6 review; thresholds are in spikes per bin of the pooled count."""
    bin_s: float = 0.010
    height: float = 1.5
    prominence: float = 1.0
    distance: int = 8

    def of_smooth(self, y: np.ndarray, scale: float = 1.0) -> np.ndarray:
        return find_peaks(y, height=self.height * scale, prominence=self.prominence * scale, distance=self.distance)[0]

    def peaks(self, x: np.ndarray, sb: float, scale: float = 1.0) -> np.ndarray:
        """Peak positions. `scale` multiplies height and prominence: scale = 1/q is the same as counting on q x."""
        return self.of_smooth(gaussian_filter1d(np.asarray(x, float), sb), scale)


# ------------------------------------------------------------------------------------------------ events
def outer_events(c: np.ndarray, p: wv.WaveParams = wv.WaveParams(), gap_bins: int = 100, lead: int = 5, drop_ends: bool = True) -> np.ndarray:
    """Outer events on the electrodes in `c` (electrodes x bins): causal bouts joined when less than `gap_bins`
    apart; array of (start, end), end exclusive, start `lead` bins before the first bout."""
    bouts = wv.detect_waves(c.astype(np.int32), p)
    if len(bouts) == 0:
        return np.empty((0, 2), dtype=np.int64)
    new = np.concatenate(([True], (bouts[1:, 0] - bouts[:-1, 1]) >= gap_bins))
    first = np.flatnonzero(new)
    last = np.concatenate((first[1:] - 1, [len(bouts) - 1]))
    ev = np.column_stack([np.maximum(bouts[first, 0] - lead, 0), bouts[last, 1]]).astype(np.int64)
    return ev[1:-1] if drop_ends else ev


def observed(pooled: np.ndarray, ev: np.ndarray, sb: float, det: Detector = Detector(), tail: int = 5, scale: float = 1.0, late_from: int = 0) -> np.ndarray:
    """Peaks per event on the continuous record: peaks from `late_from` bins after the start of an event to
    `tail` bins after its end."""
    pk = det.peaks(pooled, sb, scale)
    end = ev[:, 1] + tail
    return np.clip(np.searchsorted(pk, end) - np.searchsorted(pk, np.minimum(ev[:, 0] + late_from, end)), 0, None).astype(float)


# ------------------------------------------------------------------------------------------------ noise
def draw(rng, mean: np.ndarray, phi: float) -> np.ndarray:
    """Independent counts with the given means and variance = phi x mean: binomial below 1 (the number of
    trials is rounded up or down at random so that the mean is kept), Poisson at 1, negative binomial above."""
    mean = np.asarray(mean, float)
    if abs(phi - 1.0) < 0.02:
        return rng.poisson(mean).astype(float)
    if phi < 1.0:
        n = mean / (1.0 - phi)
        n = np.floor(n) + (rng.random(mean.shape) < (n - np.floor(n)))
        return rng.binomial(n.astype(np.int64), 1.0 - phi).astype(float)
    out = np.zeros(mean.shape)
    pos = mean > 0
    out[pos] = rng.negative_binomial(mean[pos] / (phi - 1.0), 1.0 / phi)
    return out


def one_hump(x: np.ndarray) -> np.ndarray:
    """Least-squares fit to the counts of an event that rises to one mode and falls after it (the mode is at
    the maximum of the counts smoothed over 50 ms, silence assumed outside the event)."""
    from sklearn.isotonic import isotonic_regression
    x = np.asarray(x, float)
    if x.size < 3:
        return x
    k = int(np.argmax(gaussian_filter1d(x, 5, mode="constant")))
    up, down = isotonic_regression(x[:k + 1], increasing=True), isotonic_regression(x[k:], increasing=False)
    return np.concatenate([up[:-1], [max(up[-1], down[0])], down[1:]])


def white_left(sb: float, slow: float = SLOW) -> float:
    """Variance that white noise of unit variance keeps after 'smoothed with sb' minus 'smoothed with slow'."""
    return 1 / (2 * np.sqrt(np.pi) * sb) - 2 / np.sqrt(2 * np.pi * (sb ** 2 + slow ** 2)) + 1 / (2 * np.sqrt(np.pi) * slow)


def private_dispersion(c: np.ndarray, use: np.ndarray, sb: float) -> float:
    """Dispersion of the pooled count that the electrode-private fluctuations at filter width sb amount to:
    every electrode's smoothed count regressed through the origin on that of the others; residual variances
    corrected for the private noise that the regressor carries."""
    y = np.array([gaussian_filter1d(np.asarray(ce, float), sb)[use] for ce in c])
    tot, n = y.sum(0), len(y)
    if tot.size == 0 or tot.mean() <= 0:
        return float("nan")
    a, res = np.zeros(n), np.zeros(n)
    for e in range(n):
        o = tot - y[e]
        a[e] = (y[e] @ o) / (o @ o) if (o @ o) > 0 else 0.0
        res[e] = np.mean((y[e] - a[e] * o) ** 2)
    v = np.clip(np.linalg.solve(np.eye(n) + (a ** 2)[:, None] * (1 - np.eye(n)), res), 0, None)
    return float(v.sum() * 2 * np.sqrt(np.pi) * sb / tot.mean())


def dispersions(c: np.ndarray, ev: np.ndarray, sigmas: Sequence[float] = SIGMAS) -> Dict[str, object]:
    """The three estimates of round 8: phi0 (10-ms bins, around each electrode's own slow envelope, all bins of
    the events), matched (at the width of the filter, inside the events) and private (see above)."""
    c = np.asarray(c, float)
    pooled = c.sum(0)
    mask, inner = np.zeros(pooled.size, bool), np.zeros(pooled.size, bool)
    for s, e in ev:
        mask[s:e] = True
        if e - s >= 60:
            inner[s + 30:e - 10] = True
    slow = [gaussian_filter1d(ce, SLOW) for ce in c]
    m = pooled[mask].mean() if mask.any() else np.nan
    use = inner if inner.sum() >= 300 else mask
    out = {"phi0": float(sum(np.var((ce - sl)[mask]) for ce, sl in zip(c, slow)) / m), "phi_pool": float(np.var((pooled - np.sum(slow, 0))[mask]) / m),
           "inside": float(inner.sum() / max(mask.sum(), 1)), "matched": {}, "private": {}}
    for sb in sigmas:
        out["matched"][sb] = float(sum(np.var((gaussian_filter1d(ce, sb) - sl)[use]) for ce, sl in zip(c, slow)) / (white_left(sb) * pooled[use].mean()))
        out["private"][sb] = private_dispersion(c, use, sb)
    return out


# ------------------------------------------------------------------------------------------------ parametric reference
def hump_layout(pooled: np.ndarray, ev: np.ndarray, lead: int = 10, gap: int = 30, q: float = 1.0, late_from: int = LATE):
    """One hump per event, laid out one after the other with silences in between (the means of the reference),
    and a mask of the positions that lie `late_from` bins or more after the start of their event."""
    means, late = [np.zeros(0)], [np.zeros(0, bool)]
    for s, e in ev:
        h = q * one_hump(pooled[s:e])
        means += [np.zeros(lead), h, np.zeros(gap)]
        late += [np.zeros(lead, bool), np.arange(h.size) >= late_from, np.ones(gap, bool)]
    return np.concatenate(means), np.concatenate(late)


def expected_parametric(layout: np.ndarray, late: np.ndarray, phi: float, sb: float, rng, det: Detector = Detector(), sims: int = 200) -> np.ndarray:
    """Peaks in `sims` records drawn around the layout with dispersion phi: array (sims, 2) = (all, late)."""
    ph = float(np.clip(phi, 0.2, 4.0))
    out = np.zeros((sims, 2))
    for k in range(sims):
        pk = det.peaks(draw(rng, layout, ph), sb)
        out[k] = pk.size, late[pk].sum()
    return out


def thinned_reference(pooled: np.ndarray, ev: np.ndarray, phi: float, sb: float, rng, det: Detector = Detector(), q: float = 0.25, reps: int = 20, sims: int = 200,
                      late_from: int = LATE, unit_rng=None) -> Dict[str, float]:
    """The parametric reference where its noise is known: a share q of the spikes is kept at random, which moves
    the dispersion to q phi + 1 - q whatever phi was. Reported: mean peak count of `reps` thinned records,
    mean and 95 % interval of the reference at the same q, for all peaks and for the late ones."""
    x = np.asarray(pooled).astype(np.int64)
    obs = np.zeros((reps, 2))
    for k in range(reps):
        y = rng.binomial(x, q)
        obs[k] = observed(y, ev, sb, det).sum(), observed(y, ev, sb, det, late_from=late_from).sum()
    lay, late = hump_layout(pooled, ev, q=q, late_from=late_from)
    ref = expected_parametric(lay, late, q * phi + 1.0 - q, sb, rng, det, sims)
    out = {}
    for j, name in enumerate(("", " late")):
        out.update({f"O thin{name}": float(obs[:, j].mean()), f"E thin{name}": float(ref[:, j].mean()), f"E thin{name} lo": float(np.quantile(ref[:, j], 0.025)),
                    f"E thin{name} hi": float(np.quantile(ref[:, j], 0.975))})
    if unit_rng is not None:
        out.update(thinned_band(pooled, ev, phi, sb, unit_rng, det, q, reps, late_from=late_from))
    return out


def thinned_band(pooled: np.ndarray, ev: np.ndarray, phi: float, sb: float, rng, det: Detector = Detector(), q: float = 0.25, reps: int = 20, parents: int = 40, each: int = 5,
                 late_from: int = LATE) -> Dict[str, float]:
    """The band of the thinned reference in the unit of the observation. The observation is the mean of `reps`
    thinnings of ONE record; a single draw of the thinned model (the band reported before) carries the whole
    thinning noise and is wider. Here `parents` records are drawn from the one-hump model at full rate, each is
    thinned `each` times, and the variance is split into its parent and its thinning part:
    SD of the mean of `reps` thinnings = sqrt(V_parent + V_thinning / reps). Normal band, for late peaks."""
    lay, late = hump_layout(pooled, ev, q=1.0, late_from=late_from)
    lay = np.asarray(lay, float)
    phi = float(np.clip(phi, 0.2, 4.0))
    k = np.zeros((parents, each))
    for a in range(parents):
        x = draw(rng, lay, phi).astype(np.int64)
        for b in range(each):
            pk = det.peaks(rng.binomial(x, q).astype(float), sb)
            k[a, b] = late[pk].sum()
    v_thin = float(k.var(axis=1, ddof=1).mean())
    v_parent = max(float(k.mean(axis=1).var(ddof=1)) - v_thin / each, 0.0)
    sd = float(np.sqrt(v_parent + v_thin / reps))
    m = float(k.mean())
    return {"E thin late (unit)": m, "E thin late lo (unit)": m - 1.96 * sd, "E thin late hi (unit)": m + 1.96 * sd, "thin SD parent": float(np.sqrt(v_parent)), "thin SD thinning": float(np.sqrt(v_thin))}


# ------------------------------------------------------------------------------------------------ native reference
def match_events(ev: np.ndarray, output: np.ndarray, rng, bin_s: float = 0.010, blocks: int = 2, min_block: int = 8, length_scale: float = 0.2) -> np.ndarray | None:
    """A permutation of the events - never an event with itself - inside chronological blocks, by a random
    least-cost assignment on time (scale 300 s), log length (0.2) and log output (0.2). None if fewer than 4."""
    n = len(ev)
    if n < 4:
        return None
    k = blocks if n >= blocks * min_block else 1
    perm = np.arange(n)
    coords = np.column_stack([ev[:, 0] * bin_s / 300.0, np.log1p(ev[:, 1] - ev[:, 0]) / length_scale, np.log1p(output) / 0.2])
    for idx in np.array_split(np.arange(n), k):
        x = coords[idx]
        cost = np.abs(x[:, None, :] - x[None, :, :]).sum(-1) + rng.exponential(0.9, (len(idx), len(idx)))
        np.fill_diagonal(cost, 1e7)
        perm[idx] = idx[linear_sum_assignment(cost)[1]]
    return perm


class Native:
    """The events of a recording as segments of whole electrode traces, real or with donors from other events."""

    def __init__(self, c: np.ndarray, ev: np.ndarray, pad: int = 12, tail: int = 5, gap: int = 20, late_from: int = LATE, length_scale: float = 0.2):
        self.c = np.asarray(c, float)
        self.ev = np.asarray(ev)
        self.n = len(self.ev)
        self.late_from = late_from
        self.length_scale = length_scale           # scale of the log length in the matching of events; smaller = donors of more equal length
        rec, rel, score = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.int64)], [np.zeros(0, bool)]
        for i, (s, e) in enumerate(self.ev):
            r = np.arange(-pad, (e - s) + tail + pad)
            rec += [np.full(gap, -1), np.full(r.size, i)]
            rel += [np.zeros(gap, dtype=np.int64), r]
            score += [np.zeros(gap, bool), (r >= 0) & (r < (e - s) + tail)]
        self.rec, self.rel, self.score = np.concatenate(rec), np.concatenate(rel), np.concatenate(score)
        self.late = self.score & (self.rel >= late_from)
        self.output = np.array([self.c[:, s:e].sum() for s, e in self.ev])
        self.real = self.traces(None).sum(0)

    def traces(self, perms: np.ndarray | None, shift: np.ndarray | None = None) -> np.ndarray:
        """Electrodes x layout. `perms` (electrodes x events) names, for every electrode, the event whose trace
        stands in for each event; None = the real traces. `shift` (one offset from its start per event, e.g. the
        position of the main peak): the donor's trace is moved so that its offset falls on that of the event it
        stands in for; None = the two events are aligned at their starts."""
        out = np.zeros((self.c.shape[0], self.rec.size))
        live = self.rec >= 0
        starts = self.ev[:, 0]
        own = self.rec[live]
        for j in range(self.c.shape[0]):
            donor = own if perms is None else perms[j][own]
            src = starts[donor] + self.rel[live] + (0 if shift is None else shift[donor] - shift[own])
            ok = (src >= 0) & (src < self.c.shape[1])
            v = np.zeros(src.size)
            v[ok] = self.c[j, src[ok]]
            out[j, live] = v
        return out

    def permutations(self, rng, block: bool = False) -> np.ndarray | None:
        """One independent matching per electrode; with block=True one matching shared by all electrodes
        (the electrodes stay together, only their event is exchanged)."""
        if block:
            p = match_events(self.ev, self.output, rng, length_scale=self.length_scale)
            return None if p is None else np.tile(p, (self.c.shape[0], 1))
        ps = [match_events(self.ev, self.output, rng, length_scale=self.length_scale) for _ in range(self.c.shape[0])]
        return None if ps[0] is None else np.array(ps)

    def count(self, x: np.ndarray, sb: float, det: Detector = Detector(), scale: float = 1.0) -> np.ndarray:
        """(all, late) peaks of a pooled layout in the scored part of the segments."""
        pk = det.peaks(x, sb, scale)
        return np.array([self.score[pk].sum(), self.late[pk].sum()], float)

    def expected(self, rng, sigmas: Sequence[float] = SIGMAS, det: Detector = Detector(), sims: int = 200) -> Dict[float, np.ndarray] | None:
        """Peaks in `sims` surrogates for each filter width (the same surrogates for all widths): (sims, 2)."""
        if self.n < 4:
            return None
        out = {sb: np.zeros((sims, 2)) for sb in sigmas}
        for k in range(sims):
            x = self.traces(self.permutations(rng)).sum(0)
            for sb in sigmas:
                out[sb][k] = self.count(x, sb, det)
        return out


def native_self_check(na: Native, rng, sigmas: Sequence[float] = SIGMAS, det: Detector = Detector(), sims: int = 100) -> Dict[float, Tuple[float, float]] | None:
    """One native surrogate is taken as the data and compared with surrogates of itself: (late peaks in it, mean late
    peaks in its surrogates, statement) per filter width; the statement is that of the data rule (outside the central
    95 % of its surrogates and more than 10 % from their mean). The ratio is near 1 where the reference is fair. It is above 1 where
    exchanging events of unequal length loses late activity at every exchange (short, sparse events of variable
    length): there the reference is too low for the real recording as well, and its statement must not be used."""
    perms = na.permutations(rng)
    if perms is None:
        return None
    s = na.traces(perms)
    start = np.array([np.flatnonzero((na.rec == i) & (na.rel == 0))[0] for i in range(na.n)])
    nb = Native(s, np.column_stack([start, start + (na.ev[:, 1] - na.ev[:, 0])]), late_from=na.late_from, length_scale=na.length_scale)
    ref = nb.expected(rng, sigmas, det, sims)
    if ref is None:
        return None
    out = {}
    for sb in sigmas:
        o = float(nb.count(nb.real, sb, det)[1])
        out[sb] = (o, float(ref[sb][:, 1].mean()), statement(o, ref[sb][:, 1]))
    return out


RULES = {"every local maximum": dict(height=None, prominence=None, distance=None), "height only": dict(prominence=None, distance=None),
         "prominence only": dict(height=None, distance=None), "height, prominence and distance": dict()}


def rule_steps(na: Native, sb: float, rng, det: Detector = Detector(), sims: int = 50) -> Dict[str, Dict[str, float]]:
    """Real traces against native surrogates when the rules of the detector are switched on one by one
    (decomposition of the round-8 review): where does the difference between the two arise? Late peaks only."""
    def counts(x):
        y = gaussian_filter1d(x, sb)
        out = {}
        for name, off in RULES.items():
            kw = {"height": det.height, "prominence": det.prominence, "distance": det.distance, **off}
            pk = find_peaks(y, **{k: v for k, v in kw.items() if v is not None})[0]
            out[name] = float(na.late[pk].sum())
        return out
    real = counts(na.real)
    sur = {k: [] for k in RULES}
    for _ in range(sims):
        p = na.permutations(rng)
        if p is None:
            return {}
        for k, v in counts(na.traces(p).sum(0)).items():
            sur[k].append(v)
    return {k: {"real": real[k], "surrogate": float(np.mean(sur[k]))} for k in RULES}


# ------------------------------------------------------------------------------------------------ observation control
def thinning(pooled: np.ndarray, ev: np.ndarray, sb: float, rng, det: Detector = Detector(), qs: Sequence[float] = (0.75, 0.5, 0.25), reps: int = 5) -> List[dict]:
    """Peaks inside the same events with the same thresholds: all spikes; a share q kept at random (mean of
    `reps`); and the smoothed count multiplied by q (what random deletion gives on average at every instant)."""
    x = np.asarray(pooled)
    rows = [{"q": 1.0, "random": float(observed(x, ev, sb, det).sum()), "deterministic": float(observed(x, ev, sb, det).sum())}]
    for q in qs:
        rnd = np.mean([observed(rng.binomial(x.astype(np.int64), q), ev, sb, det).sum() for _ in range(reps)])
        rows.append({"q": float(q), "random": float(rnd), "deterministic": float(observed(x, ev, sb, det, scale=1.0 / q).sum())})
    return rows


# ------------------------------------------------------------------------------------------------ read-out on the other electrodes
def _contrast(a_s: np.ndarray, b_s: np.ndarray, pk: np.ndarray, rec: np.ndarray, level: float, late: np.ndarray | None = None):
    """Mean of the read-out at the chosen peaks minus its mean at the troughs between consecutive peaks of the
    same event, divided by the mean read-out inside the events; and the number of peak-trough pairs.
    With `late` (a mask over the layout) `pk` holds ALL peaks, and a pair is a late peak with the trough since the
    peak before it: the read-out at that late peak minus the read-out at the trough."""
    hi, lo = [], []
    for k in range(len(pk) - 1):
        if rec[pk[k]] == rec[pk[k + 1]] and rec[pk[k]] >= 0 and pk[k + 1] - pk[k] >= 2:
            t = pk[k] + 1 + int(np.argmin(a_s[pk[k] + 1:pk[k + 1]]))
            if late is None:
                hi += [b_s[pk[k]], b_s[pk[k + 1]]]
                lo += [b_s[t], b_s[t]]
            elif late[pk[k + 1]]:
                hi += [b_s[pk[k + 1]], b_s[pk[k + 1]]]
                lo += [b_s[t], b_s[t]]
    if not hi or level <= 0:
        return float("nan"), 0
    return float((np.mean(hi) - np.mean(lo)) / level), len(hi) // 2


def readout(na: Native, nb: Native, sb: float, rng, det: Detector = Detector(), sims: int = 50, first_pair: bool = False) -> Dict[str, float]:
    """Late peaks and the troughs between them are chosen on the electrodes of `na`; the electrodes of `nb` are
    read at those instants. Reference: the read-out electrodes, kept together, taken from another event."""
    a_s = gaussian_filter1d(na.real, sb)
    pk = det.of_smooth(a_s)
    pk, late = (pk[na.score[pk]], na.late) if first_pair else (pk[na.late[pk]], None)
    level = float(gaussian_filter1d(nb.real, sb)[na.score].mean()) if na.score.any() else 0.0
    real, pairs = _contrast(a_s, gaussian_filter1d(nb.real, sb), pk, na.rec, level, late)
    out = {"contrast": real, "pairs": pairs, "other event": float("nan"), "other lo": float("nan"), "other hi": float("nan")}
    if pairs == 0 or na.n < 4:
        return out
    null = []
    for _ in range(sims):
        p = nb.permutations(rng, block=True)
        null.append(_contrast(a_s, gaussian_filter1d(nb.traces(p).sum(0), sb), pk, na.rec, level, late)[0])
    out.update({"other event": float(np.mean(null)), "other lo": float(np.quantile(null, 0.025)), "other hi": float(np.quantile(null, 0.975))})
    return out


def hump_means(n: Native) -> np.ndarray:
    """The pooled count of the electrodes of `n`, event by event, replaced by its one-hump fit (in the layout)."""
    m = np.zeros(n.rec.size)
    for i in range(n.n):
        idx = np.flatnonzero(n.rec == i)
        m[idx] = one_hump(n.real[idx])
    return m


def readout_baseline(na: Native, nb: Native, sb: float, rng, phi_b: float = 1.0, det: Detector = Detector(), sims: int = 100, first_pair: bool = False) -> Dict[str, float]:
    """What the read-out would be if the read-out electrodes had, in every event, only their own single rise and
    fall with independent fluctuation around it: the peaks and troughs stay where the other electrodes put them.
    Unlike 'another event', this baseline does not contain a wave that comes at the same latency in every event."""
    a_s = gaussian_filter1d(na.real, sb)
    pk = det.of_smooth(a_s)
    pk, late = (pk[na.score[pk]], na.late) if first_pair else (pk[na.late[pk]], None)
    b_s = gaussian_filter1d(nb.real, sb)
    level = float(b_s[na.score].mean()) if na.score.any() else 0.0
    real, pairs = _contrast(a_s, b_s, pk, na.rec, level, late)
    out = {"level": level, "difference": real * level if pairs else float("nan"), "hump": float("nan"), "hump lo": float("nan"), "hump hi": float("nan"), "other event (peak-aligned)": float("nan")}
    if pairs == 0:
        return out
    mean = hump_means(nb)
    phi_b = float(np.clip(phi_b, 0.2, 4.0))
    null = [_contrast(a_s, gaussian_filter1d(draw(rng, mean, phi_b), sb), pk, na.rec, level, late)[0] for _ in range(sims)]
    out.update({"hump": float(np.mean(null)), "hump lo": float(np.quantile(null, 0.025)), "hump hi": float(np.quantile(null, 0.975))})
    if na.n >= 4:                                                    # another event, the two aligned at their main peaks on the locating electrodes
        slow = gaussian_filter1d(na.real, 2.0)
        off = np.zeros(na.n, dtype=np.int64)
        for i in range(na.n):
            idx = np.flatnonzero((na.rec == i) & na.score)
            if idx.size:
                off[i] = na.rel[idx][int(np.argmax(slow[idx]))]
        al = []
        for _ in range(max(sims // 2, 20)):
            q = nb.permutations(rng, block=True)
            if q is None:
                break
            al.append(_contrast(a_s, gaussian_filter1d(nb.traces(q, shift=off).sum(0), sb), pk, na.rec, level, late)[0])
        if al:
            out["other event (peak-aligned)"] = float(np.mean(al))
    return out


def readout_label(same: float, pairs: float, other: float, hump: float, hump_hi: float, margin: float = 0.10, min_pairs: int = 10, share: float = 0.5,
                  other_peak: float = float("nan")) -> str:
    """'no shared rise': the read-out at the peaks chosen elsewhere is within its one-hump baseline.
    'stable template': it is above the baseline, and so is the read-out taken from another event (at least `share`
    of the excess) - with the two events aligned at their starts (`other`) or at their main peaks (`other_peak`):
    the rise comes at the same latency in every event on one of the two clocks. 'event-specific': above the baseline
    in the same event only. 'not scorable': fewer than `min_pairs` peak-trough pairs."""
    if not np.isfinite(same) or not np.isfinite(hump) or pairs < min_pairs:
        return "not scorable"
    if not (same > hump_hi and same - hump > margin):
        return "no shared rise"
    for o in (other, other_peak):
        if np.isfinite(o) and o > hump_hi and (o - hump) >= share * (same - hump):
            return "stable template"
    return "event-specific"


# ------------------------------------------------------------------------------------------------ statements
def statement(o: float, ref: np.ndarray, margin: float = 0.10, e_min: float = 10.0) -> str:
    """'more' / 'fewer' than the reference when O lies outside the central 95 % of the reference draws AND differs
    from their mean by more than `margin`; 'as expected' otherwise; 'not scorable' when both O and the mean of
    the reference are below `e_min` peaks."""
    ref = np.asarray(ref, float)
    e = float(ref.mean()) if ref.size else float("nan")
    if not np.isfinite(e) or (e < e_min and o < e_min):
        return "not scorable"
    lo, hi = np.quantile(ref, [0.025, 0.975])
    if o > hi and o > (1.0 + margin) * e:
        return "more"
    if o < lo and o < (1.0 - margin) * e:
        return "fewer"
    return "as expected"


# ------------------------------------------------------------------------------------------------ one recording
def calibrate_half(c_a: np.ndarray, c_b: np.ndarray | None, rng, sigmas: Sequence[float] = SIGMAS, det: Detector = Detector(), sims: int = 200,
                   min_events: int = 10, with_native: bool = True, with_readout: bool = True, with_thinned: bool = True, ev: np.ndarray | None = None,
                   late_from: int = LATE, margin: float = 0.10, self_check=None, extra_rng=None) -> List[dict]:
    """Rows, one per filter width, for the electrodes `c_a` (they cut the events and their pooled count is
    searched for peaks); `c_b` are electrodes that take no part in either and are only read. `self_check`: a random
    generator of its own for `native_self_check` (None = not run). `extra_rng`: a generator of its own for the
    additions of round 10 (one-hump baseline and label of the read-out; band of the thinned reference in the unit of
    the observation); None = not computed."""
    c_a = np.asarray(c_a, float)
    pooled = c_a.sum(0)
    ev = outer_events(c_a) if ev is None else np.asarray(ev)
    minutes = pooled.size * det.bin_s / 60.0
    base = {"electrodes": int(c_a.shape[0]), "events": int(len(ev)), "starts per min": len(ev) / minutes if minutes else np.nan}
    if len(ev) < min_events:
        return [{**base, "sigma_ms": int(round(1000 * sb * det.bin_s)), "status": "too few events"} for sb in sigmas]
    d = dispersions(c_a, ev, sigmas)
    layout, lay_late = hump_layout(pooled, ev, late_from=late_from)
    na = Native(c_a, ev, late_from=late_from)
    nat = na.expected(rng, sigmas, det, sims) if with_native else None
    nb = Native(c_b, ev, late_from=late_from) if (c_b is not None and with_readout) else None
    dur = (ev[:, 1] - ev[:, 0]) * det.bin_s
    rows = []
    for sb in sigmas:
        o_all, o_late = observed(pooled, ev, sb, det).sum(), observed(pooled, ev, sb, det, late_from=late_from).sum()
        par = expected_parametric(layout, lay_late, d["private"][sb], sb, rng, det, sims)
        row = {**base, "sigma_ms": int(round(1000 * sb * det.bin_s)), "status": "ok", "event length (s)": float(np.median(dur)), "long events": int((dur >= 0.6).sum()),
               "active time (s)": float(dur.sum()),
               "count per bin": float(np.median([pooled[s:e].mean() for s, e in ev])), "phi0": d["phi0"], "phi matched": d["matched"][sb], "phi private": d["private"][sb],
               "O": float(o_all), "O late": float(o_late)}
        for j, name in enumerate(("", " late")):
            row.update({f"E{name}": float(par[:, j].mean()), f"E{name} lo": float(np.quantile(par[:, j], 0.025)), f"E{name} hi": float(np.quantile(par[:, j], 0.975))})
        row["one hump: late"] = statement(o_late, par[:, 1], margin)
        few = max(20, sims // 10)
        row["E phi0"] = float(expected_parametric(layout, lay_late, d["phi0"], sb, rng, det, few)[:, 0].mean())
        row["E matched"] = float(expected_parametric(layout, lay_late, d["matched"][sb], sb, rng, det, few)[:, 0].mean())
        if nat is not None:
            seg = na.count(na.real, sb, det)
            for j, name in enumerate(("", " late")):
                row.update({f"O segments{name}": float(seg[j]), f"E native{name}": float(nat[sb][:, j].mean()), f"E native{name} lo": float(np.quantile(nat[sb][:, j], 0.025)),
                            f"E native{name} hi": float(np.quantile(nat[sb][:, j], 0.975))})
            row["native: late"] = statement(seg[1], nat[sb][:, 1], margin)
        if with_thinned:
            th = thinned_reference(pooled, ev, d["private"][sb], sb, rng, det, sims=sims, late_from=late_from)
            row.update(th)
            row["thinned: late"] = "not scorable" if (th["E thin late"] < 10 and th["O thin late"] < 10) else (
                "more" if th["O thin late"] > max(th["E thin late hi"], (1 + margin) * th["E thin late"]) else ("fewer" if th["O thin late"] < min(th["E thin late lo"], (1 - margin) * th["E thin late"]) else "as expected"))
        if nb is not None:
            row.update({f"readout {k}": v for k, v in readout(na, nb, sb, rng, det, max(50, sims // 4)).items()})
        rows.append(row)
    if extra_rng is not None:
        db = dispersions(np.asarray(c_b, float), ev, sigmas)["private"] if nb is not None else {}
        for row, sb in zip(rows, sigmas):
            if with_thinned:
                row.update(thinned_band(pooled, ev, d["private"][sb], sb, extra_rng, det, late_from=late_from))
                o, e, lo, hi = row["O thin late"], row["E thin late (unit)"], row["E thin late lo (unit)"], row["E thin late hi (unit)"]
                row["thinned (unit): late"] = "not scorable" if (e < 10 and o < 10) else ("more" if o > max(hi, (1 + margin) * e) else ("fewer" if o < min(lo, (1 - margin) * e) else "as expected"))
            if nb is not None and "readout contrast" in row:
                phi_b = db.get(sb, 1.0)
                bl = readout_baseline(na, nb, sb, extra_rng, phi_b if np.isfinite(phi_b) and phi_b > 0 else 1.0, det)
                row.update({f"readout {k}": v for k, v in bl.items()})
                row["readout label"] = readout_label(row["readout contrast"], row["readout pairs"], row["readout other event"], bl["hump"], bl["hump hi"], margin, other_peak=bl["other event (peak-aligned)"])
    if self_check is not None and nat is not None:
        chk = native_self_check(na, self_check, sigmas, det, max(50, sims // 2))
        for row, sb in zip(rows, sigmas):
            o, e, st = chk[sb] if chk else (np.nan, np.nan, "not scorable")
            row.update({"native self-check O late": o, "native self-check E late": e, "native self-check: late": st})
    return rows
