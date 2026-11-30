"""Temporal and spatial dispersion of burst size on one table of events x electrodes (round 6).

In the EPA table two different detectors stand behind the two dispersions: the CV across NETWORK bursts of
their size (temporal), and the CV across electrodes of each electrode's mean spikes per SINGLE-ELECTRODE
burst (spatial). After bicuculline the first falls and the second rises in almost every well. The ladder
below changes one thing at a time, from that vendor-like pair to one table X[j, e] (spikes of electrode e
in network event j) with fixed electrodes, zeros kept, equal numbers of events, boundaries taken from other
electrodes, and equal spike totals, and reports the two dispersions at every rung:

  L0  vendor-like: temporal = CV of network-burst size; spatial = CV across the electrodes that burst in
      that period of their mean spikes per single-electrode burst
  L1  as L0, electrodes that burst in both periods
  L2  common events: spatial = CV across electrodes of the mean spikes in the network events in which the
      electrode fires (participants only), electrodes with enough participations in both periods
  L3  zeros kept: spatial = CV across the whole fixed electrode set of the mean over ALL network events
  L4  as L3 with the same number of events in both periods (random subsets)
  L5  as L3 with event boundaries from one half of the electrodes and the table read on the other half
      (both ways, averaged)
  L6  as L3 after thinning the period with more spikes to the spike total of the other, events re-detected

Also, on the L3 table: how often an electrode takes part (p_e), how much it fires when it does (c_e), and
the prediction of a fixed-share model in which each spike of an event after treatment lands on electrode e
with its baseline share w_e:  p*_e = 1 - mean_j (1 - w_e)^S_j,  c*_e = w_e mean_j(S_j) / p*_e.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from . import events as ev
from .data import Recording

LOCAL = dict(max_isi_s=0.100, min_spikes=5)        # single-electrode burst: EPA settings (Kosnik et al. 2020)
MIN_EVENTS, MIN_LOCAL, MIN_PART = 10, 3, 3


def cv(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.std(ddof=1) / x.mean()) if x.size >= 3 and x.mean() > 0 else np.nan


def local_burst_sizes(tr: np.ndarray, max_isi_s: float = 0.1, min_spikes: int = 5) -> np.ndarray:
    if tr.size < min_spikes:
        return np.empty(0)
    cut = np.flatnonzero(np.diff(tr) > max_isi_s) + 1
    n = np.diff(np.concatenate(([0], cut, [tr.size])))
    return n[n >= min_spikes].astype(float)


def table(rec: Recording, events: pd.DataFrame, electrodes: Sequence[str], t_from: float = 0.0, t_to: float | None = None) -> np.ndarray:
    """X[j, e]: spikes of electrode e inside event j, optionally only between t_from and t_to after its onset."""
    e = events[~events["truncated"]]
    a = e["start"].to_numpy() + t_from
    b = e["end"].to_numpy() if t_to is None else np.minimum(e["end"].to_numpy(), e["start"].to_numpy() + t_to)
    b = np.maximum(b, a)
    X = np.zeros((len(e), len(electrodes)))
    for k, el in enumerate(electrodes):
        tr = rec.trains.get(el, np.empty(0))
        if tr.size:
            X[:, k] = np.searchsorted(tr, b, side="right") - np.searchsorted(tr, a, side="left")
    return X


def dispersions(X: np.ndarray) -> Dict[str, float]:
    if X.shape[0] < MIN_EVENTS:
        return {"n": int(X.shape[0])}
    tot = X.sum(1)
    part = X > 0
    npart = part.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(npart >= MIN_PART, X.sum(0) / npart, np.nan)
    return {"n": int(X.shape[0]), "mean_size": float(tot.mean()), "T": cv(tot), "S_zero": cv(X.mean(0)), "S_part": cv(c), "cv_p": cv(part.mean(0)), "cv_c": cv(c),
            "mean_p": float(part.mean()), "electrodes_per_event": float(part.sum(1).mean())}


def thin(rec: Recording, electrodes: Sequence[str], keep: float, rng) -> Recording:
    tr = {e: (v[rng.random(v.size) < keep] if e in electrodes else v) for e, v in rec.trains.items()}
    return Recording(rec.dataset, rec.unit, rec.stage, rec.condition, tr, rec.t0, rec.t1, dict(rec.meta))


def _local(rec: Recording, electrodes: Sequence[str]) -> Dict[str, np.ndarray]:
    return {e: local_burst_sizes(rec.trains.get(e, np.empty(0)), **LOCAL) for e in electrodes}


def ladder(pre: Recording, post: Recording, electrodes: Sequence[str], rng, n_sub: int = 30) -> Dict[str, float]:
    E = sorted(electrodes)
    out: Dict[str, float] = {"n_electrodes": len(E)}
    if len(E) < 5:
        return out
    ne = {"pre": ev.detect_isi(pre, E), "post": ev.detect_isi(post, E)}
    recs = {"pre": pre, "post": post}
    out["n_pre"], out["n_post"] = int((~ne["pre"]["truncated"]).sum()), int((~ne["post"]["truncated"]).sum())
    if min(out["n_pre"], out["n_post"]) < MIN_EVENTS:
        return out
    X = {k: table(recs[k], ne[k], E) for k in recs}
    D = {k: dispersions(X[k]) for k in recs}
    loc = {k: _local(recs[k], E) for k in recs}
    burst = {k: [e for e in E if loc[k][e].size >= MIN_LOCAL] for k in recs}
    both = [e for e in E if loc["pre"][e].size >= MIN_LOCAL and loc["post"][e].size >= MIN_LOCAL]

    def put(level, t0, t1, s0, s1):
        out[f"{level}_T_pre"], out[f"{level}_T_post"], out[f"{level}_S_pre"], out[f"{level}_S_post"] = t0, t1, s0, s1
        out[f"{level}_dT"] = float(np.log(t1 / t0)) if t0 and t1 and t0 > 0 and t1 > 0 else np.nan
        out[f"{level}_dS"] = float(np.log(s1 / s0)) if s0 and s1 and s0 > 0 and s1 > 0 else np.nan

    T0, T1 = D["pre"]["T"], D["post"]["T"]
    put("L0", T0, T1, cv([loc["pre"][e].mean() for e in burst["pre"]]), cv([loc["post"][e].mean() for e in burst["post"]]))
    put("L1", T0, T1, cv([loc["pre"][e].mean() for e in both]), cv([loc["post"][e].mean() for e in both]))
    out["n_bursting_pre"], out["n_bursting_post"], out["n_bursting_both"] = len(burst["pre"]), len(burst["post"]), len(both)
    # L2: participants only, electrodes with enough participations in both periods
    part = {k: (X[k] > 0).sum(0) for k in recs}
    okp = (part["pre"] >= MIN_PART) & (part["post"] >= MIN_PART)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = {k: X[k].sum(0) / part[k] for k in recs}
    put("L2", T0, T1, cv(c["pre"][okp]), cv(c["post"][okp]))
    out["n_participating_both"] = int(okp.sum())
    put("L3", T0, T1, D["pre"]["S_zero"], D["post"]["S_zero"])
    for k in recs:
        for q in ("mean_size", "cv_p", "cv_c", "mean_p", "electrodes_per_event"):
            out[f"{q}_{k}"] = D[k][q]
    # L4: equal numbers of events
    n = min(X["pre"].shape[0], X["post"].shape[0])
    acc = {k: [] for k in ("T0", "T1", "S0", "S1")}
    for _ in range(n_sub):
        a, b = X["pre"][rng.choice(X["pre"].shape[0], n, replace=False)], X["post"][rng.choice(X["post"].shape[0], n, replace=False)]
        acc["T0"].append(cv(a.sum(1))), acc["T1"].append(cv(b.sum(1))), acc["S0"].append(cv(a.mean(0))), acc["S1"].append(cv(b.mean(0)))
    put("L4", *(float(np.nanmedian(acc[k])) for k in ("T0", "T1", "S0", "S1")))
    # L5: boundaries from one half, table on the other half
    vals = []
    for A, B in ((E[0::2], E[1::2]), (E[1::2], E[0::2])):
        p = ev.IsiParams(min_spikes=5)
        ea, eb = ev.detect_isi(pre, A, p), ev.detect_isi(post, A, p)
        if (~ea["truncated"]).sum() >= MIN_EVENTS and (~eb["truncated"]).sum() >= MIN_EVENTS:
            da, db = dispersions(table(pre, ea, B)), dispersions(table(post, eb, B))
            vals.append((da["T"], db["T"], da["S_zero"], db["S_zero"]))
    if vals:
        put("L5", *np.nanmean(np.array(vals, float), axis=0))
    # L6: equal spike totals, events re-detected
    r0 = sum(pre.trains.get(e, np.empty(0)).size for e in E) / pre.duration
    r1 = sum(post.trains.get(e, np.empty(0)).size for e in E) / post.duration
    if r0 > 0 and r1 > 0:
        a, b = (pre, thin(post, E, r0 / r1, rng)) if r1 > r0 else (thin(pre, E, r1 / r0, rng), post)
        ea, eb = ev.detect_isi(a, E), ev.detect_isi(b, E)
        out["L6_n_pre"], out["L6_n_post"] = int(len(ea)), int(len(eb))
        if (~ea["truncated"]).sum() >= MIN_EVENTS and (~eb["truncated"]).sum() >= MIN_EVENTS:
            da, db = dispersions(table(a, ea, E)), dispersions(table(b, eb, E))
            put("L6", da["T"], db["T"], da["S_zero"], db["S_zero"])
    # parts of an event (L3 definitions): first 50 ms, 50-100 ms, later
    for name, (t_from, t_to) in {"0_50": (0.0, 0.05), "50_100": (0.05, 0.10), "after100": (0.10, None)}.items():
        d0, d1 = dispersions(table(pre, ne["pre"], E, t_from, t_to)), dispersions(table(post, ne["post"], E, t_from, t_to))
        if "T" in d0 and "T" in d1:
            put("W" + name, d0["T"], d1["T"], d0["S_zero"], d1["S_zero"])
            out[f"W{name}_size_pre"], out[f"W{name}_size_post"] = d0["mean_size"], d1["mean_size"]
    # fixed-share model for the events after treatment
    out.update(fixed_share(X["pre"], X["post"]))
    return out


def fixed_share(X0: np.ndarray, X1: np.ndarray) -> Dict[str, float]:
    """Observed against predicted dispersion of participation and of conditional output across electrodes,
    if every spike of an event of the second table fell on electrode e with its share w_e in the first."""
    w = X0.sum(0) / X0.sum()
    S = X1.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        p_star = 1 - np.mean((1 - w[None, :]) ** S[:, None], axis=0)
        c_star = np.where(p_star > 0, w * S.mean() / p_star, np.nan)
    part = X1 > 0
    npart = part.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        c_obs = np.where(npart >= MIN_PART, X1.sum(0) / npart, np.nan)
    ok = np.isfinite(c_obs) & np.isfinite(c_star)
    return {"fs_cv_p_obs": cv(part.mean(0)), "fs_cv_p_pred": cv(p_star), "fs_cv_c_obs": cv(c_obs[ok]), "fs_cv_c_pred": cv(c_star[ok]),
            "fs_cv_m_obs": cv(X1.mean(0)), "fs_cv_m_pred": cv(w), "fs_mean_p_obs": float(part.mean()), "fs_mean_p_pred": float(np.nanmean(p_star)),
            "fs_share_corr": float(np.corrcoef(w, X1.sum(0) / X1.sum())[0, 1]) if X1.sum() > 0 else np.nan}
