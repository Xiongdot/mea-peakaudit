#!/usr/bin/env python
"""Supplementary Figs. S1-S6, drawn from the frozen result tables -> figures/out/supp_figS1.pdf ... supp_figS6.pdf,
PNG copies in figures/out/png and a booklet with captions.

    python figures/supplementary_figures_S1_S6.py            # or with figure numbers: ... 1 3
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from netresp import peaknull as pn, waves as wv                 # noqa: E402

R8, R9, OUT, PAPER = ROOT / "results" / "frozen" / "round8", ROOT / "results" / "frozen" / "round9", ROOT / "figures" / "out" / "png", ROOT / "figures" / "out"
RED, GREY, BLUE, INK, GOLD, GREEN = "#b5482f", "#6f7f86", "#2f6f8f", "#222222", "#c9a227", "#4f8a5b"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})
GC = {"mouse 1, control": (GREY, "o"), "mouse 1, bicuculline": (RED, "o"), "mouse 2, control": (GREY, "s"), "mouse 2, bicuculline": (RED, "s"), "hPSC, baseline (all wells)": (BLUE, "^"),
      "hPSC, after gabazine": (GOLD, "^"), "rat, baseline (all wells)": (BLUE, "D"), "rat, after gabazine": (GOLD, "D")}


def _panel(ax_r, ax_s, ax_m, rec, half, t0, span, rng, title):
    det = pn.Detector()
    c = wv.binned(rec, half, det.bin_s).astype(float)
    pooled = c.sum(0)
    ev = pn.outer_events(c)
    a, b = int(t0 / det.bin_s), int((t0 + span) / det.bin_s)
    tt = np.arange(a, b) * det.bin_s - t0
    for k, e in enumerate(half):
        tr = rec.trains[e] - rec.t0
        tr = tr[(tr >= t0) & (tr < t0 + span)] - t0
        ax_r.plot(tr, np.full(tr.size, k), "|", color=INK, ms=4, mew=0.5)
    ax_r.set_yticks([])
    ax_r.set_xlim(0, span)
    ax_r.set_title(title)
    sm = gaussian_filter1d(pooled, 2)
    pk = det.of_smooth(sm)
    model = np.zeros(pooled.size)
    for s, e in ev:
        if e > a and s < b:
            model[s:e] = pn.draw(rng, pn.one_hump(pooled[s:e]), 0.6)
    sm_m = gaussian_filter1d(model, 2)
    pk_m = det.of_smooth(sm_m)
    for axx, y, p, col in ((ax_s, sm, pk, RED), (ax_m, sm_m, pk_m, BLUE)):
        for s, e in ev:
            if e > a and s < b:
                axx.axvspan(max(s, a) * det.bin_s - t0, min(e, b) * det.bin_s - t0, color=GOLD, alpha=0.18, lw=0)
                if s >= a:
                    axx.plot([s * det.bin_s - t0], [0], marker="^", color=INK, ms=5, clip_on=False)
        axx.plot(tt, y[a:b], color=INK, lw=0.7)
        q = p[(p >= a) & (p < b)]
        axx.plot(q * det.bin_s - t0, y[q], "v", color=col, ms=4)
        axx.set_xlim(0, span)
        axx.set_ylim(0, max(sm[a:b].max(), sm_m[a:b].max()) * 1.15)
    ax_s.set_ylabel("spikes per\n10 ms")
    ax_m.set_ylabel("spikes per\n10 ms")
    ax_m.set_xlabel("time (s)")
    n_ev = int(((ev[:, 0] >= a) & (ev[:, 0] < b)).sum())
    return n_ev, int(((pk >= a) & (pk < b)).sum()), int(((pk_m >= a) & (pk_m < b)).sum())


def fig1():
    from netresp.io import figshare
    rng = np.random.default_rng(3)
    recs = {r.unit: r for r in figshare.load()}
    fig = plt.figure(figsize=(11.4, 7.2))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1.1, 1.1], width_ratios=[1, 1, 0.78], hspace=0.5, wspace=0.28)
    info = []
    for col, (unit, lab) in enumerate((("18|C3", "a  control well"), ("18|A3", "b  bicuculline well, same plate"))):
        rec = recs[unit]
        half = wv.halves(wv.active(rec))[0]
        ev = pn.outer_events(wv.binned(rec, half, 0.01).astype(float))
        t0 = ev[len(ev) // 3, 0] * 0.01 - 1.0
        info.append(_panel(fig.add_subplot(gs[0, col]), fig.add_subplot(gs[1, col]), fig.add_subplot(gs[2, col]), rec, half, t0, 14.0, rng, lab))
    fig.text(0.125, 0.625, "reported peaks (red), events shaded, starts marked", fontsize=7.5, color=RED)
    fig.text(0.125, 0.335, "one rise and fall per event + independent noise: peaks the same detector reports (blue)", fontsize=7.5, color=BLUE)
    ax = fig.add_subplot(gs[0:2, 2])
    r = pd.read_csv(R8 / "p_ratio_by_filter.csv")
    q = r[(r.culture == 2) & (r["sigma (ms)"] == 20)].iloc[0]
    lo, hi = min(q["computed, one hump"], q["computed, matched"], q["computed, private"]), max(q["computed, one hump"], q["computed, matched"], q["computed, private"])
    ax.bar([0, 1], [q["outer events"], q["reported"]], color=[GOLD, RED], width=0.6)
    ax.bar([2], [hi - lo], bottom=[lo], color=BLUE, width=0.6)
    ax.plot([1.6, 2.4], [1, 1], color=INK, lw=0)
    for x, v, s in ((0, q["outer events"], f"x{q['outer events']:.2f}"), (1, q["reported"], f"x{q['reported']:.1f}"), (2, hi, f"x{lo:.1f}-{hi:.1f}")):
        ax.text(x, v + 0.12, s, ha="center", fontsize=9)
    ax.axhline(1, color=INK, lw=0.6)
    ax.set_xticks([0, 1, 2], ["network\nevents", "peaks\nreported", "peaks\nexpected*"])
    ax.text(0.99, 0.74, "* with one rise and fall\n   per event", transform=ax.transAxes, ha="right", fontsize=7.5, color=BLUE)
    ax.set_ylabel("bicuculline wells / control wells")
    ax.set_title("c  one plate, three read-outs")
    ax2 = fig.add_subplot(gs[2, 2])
    for (a, b), lab in zip(((2.9, 19.1), (1.1, 3.2), (9.7, 19.8)), ("family 1", "family 2", "family 3")):
        ax2.plot([0, 1], [a, b], "o-", color=GREY, ms=4)
    ax2.set_yscale("log")
    ax2.set_xticks([0, 1], ["before", "bicuculline"])
    ax2.set_xlim(-0.3, 1.3)
    ax2.set_ylabel("network events per min")
    ax2.set_title("d  another laboratory: starts do rise")
    return fig, ("Figure 1. One plate, three read-outs. (a, b) Fourteen seconds of a control well and of a bicuculline well of the second Figshare culture: spikes of six electrodes, their pooled count smoothed with a "
                 "Gaussian of SD 20 ms, network events (shaded; triangles = starts) and the peaks a detector reports inside them (height 1.5, prominence 1.0 spikes per bin, at least 80 ms apart). Bottom row: every event "
                 "replaced by its best single rise and fall with independent noise; the same detector still reports peaks. (c) Bicuculline wells over control wells (ratio of medians, 10 and 14 wells): network events, "
                 "peaks per minute reported, and peaks per minute expected with one rise and fall per event (range of three ways of measuring the noise; round 8). (d) High-density recordings of another laboratory "
                 "(Lonardoni et al., three source families, corrected time base): the rate of network events itself rises.")


def fig2():
    fig, ax = plt.subplots(2, 2, figsize=(11.2, 7.4))
    lk = pd.read_csv(R8 / "p_lookup.csv")
    cols = {1: GOLD, 2: RED, 4: BLUE, 8: GREY}
    for sb, d in lk[lk.phi == 1.0].groupby("sigma_bins"):
        ax[0, 0].plot(d.mu, d.b, "o-", color=cols[sb], ms=3.5, label=f"filter SD {10 * sb} ms")
        ax[0, 0].axhline(np.sqrt(1.5) / (2 * np.pi * sb * 0.01), color=cols[sb], lw=0.7, ls=":")
    ax[0, 0].set_xscale("log")
    ax[0, 0].set_xlabel("mean spikes per 10-ms bin on the plateau")
    ax[0, 0].set_ylabel("peaks reported per second of plateau")
    ax[0, 0].set_title("a  a plateau of Poisson counts, no wave in it\n    (dotted: every local maximum of smoothed noise)")
    ax[0, 0].legend(frameon=False, fontsize=7.5)
    t = pd.read_csv(R9 / "t_thinning_wells.csv")
    d = t[(t.sigma_ms == 20) & (t.q == 0.5)]
    gcol = {"DIV17 control": GREY, "DIV17 BIC": RED, "DIV18 control": BLUE, "DIV18 BIC": GOLD}
    names = {"DIV17 control": "culture 1\ncontrol", "DIV17 BIC": "culture 1\nbicuculline", "DIV18 control": "culture 2\ncontrol", "DIV18 BIC": "culture 2\nbicuculline"}
    for k, (g, v) in enumerate(d.groupby("group", sort=False)):
        x = k * 4 + np.arange(3)
        for _, r in v.iterrows():
            ax[0, 1].plot(x, [r.full, r.scaled, r["random"]], color=gcol[g], lw=0.6, alpha=0.4)
        ax[0, 1].plot(x, [v.full.median(), v.scaled.median(), v["random"].median()], "o-", color=gcol[g], lw=2, ms=5)
        ax[0, 1].text(k * 4 + 1, -0.17, names[g], ha="center", va="top", fontsize=8, transform=ax[0, 1].get_xaxis_transform())
        ax[0, 1].text(k * 4 + 1, 1.0, f"{int((v['random'] > v.full).sum())}/{len(v)} wells:\nmore after deletion", ha="center", va="top", fontsize=7, transform=ax[0, 1].get_xaxis_transform())
    ax[0, 1].set_xticks([k * 4 + j for k in range(4) for j in range(3)], ["all", "x0.5", "half"] * 4, fontsize=7)
    ax[0, 1].set_ylabel("peaks per 900 s inside fixed events")
    ax[0, 1].set_title("b  all spikes / count x 0.5 / half the spikes deleted at random")
    n = pd.read_csv(R9 / "t_thinning_null.csv")
    full, half = n[n.q == 1.0].set_index("unit"), n[n.q == 0.5].set_index("unit")
    x, y = np.log(full["O"] / full["E private"]), np.log(half["O"] / full["O"])
    for g, v in full.groupby("group", sort=False):
        ax[1, 0].scatter(np.exp(x[v.index]), np.exp(y[v.index]), s=18, color=gcol[g], lw=0, label=names[g].replace("\n", " "))
    ax[1, 0].axhline(1, color=INK, lw=0.5)
    ax[1, 0].axvline(1, color=INK, lw=0.5)
    ax[1, 0].set_xscale("log")
    ax[1, 0].set_yscale("log")
    ax[1, 0].set_xticks([0.3, 0.5, 1.0, 1.5], ["0.3", "0.5", "1", "1.5"])
    ax[1, 0].set_yticks([0.3, 0.5, 1.0, 2.0], ["0.3", "0.5", "1", "2"])
    ax[1, 0].minorticks_off()
    ax[1, 0].set_xlabel("reported / expected with one rise and fall (all spikes)")
    ax[1, 0].set_ylabel("peaks after deleting half the spikes / peaks before")
    ax[1, 0].set_title(f"c  where the reference is too high, deletion adds peaks\n    (rank correlation {spearmanr(x, y)[0]:+.2f}, 48 wells)")
    ax[1, 0].legend(frameon=False, fontsize=7)
    for g, v in n.groupby("group", sort=False):
        m = v.groupby("q").apply(lambda w: (w["O"] / w["E private"]).median()).sort_index(ascending=False)
        ax[1, 1].plot(range(len(m)), m.values, "o-", color=gcol[g], label=names[g].replace("\n", " "))
    ax[1, 1].axhline(1, color=INK, lw=0.5)
    ax[1, 1].set_xticks([0, 1, 2], ["all spikes", "half kept", "a quarter kept"])
    ax[1, 1].set_ylabel("reported / expected (median of wells)")
    ax[1, 1].set_title("d  after deletion the noise is known: the reference fits,\n    and the one group with shared structure stands out")
    fig.tight_layout()
    return fig, ("Figure 2. What one rise and fall produces, and what happens when spikes are removed. (a) Peaks reported per second on simulated plateaus of independent Poisson counts. (b) Figshare wells, first 900 s, "
                 "events fixed on one half of the electrodes, peaks counted on the other (filter SD 20 ms): all spikes; the smoothed count multiplied by 0.5; half of the spikes deleted at random. The last two have the "
                 "same expected signal at every instant. Thin lines: wells; thick: medians. (c) Per well: how far the reported peak count lies from the one-hump reference, against the change of the peak count when "
                 "half of the spikes are deleted. (d) Reported over expected when the reference is given the dispersion q*phi + 1 - q of the thinned record (q = share kept).")


def _units(t: pd.DataFrame, sg: int):
    ok = t[(t.status == "ok") & (t.sigma_ms == sg)]
    u = ok.groupby(["group", "unit"], sort=False).mean(numeric_only=True).reset_index()
    for name, col in (("hump", "one hump: late"), ("thin", "thinned: late"), ("native", "native: late")):
        s = ok.groupby(["group", "unit"], sort=False)[col].agg(lambda v: v.iloc[0] if v.nunique() == 1 else "halves disagree").reset_index().rename(columns={col: name})
        u = u.merge(s, on=["group", "unit"])
    return u


def fig3():
    t = pd.read_csv(R9 / "k_calibration.csv")
    u = _units(t, 20)
    fig, ax = plt.subplots(2, 3, figsize=(12.4, 7.4))
    for j, (o, e, lab) in enumerate((("O late", "E late", "one rise and fall, independent noise"), ("O segments late", "E native late", "whole electrode traces from other events"))):
        a = ax[0, j]
        for g, d in u.groupby("group", sort=False):
            a.scatter(d[e].clip(lower=0.3), d[o].clip(lower=0.3), s=15, color=GC[g][0], marker=GC[g][1], alpha=0.8, lw=0, label=g if j == 0 else None)
        a.plot([0.3, 3000], [0.3, 3000], color=INK, lw=0.6)
        a.set_xscale("log")
        a.set_yscale("log")
        v = u[(u[o] > 0) & (u[e] > 0)]
        a.set_xlabel(f"expected late peaks: {lab}")
        a.set_ylabel("late peaks reported")
        a.set_title(f"{'ab'[j]}  113 recordings, filter SD 20 ms\n    median |ln(O/E)| = {np.abs(np.log(v[o] / v[e])).median():.2f}")
    ax[0, 0].legend(frameon=False, fontsize=6.5)
    groups = list(GC)
    a = ax[0, 2]
    w = 0.27
    for j, (name, col) in enumerate((("hump", BLUE), ("thin", GOLD), ("native", RED))):
        share = [float((u[u.group == g][name] == "more").mean()) if (u.group == g).any() else 0 for g in groups]
        a.bar(np.arange(len(groups)) + (j - 1) * w, share, w, color=col, label={"hump": "one rise and fall", "thin": "the same after deleting 3/4 of the spikes", "native": "electrode traces from other events"}[name])
    a.set_xticks(range(len(groups)), [g.replace(" (all wells)", "").replace("bicuculline", "BIC").replace("after gabazine", "gabazine") for g in groups], fontsize=6.5, rotation=35, ha="right")
    a.set_ylabel("share of recordings stated 'more than expected'\n(both halves of the electrodes agree)")
    a.set_title("c  who is above which reference (20 ms)")
    a.legend(frameon=False, fontsize=6.5)
    u4 = _units(t, 40)
    a = ax[1, 0]
    steps = ["every local maximum", "height only", "prominence only", "height, prominence and distance"]
    for g in groups:
        d = u4[u4.group == g]
        if d.empty or f"real: {steps[0]}" not in d:
            continue
        y = [d[f"real: {k}"].sum() / max(d[f"surrogate: {k}"].sum(), 1e-9) for k in steps]
        a.plot(range(4), y, marker=GC[g][1], color=GC[g][0], ms=4, lw=1.2 if "mouse 2, bic" in g else 0.7, alpha=1 if "mouse 2, bic" in g else 0.6)
    a.axhline(1, color=INK, lw=0.5)
    a.set_ylim(0.85, 1.3)
    a.set_xticks(range(4), ["every\nmaximum", "height\nonly", "prominence\nonly", "all three\nrules"], fontsize=8)
    a.set_ylabel("late peaks, real traces / surrogates\n(group pooled, filter SD 40 ms)")
    a.set_title("d  the difference arises at the prominence rule")
    a = ax[1, 1]
    d = u[u["readout contrast"].notna()]
    for g, v in d.groupby("group", sort=False):
        a.scatter(v["readout other event"], v["readout contrast"], s=15, color=GC[g][0], marker=GC[g][1], alpha=0.8, lw=0)
    lim = [-0.3, 3.2]
    a.plot(lim, lim, color=INK, lw=0.6)
    a.set_xlim(-0.3, 1.2)
    a.set_ylim(-0.3, 3.2)
    a.set_xlabel("read-out electrodes taken from another event")
    a.set_ylabel("read-out electrodes, same event\n(peak minus trough / mean level)")
    a.set_title("e  what the electrodes that did not choose\n    the peaks do at late peaks and troughs")
    a = ax[1, 2]
    d = d.assign(diff=d["readout contrast"] - d["readout other event"])
    order = ["as expected", "halves disagree", "more"]
    data = [d[d.native == k]["diff"].to_numpy() for k in order]
    a.boxplot(data, widths=0.5, showfliers=False, medianprops={"color": RED})
    for k, v in enumerate(data, 1):
        a.plot(np.full(len(v), k) + np.random.default_rng(k).uniform(-0.15, 0.15, len(v)), v, ".", color=GREY, ms=4)
    a.set_xticks([1, 2, 3], [f"{k}\n(n = {len(v)})" for k, v in zip(order, data)], fontsize=8)
    a.set_ylabel("same event minus other event")
    a.set_ylim(-0.3, 3.2)
    a.set_title("f  the read-out by the statement against\n    the native reference (20 ms)")
    fig.tight_layout()
    return fig, ("Figure 3. After calibration. Late peaks = 300 ms or more after the start of an event. (a, b) Reported against expected late peaks per recording under two references: one rise and fall per event with "
                 "independent noise of the electrodes' private dispersion; and surrogates in which every electrode keeps a whole trace of its own from another, matched event. (c) Share of recordings in which both "
                 "halves of the electrodes are stated 'more than expected' (outside the central 95 % of 200 draws and more than 10 % away from their mean). (d) Real traces over native surrogates when the rules of the "
                 "detector are switched on one by one. (e, f) The half of the electrodes that did not choose the peaks, read at late peaks and at the troughs between them, for the same event and for another event.")


def fig4():
    fig, ax = plt.subplots(2, 2, figsize=(11.4, 7.6))
    t = pd.read_csv(R9 / "x_trujillo_tool.csv")
    gc = {"BIC": RED, "control": GREY, "CNQX+AP5": BLUE, "baclofen": GOLD}
    st = t.groupby(["day", "well", "group", "stage"], sort=False)["starts per min"].mean().unstack("stage")
    a = ax[0, 0]
    for (day, w, g), r in st.iterrows():
        a.plot([0, 1], [r.pre, r.post], "o-", color=gc[g], ms=4, lw=1.6 if g == "BIC" else 0.8, alpha=1 if g in ("BIC", "control") else 0.6)
    for g, c in gc.items():
        a.plot([], [], "o-", color=c, label={"BIC": "bicuculline", "control": "control"}.get(g, g))
    a.set_xticks([0, 1], ["before", "after"])
    a.set_xlim(-0.3, 1.3)
    a.set_ylabel("network events per min")
    a.set_title("a  human organoids (Trujillo et al.): starts rise\n    with bicuculline - and in the control wells")
    a.legend(frameon=False, fontsize=7.5)
    a = ax[0, 1]
    d = t[(t.sigma_ms == 40) & (t.status == "ok")]
    u = d.groupby(["day", "well", "group", "stage"], sort=False).agg(O=("O late", "mean"), E=("E late", "mean")).reset_index()
    u["r"] = u.O / u.E
    p = u.pivot(index=["day", "well", "group"], columns="stage", values="r")
    for (day, w, g), r in p.iterrows():
        if g not in ("BIC", "control") or not np.isfinite(r.get("pre", np.nan)) or not np.isfinite(r.get("post", np.nan)):
            continue
        a.plot([0, 1], [r.pre, r.post], "o-", color=gc[g], ms=4, lw=1.6 if g == "BIC" else 0.8)
        if g == "BIC":
            a.text(1.05, r.post, f"well {w}, {'6' if day == 161217 else '8'} months", fontsize=7, va="center", color=RED)
    a.axhline(1, color=INK, lw=0.5)
    a.set_yscale("log")
    a.set_xticks([0, 1], ["before", "after"])
    a.set_xlim(-0.3, 1.9)
    a.set_yticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    a.minorticks_off()
    a.set_ylabel("late peaks reported / expected with\none rise and fall (filter SD 40 ms)")
    a.set_title("b  the nested second peak: flagged before, gone\n    (well 12, 6 months) or reduced after bicuculline")
    a = ax[1, 0]
    s = pd.read_csv(R9 / "s_late_rise.csv")
    v = s.groupby(["preparation", "group", "unit", "stage"], sort=False).mean(numeric_only=True).reset_index()
    v["net"] = v["late rise / first peak"] - v["other event"]
    sets = (("human organoids (Trujillo)", "BIC, 6 months", RED, "human organoids, BIC, 6 months"), ("human organoids (Trujillo)", "BIC, 8 months", "#d98b78", "human organoids, BIC, 8 months"),
            ("human organoids (Trujillo)", "control, 8 months", GREY, "human organoids, control, 8 months"), ("mouse organoids (DANDI 001603)", "gabazine", BLUE, "mouse organoids, gabazine"),
            ("hPSC cultures (Tampere)", "gabazine", GOLD, "hPSC cultures, gabazine"), ("rat cultures (Tampere)", "gabazine", GREEN, "rat cultures, gabazine"))
    for prep, grp, col, lab in sets:
        q = v[(v.preparation == prep) & (v.group == grp)]
        m = q.groupby("stage")[["still active (10 %)", "net"]].median()
        if {"pre", "post"} <= set(m.index):
            a.annotate("", xy=(m.loc["post", "still active (10 %)"], m.loc["post", "net"]), xytext=(m.loc["pre", "still active (10 %)"], m.loc["pre", "net"]), arrowprops={"arrowstyle": "->", "color": col, "lw": 1.6})
            a.plot([m.loc["pre", "still active (10 %)"]], [m.loc["pre", "net"]], "o", color=col, ms=5, label=lab)
    fg = v[v.preparation.str.startswith("mouse cultures")].groupby("group")[["still active (10 %)", "net"]].median()
    for g, r in fg.iterrows():
        a.plot([r["still active (10 %)"]], [r["net"]], "s", color=RED if "culture 2, bic" in g else INK, ms=5, mfc="none")
    a.plot([], [], "s", color=INK, mfc="none", label="mouse cultures (one stage); red: culture 2, bicuculline")
    a.axhline(0, color=INK, lw=0.5)
    a.set_xlabel("share of events still active 200-280 ms after the main peak")
    a.set_ylabel("late rise on the other electrodes,\nsame event minus other event (share of the main peak)")
    a.set_title("c  is there a chance of another wave, and is it taken?\n    (medians; arrows: before -> after)")
    a.set_xlim(0.2, 1.03)
    a.legend(frameon=False, fontsize=6.2, loc="upper left")
    a = ax[1, 1]
    g = pd.read_csv(R9 / "x_gladkov_tool.csv")
    sp = pd.read_csv(R9 / "x_gladkov_spectral.csv").groupby("culture")["power at it / larger shoulder, median"].mean()
    ok = g[g.status == "ok"].groupby(["culture", "sigma_ms"]).agg(O=("O late", "mean"), E=("E late", "mean")).reset_index()
    for c, d in ok.groupby("culture"):
        strong = sp.get(int(c), 0) > 3
        a.plot(range(len(d)), d.O / d.E, "o-", color=RED if strong else GREY, ms=4, label=None)
        a.text(len(d) - 0.9, (d.O / d.E).iloc[-1], f"culture {c}", fontsize=7, va="center", color=RED if strong else GREY)
    a.plot([], [], "o-", color=RED, label="narrow band at 8-12 Hz on the other electrodes")
    a.plot([], [], "o-", color=GREY, label="no narrow band")
    a.axhline(1, color=INK, lw=0.5)
    a.set_yscale("log")
    a.set_xticks(range(4), ["10 ms\n(82 %)", "20 ms\n(45 %)", "40 ms\n(4 %)", "80 ms\n(0 %)"])
    a.set_xlim(-0.3, 4.2)
    a.set_xlabel("filter SD (share of a 10-Hz modulation that the filter keeps)")
    a.set_ylabel("late peaks reported / expected with\none rise and fall")
    a.set_title("d  hippocampal superbursts (Gladkov et al.): structure at every\n    width - the ratio does not say which structure")
    a.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    return fig, ("Figure 4. Material the method was not developed on. (a, b) Human cortical organoids, two recording days of the same plate, about four minutes before and after the drugs; sixteen electrodes, eight per "
                 "half. (a) Network events per minute. (b) Late peaks over the one-hump reference; recordings with fewer than four events are not scored. (c) For every event: is activity left 200-280 ms after the main "
                 "peak, and do the other electrodes rise from the valley (140-280 ms) to the late peak (300-500 ms) more than they do when taken from another event. Medians over units before and after; open squares: "
                 "the four groups of mouse culture wells. (d) Six hippocampal cultures with long superbursts; the tool's ratio at four filter widths; red = cultures in which the other half of the electrodes shows a "
                 "narrow spectral peak at 8-12 Hz (culture 9 has too few events to be scored).")


def _agree(d, col, by):
    return d.groupby(by, sort=False)[col].agg(lambda v: v.iloc[0] if v.nunique() == 1 else "halves disagree")


def _cp(k, n):
    from scipy.stats import beta
    return (0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)), (1.0 if k == n else beta.ppf(0.975, k + 1, n - k))


def fig5():
    refs = (("one hump", "one hump: late", "O late", "E late", BLUE), ("thinned", "thinned: late", "O thin late", "E thin late", GOLD), ("native", "native: late", "O segments late", "E native late", RED))
    quiet = ("mouse 1, control", "mouse 2, control", "hPSC, baseline (all wells)", "hPSC, after gabazine")
    fig, ax = plt.subplots(2, 2, figsize=(11.4, 7.6))
    base = pd.read_csv(R9 / "k_calibration.csv")
    sets = [("margin\n5 %", base, 0.05), ("margin\n10 %\n(default)", base, 0.10), ("margin\n20 %", base, 0.20)]
    for tag, lab in (("late200", "late from\n200 ms"), ("late400", "late from\n400 ms"), ("thr075", "thresholds\nx 0.75"), ("thr133", "thresholds\nx 1.33")):
        f = R9 / f"k_sens_{tag}.csv"
        if f.exists():
            sets.append((lab, pd.read_csv(f), None))
    a = ax[0, 0]
    for j, (name, col, o, e, colr) in enumerate(refs):
        yb, yq = [], []
        for lab, t, mg in sets:
            d = t[(t.status == "ok") & (t.sigma_ms == 20)].copy()
            if mg is not None:
                st = pd.Series("as expected", index=d.index)
                st[(d[o] > d[e + " hi"]) & (d[o] > (1 + mg) * d[e])] = "more"
                st[(d[e] < 10) & (d[o] < 10)] = "not scorable"
                d[col] = st
            u = _agree(d, col, ["group", "unit"]).reset_index()
            yb.append(((u[col] == "more") & (u.group == "mouse 2, bicuculline")).sum() / 10)
            yq.append(((u[col] == "more") & u.group.isin(quiet)).sum() / 56)
        x = np.arange(len(sets)) + (j - 1) * 0.22
        a.bar(x, yb, 0.2, color=colr, label=name)
        a.plot(x, yq, "k_", ms=9, mew=2)
    a.plot([], [], "k_", ms=9, mew=2, label="mouse controls and hPSC (56 recordings)")
    a.set_xticks(range(len(sets)), [s_[0] for s_ in sets], fontsize=7)
    a.set_ylabel("share of recordings stated 'more' (20 ms)")
    a.set_title("a  bars: bicuculline wells of the second culture (10)\n    under seven settings of the numbers fixed beforehand")
    a.legend(frameon=False, fontsize=7)
    a = ax[0, 1]
    rows = []
    f = R9 / "k_null_synthetic.csv"
    if f.exists():
        t = pd.read_csv(f)
        for sg in (20, 40):
            d = t[(t.status == "ok") & (t.sigma_ms == sg)]
            for name, col, _, _, colr in refs:
                s_ = _agree(d, col, ["group", "unit"])
                s_ = s_[s_ != "not scorable"]
                rows.append((f"{name}\n{sg} ms", int((s_ == "more").sum()), len(s_), colr, "synthetic wells without waves"))
    f = R9 / "k_null_surrogate_as_data.csv"
    if f.exists():
        t = pd.read_csv(f)
        for sg in (20, 40):
            s_ = _agree(t[t.sigma_ms == sg], "native: late", ["group", "unit"])
            s_ = s_[s_ != "not scorable"]
            rows.append((f"native\n{sg} ms\n(real)", int((s_ == "more").sum()), len(s_), INK, "a surrogate of a real recording taken as data"))
    for k, (lab, kk, n, colr, _) in enumerate(rows):
        if n == 0:
            a.text(k, 0.004, "none\nscorable", ha="center", fontsize=6.5, color=colr)
            continue
        lo, hi = _cp(kk, n)
        a.errorbar([k], [kk / n], yerr=[[kk / n - lo], [hi - kk / n]], fmt="o", color=colr, capsize=3)
        a.text(k, hi + 0.004, f"{kk}/{n}", ha="center", fontsize=7)
    a.axhline(0.05, color=INK, lw=0.5, ls="--")
    a.set_ylim(-0.004, 0.15)
    if rows and rows[-1][4].startswith("a surrogate"):
        a.text(len(rows) - 1.5, 0.118, "all of them sparse rat wells at baseline\n(3 of 22 and 2 of 12; elsewhere 0 of 76 and 0 of 64)", ha="center", fontsize=6.3)
    a.set_xticks(range(len(rows)), [r_[0] for r_ in rows], fontsize=6.5)
    a.set_ylabel("stated 'more' where there is nothing to find\n(share, 95 % interval)")
    a.set_title("b  false statements: synthetic wells without waves;\n    black: a native surrogate of a real recording as data")
    a = ax[1, 0]
    f = R9 / "k_power.csv"
    if f.exists():
        t = pd.read_csv(f)
        sizes = [8, 15, 30, 60]
        for plat, ls in ((False, "-"), (True, "--")):
            for name, col, _, _, colr in refs:
                y = []
                for n_ in sizes:
                    g = f"four waves of {n_} spikes{', on a plateau' if plat else ''}"
                    d = t[(t.status == "ok") & (t.sigma_ms == 40) & (t.group == g)]
                    s_ = _agree(d, col, ["unit"]) if len(d) else pd.Series(dtype=str)
                    y.append((s_ == "more").mean() if len(s_) else np.nan)
                a.plot(range(4), y, "o", ls=ls, color=colr, ms=4, label=f"{name}{', on a plateau' if plat else ''}")
        a.set_xticks(range(4), [f"{n_}\n({100 * n_ / 120:.0f} % of the first peak)" for n_ in sizes], fontsize=7.5)
        a.set_xlabel("spikes per inner wave")
        a.set_ylabel("share of 12 wells stated 'more' (40 ms)")
        a.legend(frameon=False, fontsize=6.5)
    a.set_title("c  how small a true wave is still stated")
    a = ax[1, 1]
    for k, (tag, lab) in enumerate((("late200", "late from 200 ms"), ("late400", "late from 400 ms"), ("thr075", "thresholds x 0.75"), ("thr133", "thresholds x 1.33"))):
        f = R9 / f"k_sens_truth_{tag}.csv"
        if not f.exists():
            continue
        t = pd.read_csv(f)
        d = t[(t.status == "ok") & (t.sigma_ms == 40)]
        for j, (name, col, _, _, colr) in enumerate(refs):
            u = _agree(d, col, ["group", "unit"]).reset_index()
            wave = u[u.group.str.contains("waves")]
            none = u[~u.group.str.contains("waves")]
            a.bar(k + (j - 1) * 0.25, (wave[col] == "more").mean() if len(wave) else 0, 0.22, color=colr)
            a.plot([k + (j - 1) * 0.25], [(none[col] == "more").mean() if len(none) else 0], "k_", ms=9, mew=2)
    a.set_xticks(range(4), ["late from\n200 ms", "late from\n400 ms", "thresholds\nx 0.75", "thresholds\nx 1.33"], fontsize=7.5)
    a.set_ylabel("share of synthetic wells stated 'more' (40 ms)")
    a.set_title("d  known truth under the changed settings: bars = wells with\n    true waves (24); black dashes = wells without (16)")
    fig.tight_layout()
    return fig, ("Figure 5 (second part). How much the statements depend on what was fixed beforehand, and how often they err. (a) Recordings stated 'more' at 20 ms under three margins, two definitions of 'late' and two "
                 "scalings of the detector's height and prominence; bars: bicuculline wells of the second Figshare culture; black dashes: control wells of both mouse cultures and hPSC recordings. (b) Statements 'more' on 120 "
                 "synthetic wells without waves and, for the native reference, on one surrogate per real recording taken as the data; dashed line 5 %. (c) True inner waves of four sizes (the first peak of an event has 120 "
                 "spikes), with and without a plateau. (d) The synthetic wells of Table II under the changed settings.")


def fig6():
    fig, ax = plt.subplots(2, 2, figsize=(11.4, 7.6))
    w = pd.read_csv(R9 / "s_second_wave.csv")
    pc = {"human organoids (Trujillo)": GOLD, "mouse cultures (Figshare)": RED, "hPSC cultures (Tampere)": BLUE, "rat cultures (Tampere)": GREEN, "mouse organoids (DANDI 001603)": GREY}
    a = ax[0, 0]
    for prep, d in w.groupby("preparation", sort=False):
        if "order, late peak" not in d:
            continue
        a.scatter(d["order, main peak"], d["order, late peak"], s=16, color=pc.get(prep, INK), alpha=0.8, lw=0, label=prep)
    a.axhline(0, color=INK, lw=0.5)
    a.axvline(0, color=INK, lw=0.5)
    a.plot([-0.6, 1], [-0.6, 1], color=INK, lw=0.5, ls=":")
    a.set_xlabel("order of the electrodes at the main peak\n(learnt on half of the events, tested on the other half)")
    a.set_ylabel("the same at the late peak")
    a.set_title("a  order of the electrodes: reproducible at the main peak\n    (not in hPSC wells), weaker or absent at the late peak")
    a.legend(frameon=False, fontsize=6.8)
    a = ax[0, 1]
    for prep, d in w.groupby("preparation", sort=False):
        if "CV of the latency" not in d:
            continue
        a.scatter(d["CV of the latency"], d["CV of latency / event length"], s=16, color=pc.get(prep, INK), alpha=0.8, lw=0)
    a.plot([0, 1.6], [0, 1.6], color=INK, lw=0.5)
    a.set_xlim(0, 1.6)
    a.set_ylim(0, 1.6)
    a.set_xlabel("spread of the latency of the next peak (CV)")
    a.set_ylabel("spread of latency / event length (CV)")
    a.set_title("b  a fixed latency or one that scales with the event?\n    above the line: the latency in ms is the steadier")
    s = pd.read_csv(R9 / "s_trough_silence.csv")
    d = s[(s.sigma_ms == 20) & s["silent share at troughs"].notna()]
    u = d.groupby(["preparation", "group", "unit", "stage"], sort=False).mean(numeric_only=True).reset_index()
    a = ax[1, 0]
    for prep, v in u.groupby("preparation", sort=False):
        a.scatter(v["silent share at troughs, other event"], v["silent share at troughs"], s=16, color=pc.get(prep, INK), alpha=0.8, lw=0)
    a.plot([0, 1], [0, 1], color=INK, lw=0.5)
    a.set_xlabel("other event: share of read-out electrodes without a spike")
    a.set_ylabel("same event, at the troughs chosen on the other half")
    a.set_title("c  the trough on the electrodes that did not choose it\n    (above the line: they are silent in this event more than in another)")
    a = ax[1, 1]
    for prep, v in u.groupby("preparation", sort=False):
        a.scatter(v["silent share at troughs, same spikes spread independently"], v["silent share at troughs"], s=16, color=pc.get(prep, INK), alpha=0.8, lw=0)
    a.plot([0, 1], [0, 1], color=INK, lw=0.5)
    a.set_xlabel("expected if the spikes found there fell on the electrodes independently")
    a.set_ylabel("same event, at the troughs")
    a.set_title("d  a common silence, or only a lower rate?\n    (above the line: more electrodes silent than the spike count gives)")
    fig.tight_layout()
    return fig, ("Figure 6 (second part; extensions 2 and 3). (a) Rank correlation over electrodes between the mean spike latencies (within 60 ms of a peak) of every second event and of the other events, at the main peak "
                 "and at the late peak (300-500 ms later; events with a late rise only). One point per recording. (b) For the first peak the detector reports 150 ms or more after the main peak: coefficient of variation "
                 "of its latency against that of the latency divided by the length of the event. (c, d) Troughs between late peaks are chosen on one half of the electrodes (filter SD 20 ms); the share of the other half's "
                 "electrodes without a spike within 20 ms, against the same reading from another event and against what the spikes found at the trough would give if they fell on the electrodes independently.")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    PAPER.mkdir(parents=True, exist_ok=True)
    which = [int(a) for a in sys.argv[1:]] or [1, 2, 3, 4, 5, 6]
    figs = {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5, 6: fig6}
    made = {}
    for i in which:
        fig, cap = figs[i]()
        fig.savefig(OUT / f"supp_figS{i}.png", dpi=150)
        fig.savefig(PAPER / f"supp_figS{i}.pdf")
        made[i] = (fig, cap)
    if which == [1, 2, 3, 4, 5, 6]:
        with PdfPages(ROOT / "figures" / "out" / "supplementary_figures_S1-S6_booklet.pdf") as pdf:
            for i in which:
                fig, cap = made[i]
                page = plt.figure(figsize=(11.69, 8.27))
                axp = page.add_axes([0.03, 0.2, 0.94, 0.77])
                fig.canvas.draw()
                axp.imshow(np.asarray(fig.canvas.buffer_rgba()))
                axp.axis("off")
                page.text(0.04, 0.03, textwrap.fill(cap, 165), fontsize=8.5, va="bottom", ha="left")
                pdf.savefig(page)
                plt.close(page)
        print("wrote figures/out")
    return 0


if __name__ == "__main__":
    sys.exit(main())
