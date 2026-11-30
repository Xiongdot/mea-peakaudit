#!/usr/bin/env python
"""Supplementary Figs. S7 and S8, drawn from the frozen result tables -> figures/out/supp_figS7.pdf, supp_figS8.pdf,
PNG copies in figures/out/png and a booklet with captions.

  A  the same wells before and after: fewer starts, more peaks; robustness to the choice of electrodes; the identity;
     a quantity measured without counting peaks predicts the effect of deleting spikes in another stretch of time
  B  how often each way of reading answers correctly (matched challenge); the read-out on the other electrodes tells
     a stable template from an event-specific rise; real backgrounds; the organoid recordings with two clocks

    python -I analysis/157_round10_figures.py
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
from matplotlib.ticker import NullFormatter

ROOT = Path(__file__).resolve().parents[1]
R10, OUT, PAPER = ROOT / "results" / "frozen" / "round10", ROOT / "figures" / "out" / "png", ROOT / "figures" / "out"
RED, GREY, BLUE, INK, GOLD, GREEN = "#b5482f", "#6f7f86", "#2f6f8f", "#222222", "#c9a227", "#4f8a5b"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})


def figA():
    fig, ax = plt.subplots(2, 2, figsize=(11.4, 7.8))
    t = pd.read_csv(R10 / "v_paired_robust.csv")
    t["starts"] = t["starts post"] / t["starts pre"]
    t["peaks"] = t["O 20 ms post"] / t["O 20 ms pre"]
    t["expected"] = t["E 20 ms post"] / t["E 20 ms pre"]
    a = ax[0, 0]
    wells = [(g, u) for g in ("gabazine", "vehicle") for u in sorted(t[t.group == g].unit.unique())]
    for i, (g, u) in enumerate(wells):
        d = t[(t.group == g) & (t.unit == u)]
        rnd, r9 = d[d.choice.str.startswith("random")], d[d.choice.str.startswith("round 9")].iloc[0]
        for j, (col, colr, mk) in enumerate((("starts", BLUE, "v"), ("peaks", RED, "^"), ("expected", GOLD, "o"))):
            x = i + (j - 1) * 0.22
            a.plot([x, x], [rnd[col].min(), rnd[col].max()], color=colr, lw=1.2)
            a.plot([x], [r9[col]], mk, color=colr, ms=6, label={"starts": "network starts per minute", "peaks": "peaks reported per minute", "expected": "peaks expected with one rise and fall per event"}[col] if i == 0 else None)
    a.axhline(1, color=INK, lw=0.5)
    a.axvline(3.5, color=INK, lw=0.4, ls=":")
    a.set_yscale("log")
    a.set_yticks([0.5, 0.7, 1, 1.4, 2], ["0.5", "0.7", "1", "1.4", "2"])
    a.yaxis.set_minor_formatter(NullFormatter())
    a.set_ylim(0.36, 3.8)
    a.set_xticks(range(len(wells)), [f"{u}\n{g}" for g, u in wells], fontsize=7.5)
    a.set_ylabel("after / before, same well (20 ms)")
    a.set_title("a  hPSC wells, same well after / before: fewer starts, more peaks\n    (lines: 24 random choices of twelve electrodes)")
    a.legend(frameon=False, fontsize=7, loc="upper right")
    a = ax[0, 1]
    s = pd.read_csv(R10 / "v_splits.csv")
    s = s[s["peaks counted on"] == "same half"]
    w = s.groupby(["split", "group", "unit"])[["starts", "peaks"]].mean().groupby(["split", "group"]).median()
    ratio = w.xs("BIC", level="group") / w.xs("control", level="group")
    a.plot(ratio.starts.iloc[1:], ratio.peaks.iloc[1:], "o", color=GREY, ms=4, alpha=0.8, label="24 random splits of the electrodes into 6 + 6")
    a.plot([ratio.starts.iloc[0]], [ratio.peaks.iloc[0]], "s", color=RED, ms=7, label="alternating electrodes (used throughout)")
    a.axvline(1, color=INK, lw=0.5)
    a.set_xlim(0.9, 1.1)
    a.set_ylim(1, 6.5)
    a.axhline(1, color=INK, lw=0.5)
    a.set_xlabel("network starts, bicuculline / control wells")
    a.set_ylabel("peaks per minute, bicuculline / control wells")
    a.set_title("b  second mouse plate: same starts, five times the peaks,\n    whichever electrodes define the events")
    a.legend(frameon=False, fontsize=7, loc="center right")
    a = ax[1, 0]
    iw = pd.read_csv(R10 / "v_identity_wells.csv")
    rows = []
    for plate, d in iw.groupby("plate"):
        m = d.groupby("group")[["n", "d", "k"]].sum()
        nb, nc = (d.group == "BIC").sum(), (d.group == "control").sum()
        rows.append((f"mouse plate {plate}\nbicuculline / control", (m.loc["BIC", "n"] / nb) / (m.loc["control", "n"] / nc), (m.loc["BIC", "d"] / m.loc["BIC", "n"]) / (m.loc["control", "d"] / m.loc["control", "n"]),
                     (m.loc["BIC", "k"] / m.loc["BIC", "d"]) / (m.loc["control", "k"] / m.loc["control", "d"])))
    r9 = t[t.choice.str.startswith("round 9")].copy()
    r9["dur"] = r9["s per start post"] / r9["s per start pre"]
    r9["dens"] = r9["peaks"] / (r9["starts"] * r9["dur"])
    for g in ("gabazine", "vehicle"):
        d = r9[r9.group == g]
        rows.append((f"hPSC, {g}\nafter / before", d["starts"].median(), d["dur"].median(), d["dens"].median()))
    for i, (lab, n_, dur, dens) in enumerate(rows):
        for j, (v, colr, name) in enumerate(((n_, BLUE, "starts per minute"), (dur, GREY, "seconds of event per start"), (dens, GREEN, "peaks per second of event"), (n_ * dur * dens, RED, "product = peaks per minute"))):
            a.bar(i + (j - 1.5) * 0.2, v, 0.18, color=colr, label=name if i == 0 else None)
            a.text(i + (j - 1.5) * 0.2, v * 1.04, f"{v:.2f}", ha="center", fontsize=6.3)
    a.axhline(1, color=INK, lw=0.5)
    a.set_yscale("log")
    a.set_yticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
    a.yaxis.set_minor_formatter(NullFormatter())
    a.set_ylim(0.42, 7.5)
    a.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=7.5)
    a.set_ylabel("ratio")
    a.set_title("c  peaks/min = starts/min x s per start x peaks per s of event\n    (plates: group totals; hPSC: medians of well ratios)")
    a.legend(frameon=False, fontsize=7, ncol=2, loc="upper left")
    a = ax[1, 1]
    c = pd.read_csv(R10 / "v_crosstime.csv")
    p = c[c.time == 0][["plate", "unit", "group", "rough"]].merge(c[c.time == 1][["plate", "unit", "group", "fold", "O"]], on=["plate", "unit", "group"])
    p = p[(p.O >= 5) & (p.fold > 0)]
    for (plate, grp), d in p.groupby(["plate", "group"]):
        a.plot(d.rough, d.fold, "o" if plate == 1 else "s", color=RED if grp == "BIC" else GREY, ms=5, alpha=0.85, label=f"plate {plate}, {'bicuculline' if grp == 'BIC' else 'control'}")
    a.axhline(1, color=INK, lw=0.5)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_yticks([0.5, 1, 2, 3], ["0.5", "1", "2", "3"])
    a.yaxis.set_minor_formatter(NullFormatter())
    a.set_xticks([0.3, 0.4, 0.6, 0.8], ["0.3", "0.4", "0.6", "0.8"])
    a.xaxis.set_minor_formatter(NullFormatter())
    a.set_xlabel("roughness of the 10-ms counts in the first 450 s (no peak counted)")
    a.set_ylabel("late peaks after deleting half of the spikes / before,\nsecond 450 s")
    a.set_title("d  sensitivity of the peak count to lost spikes,\n    foretold from the raw counts of another stretch of time")
    a.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    return fig, ("Figure A (round 10). (a) Tampere hPSC wells recorded before and after gabazine or vehicle: ratio after/before of network starts, of the peaks reported at 20 ms and of the peaks the one-hump reference "
                 "expects; markers: the twelve electrodes used in round 9; lines: range over 24 random choices of twelve of the active electrodes. (b) Second Figshare plate: ratio of group medians, bicuculline over control "
                 "wells, of starts and of peaks per minute for 25 splits of the electrodes into the half that defines the events and the other. (c) The identity that splits a peak rate into three factors. (d) 48 Figshare "
                 "wells: roughness of the electrode counts (sum of squared differences of adjacent 10-ms counts over the sum of the counts, late part of the events) in the first half of the time against the change of the "
                 "late peak count when half of the spikes are deleted at random in the second half.")


def _yes(v):
    return float((v == "yes").mean()) if len(v) else np.nan


def figB():
    fig, ax = plt.subplots(2, 2, figsize=(11.4, 7.8))
    syn = pd.read_csv(R10 / "d_challenge_synthetic.csv")
    d = syn[syn.sigma_ms == 20]
    readings = [("peaks per min", "peaks\nper minute"), ("peaks per active s", "peaks per s\nof event"), ("one hump", "count vs\none hump"),
                ("same minus other", "others: same\nminus other\nevent"), ("native", "count vs\nnative\nsurrogate"), ("other half", "others vs\ntheir one-hump\nbaseline")]
    groups = [("A: plateau, no wave", d[d.version == "A"], GREY), ("B: waves at a fixed latency", d[(d.version == "B") & (d.depth >= 0.2)], BLUE), ("C: waves at a latency that varies", d[(d.version == "C") & (d.depth >= 0.2)], RED)]
    a = ax[0, 0]
    for j, (lab, g, colr) in enumerate(groups):
        y = [_yes(g[m]) for m, _ in readings]
        ab = [float((g[m] == "abstain").mean()) for m, _ in readings]
        x = np.arange(len(readings)) + (j - 1) * 0.27
        a.bar(x, y, 0.25, color=colr, label=lab)
        a.bar(x, ab, 0.25, bottom=y, color=colr, alpha=0.25, hatch="//", edgecolor="white", lw=0)
    a.set_xticks(range(len(readings)), [r[1] for r in readings], fontsize=7)
    a.set_ylabel("share of wells called 'common rise beyond one rise and fall'\n(hatched: no statement)")
    a.set_ylim(0, 1.05)
    a.set_title("a  matched wells (72 per bar: three spike-train statistics; 20 ms):\n    grey should be 0, blue and red should be 1")
    a.legend(frameon=False, fontsize=7, loc="upper center")
    a = ax[0, 1]
    dd = d[d.version.isin(["A", "B", "C"]) & ((d.depth >= 0.2) | (d.version == "A"))]
    for v, colr, lab in (("A", GREY, "A: plateau"), ("B", BLUE, "B: fixed latency"), ("C", RED, "C: varying latency")):
        g = dd[dd.version == v]
        a.scatter(g["readout contrast"] - g["readout hump"], g["readout other event"] - g["readout hump"], s=14, color=colr, alpha=0.75, lw=0, label=lab)
    lim = float(np.nanmax(dd["readout contrast"] - dd["readout hump"])) * 1.05
    a.plot([0, lim], [0, lim], color=INK, lw=0.5)
    a.plot([0, lim], [0, 0.5 * lim], color=INK, lw=0.5, ls=":")
    a.axhline(0, color=INK, lw=0.4)
    a.set_xlabel("read-out in the same event minus its one-hump baseline")
    a.set_ylabel("read-out taken from another event\nminus the one-hump baseline")
    a.set_title("b  other electrodes: a stable template lies on the diagonal,\n    an event-specific rise near zero")
    a.legend(frameon=False, fontsize=7)
    a = ax[1, 0]
    f = R10 / "d_challenge_real.csv"
    if f.exists():
        r = pd.read_csv(f)
        quiet = r[(r.version == "untouched") & (r["other half"] != "yes")][["background", "well", "sigma_ms"]]      # wells whose read-out was quiet before anything was written
        r = r[(r.sigma_ms == 20) & (r.version != "untouched")].merge(quiet, on=["background", "well", "sigma_ms"])
        bgs = list(dict.fromkeys(r.background))
        sel = [("peaks per min", "peaks\nper minute"), ("one hump", "count vs\none hump"), ("other half", "others vs\nbaseline")]
        x0 = 0
        ticks = []
        for bg in bgs:
            g = r[r.background == bg]
            for j, (m, lab) in enumerate(sel):
                for k, (v, colr) in enumerate((("A", GREY), ("B", BLUE), ("C", RED))):
                    gg = g[(g.version == v) & ((g.depth >= 0.2) | (v == "A"))]
                    a.bar(x0 + j + (k - 1) * 0.27, _yes(gg[m]), 0.25, color=colr)
                ticks.append((x0 + j, lab))
            a.text(x0 + 1, 1.08, bg.replace(", ", ",\n") + f"\n({g.well.nunique()} wells)", ha="center", fontsize=7)
            x0 += len(sel) + 0.8
        a.set_xticks([t_[0] for t_ in ticks], [t_[1] for t_ in ticks], fontsize=6.5)
        a.set_ylim(0, 1.32)
    a.set_ylabel("share of wells called 'common rise'")
    a.set_title("c  the same tails written into real recordings whose read-out\n    was quiet before (grey: plateau; blue, red: waves)")
    a = ax[1, 1]
    c = pd.read_csv(R10 / "x_trujillo_onelist_clocks.csv")
    c = c[(c.sigma_ms == 20) & (c.clock == "main peak")]
    g = c.groupby(["day", "well", "group", "stage"])[["rise / first peak", "events read", "first peak on B"]].mean().reset_index()
    for (day, well, grp), d in g.groupby(["day", "well", "group"]):
        if set(d.stage) != {"pre", "post"} or grp not in ("BIC", "control") or d["first peak on B"].min() < 1:
            continue
        y = [float(d[d.stage == "pre"]["rise / first peak"].iloc[0]), float(d[d.stage == "post"]["rise / first peak"].iloc[0])]
        colr = RED if grp == "BIC" else GREY
        a.plot([0, 1], y, "-o" if day == 161217 or str(day) == "161217" else "-s", color=colr, lw=2.2 if well == 12 else 1.0, ms=5, alpha=0.9)
    a.axhline(0, color=INK, lw=0.5)
    a.set_xlim(-0.2, 1.6)
    a.set_xticks([0, 1], ["before", "after"])
    a.set_ylabel("rise on the other electrodes, 140-280 to 300-500 ms\nafter the main peak, as a share of their first peak")
    a.set_title("d  human organoids, latencies from the main peak\n    (red: bicuculline, thick = the authors' well; grey: control)")
    fig.tight_layout()
    return fig, ("Figure B (round 10). (a) Matched challenge: for 24 synthetic wells and three statistics of the spike trains, versions with a smooth plateau (A), with waves at a fixed latency (B) and with waves whose "
                 "latency varies from event to event (C; B and C at modulation depth 0.2 and 0.4) have the same starts, event length and number of spikes. Bars: share of wells for which each way of reading states a "
                 "common rise beyond one rise and fall. (b) The read-out on the electrodes that did not choose the peaks: same event against another event, both minus the one-hump baseline. (c) The same tails written "
                 "into real recordings. (d) Organoid recordings of Trujillo et al.: the rise of the other half of the electrodes at the latency of the published second peak, counted from the main peak of each event.")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    made = []
    for name, fn, num in (("figA", figA, 7), ("figB", figB, 8)):
        fig, cap = fn()
        fig.savefig(OUT / f"supp_figS{num}.png", dpi=150)
        fig.savefig(PAPER / f"supp_figS{num}.pdf")
        made.append((fig, cap))
    with PdfPages(ROOT / "figures" / "out" / "supplementary_figures_S7-S8_booklet.pdf") as pdf:
        for fig, cap in made:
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
