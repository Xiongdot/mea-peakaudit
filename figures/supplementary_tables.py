#!/usr/bin/env python
"""LaTeX tables and number-carrying sentences, written from the frozen result tables -> figures/out/tables/.

    python figures/supplementary_tables.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R9, OUT = ROOT / "results" / "frozen" / "round9", ROOT / "figures" / "out" / "tables"
NET = [("pooled rule (100 ms)", "Pooled interval rule (100 ms)"), ("local-first rule", "Local-first rule"), ("outer events (1 s)", "Outer events (1 s)"), ("logISI on the pooled train", "logISI on the pooled train$^a$"),
       ("autoMEA default: network bursts", "autoMEA default, network bursts"), ("autoMEA model: network bursts", "autoMEA trained model, network bursts$^b$")]
LOC = [("logISI per electrode, summed", "logISI per electrode, summed"), ("autoMEA default: electrode bursts", "autoMEA default, electrode bursts"), ("autoMEA model: electrode bursts", "autoMEA trained model, electrode bursts$^b$")]
CORE, NEW = [f"{k:02d}" for k in range(1, 8)], ["08", "09", "10", "11"]


def write(name: str, text: str) -> None:
    (OUT / name).write_text(text + "\n", encoding="utf-8")
    print(f"--- {name}\n{text}\n")


def data_table() -> None:
    rows = [("Mouse cortex, 2 plates \\cite{vinogradov2024effective,schafer2026data}", "12 per well", "48 wells; 10 bicuculline and 14 control wells per plate", "1200 s", "development"),
            ("hPSC-derived and rat cortex \\cite{kapucu2022comparative}", "up to 16 per well", "hPSC 24 wells, rat 32--35 wells; gabazine or vehicle", "before, after", "development"),
            ("Rat cortex, 5 chips \\cite{ciba2020comparison}", "60", "5 min before and after bicuculline", "$10\\times60$ s", "comparators"),
            ("Mouse cortex, high density \\cite{lonardoni2017recurrently}", "4096", "3 source families, bicuculline", "600--900 s", "counter-example"),
            ("Human cortical organoids \\cite{trujillo2019complex}", "64 per well", "2 days; 2 bicuculline, 4 and 2 control wells", "$\\approx$240 s", "external"),
            ("Hippocampal superbursts \\cite{gladkov2018theta}", "45--59", "6 cultures, no drug", "15--60 min", "external"),
            ("Mouse organoids \\cite{vandermolen2026preconfigured}", "sorted units", "4 organoids, gabazine", "$\\approx$600 s", "late rise")]
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    write("tab_data.tex", r"""\begin{table*}[t]
\centering
\caption{Recordings (all public). ``Development'': the references were developed on these. ``External'': first used after the method was fixed.}
\label{tab:data}
\begin{tabular}{lllll}
\toprule
Preparation and source & Electrodes & Units and treatment & Length & Role \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table*}""")


def truth_table() -> None:
    t = pd.read_csv(R9 / "k_truth.csv")
    t = t[t.status == "ok"]
    names = [("single peaks, nothing after them", "Single peaks"), ("smooth plateau of 1.5 s, no wave in it", "Plateau 1.5 s, no wave"), ("four true inner waves, 200 ms apart", "Four waves, 200 ms apart"),
             ("four true inner waves, 400 ms apart", "Four waves, 400 ms apart"), ("plateau of 1.5 s and four true waves, 400 ms apart", "Plateau and four waves")]
    refs = (("one hump: late", "H"), ("thinned: late", "T"), ("native: late", "N"))
    lines = []
    for key, lab in names:
        cells = []
        for sg in (10, 20, 40):
            d = t[(t.truth == key) & (t.sigma_ms == sg)]
            per = (d["O late"].sum() / d["events"].sum()) if len(d) else np.nan
            cells.append(f"{per:.1f}")
            for col, _ in refs:
                s = d.groupby("well")[col].agg(lambda v: v.iloc[0] if v.nunique() == 1 else "disagree")
                cells.append("--" if (s == "not scorable").all() else f"{int((s == 'more').sum())}")
        lines.append(lab + " & " + " & ".join(cells) + r" \\")
    write("tab_truth.tex", r"""\begin{table}[t]
\centering
\caption{Synthetic wells with known truth (eight per kind). $O$: late peaks per event. H, T, N: wells stated \emph{more} (both halves) under the one-hump, thinned and native reference; -- not scorable.}
\label{tab:truth}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{l|cccc|cccc|cccc}
\toprule
 & \multicolumn{4}{c|}{$\sigma=10$ ms} & \multicolumn{4}{c|}{20 ms} & \multicolumn{4}{c}{40 ms} \\
Truth & $O$ & H & T & N & $O$ & H & T & N & $O$ & H & T & N \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}""")


def readout_text() -> None:
    t = pd.read_csv(R9 / "k_calibration.csv")
    ok = t[(t.status == "ok") & (t.sigma_ms == 20)]
    u = ok.groupby(["group", "unit"], sort=False).mean(numeric_only=True).reset_index()
    s = ok.groupby(["group", "unit"], sort=False)["native: late"].agg(lambda v: v.iloc[0] if v.nunique() == 1 else "halves disagree").reset_index()
    u = u.merge(s, on=["group", "unit"])
    d = u[u["readout contrast"].notna()].assign(diff=lambda v: v["readout contrast"] - v["readout other event"])
    m, e = d[d["native: late"] == "more"], d[d["native: late"] == "as expected"]
    write("txt_readout.tex", f"At 20~ms, in the {len(d)} recordings with at least one pair of late peaks, the read-out half rose at the peaks and fell at the troughs by {d['readout contrast'].median():.2f} of its mean level (median) "
          f"in the same event and by {d['readout other event'].median():.2f} when it was taken from another event. The difference between the two was {m['diff'].median():.2f} in the {len(m)} recordings stated \\emph{{more}} under the native "
          f"reference and {e['diff'].median():.2f} in the {len(e)} stated \\emph{{as expected}}.")


def counts(r: pd.DataFrame, method: str, codes) -> dict:
    d = r[(r.method == method) & r.code.isin(codes)]
    c = d.score.value_counts()
    return {"n": len(d), **{k: int(c.get(k, 0)) for k in ("correct", "reversed", "false change", "missed", "no statement")}}


def stress() -> None:
    r = pd.read_csv(R9 / "c_stress_studies.csv", dtype={"code": str})
    w = pd.read_csv(R9 / "c_stress_wells.csv", dtype={"code": str})
    lines = []
    for block, items in (("Network level", NET), ("Local level (the methods' own endpoints)", LOC)):
        lines.append(r"\multicolumn{10}{l}{\emph{" + block + r"}} \\")
        for key, lab in items:
            if key not in set(r.method):
                continue
            a, b = counts(r, key, CORE), counts(r, key, NEW)
            new = f"{b['correct']} & {b['false change']} & {b['no statement']}" if b["n"] else "-- & -- & --"
            lines.append(f"{lab} & {a['correct']} & {a['reversed']} & {a['false change']} & {a['missed']} & {a['no statement']} & {a['n']} & {new}" + r" \\")
        lines.append(r"\midrule")
    lines = lines[:-1]
    nmod = w[w.method == "autoMEA model: network bursts"][["background", "well"]].drop_duplicates()
    write("tab_stress.tex", r"""\begin{table*}[t]
\centering
\caption{Statements about a written change, scored against the true change in the number of network events. Changes 1--7: extra electrode (regular, random), plateau, every second event removed (without and with plateau), travelling waves (30 and 150 ms per electrode), in four backgrounds (28 studies). Changes 8--11: random deletion of half and of three quarters of the spikes, sparse background spikes, shallow common pause (16 studies; truth: no change). ``False'': a change stated where there was none; ``none'': no statement. No reversed statement occurred in changes 8--11.}
\label{tab:stress}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccccc|ccc}
\toprule
 & \multicolumn{6}{c|}{Changes 1--7} & \multicolumn{3}{c}{Changes 8--11} \\
Method & correct & reversed & false & missed & none & studies & correct & false & none \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}

\vspace{2pt}
\parbox{0.92\textwidth}{\footnotesize $^a$ The detector is that of \cite{cotterill2016comparison,pasquale2010selfadapting}; applying it to the pooled spike train of a well is our aggregation. $^b$ """ + (r"The released code with a numerical forward pass of the published weights (see text); all 51 wells." if len(nmod) == 51 else f"Run on {len(nmod)} of the 51 wells because of run time; with these wells only, the other methods give fewer statements too (see text).") + r"""}
\end{table*}""")
    med = lambda m, c: r[(r.method == m) & (r.code == c)].median_ratio.median()      # noqa: E731
    pool, lf, lg, ab = counts(r, "pooled rule (100 ms)", CORE), counts(r, "local-first rule", CORE), counts(r, "logISI on the pooled train", CORE), counts(r, "autoMEA default: network bursts", CORE)
    le, ae = counts(r, "logISI per electrode, summed", CORE), counts(r, "autoMEA default: electrode bursts", CORE)
    text = (f"Table~\\ref{{tab:stress}} gives the statements of each method in the 28 studies with a written change. No method was right in all of them, and none made a reversed statement. "
            f"The pooled interval rule was correct in {pool['correct']}, reported a change that was not there in {pool['false change']} and missed {pool['missed']}: with one extra electrode firing regularly at 12~Hz its count fell to "
            f"{med('pooled rule (100 ms)', '01'):.2f} of the original in the median of the four backgrounds. The logISI detector applied to the pooled train failed in the same way ({med('logISI on the pooled train', '01'):.2f}) and counted "
            f"{med('logISI on the pooled train', '02'):.2f} times as many bursts with an extra electrode firing at random ({lg['correct']} correct, {lg['false change']} false changes, {lg['no statement']} without a statement). "
            f"The local-first rule was immune to the extra electrodes and missed the travelling waves ({lf['correct']} correct, {lf['missed']} missed). autoMEA's network bursts gave no false and no reversed statement and no statement at all in "
            f"{ab['no statement']} of 28 studies: its network rule asks two thirds of the electrodes to burst at the same time, which the Tampere wells rarely do. "
            f"The methods' own local endpoints followed the halving of events ({le['correct']} and {ae['correct']} correct statements for logISI and autoMEA summed over electrodes), but they count something else: "
            f"random deletion of half of the spikes, which leaves the number of network events as it is, moved the summed local bursts to {med('logISI per electrode, summed', '08'):.2f} (logISI) and "
            f"{med('autoMEA default: electrode bursts', '08'):.2f} (autoMEA) of the original, and the network rules to {med('pooled rule (100 ms)', '08'):.2f}--{med('local-first rule', '08'):.2f}. "
            f"A shallow common pause inside every event changed no count. Travelling waves at 150~ms per electrode were missed by every network-level method.")
    if "autoMEA model: network bursts" in set(r.method):
        am = counts(r, "autoMEA model: network bursts", CORE)
        text += (f" The trained autoMEA model, run on {len(nmod)} wells, gave {am['correct']} correct statements, {am['missed']} misses and {am['no statement']} studies without a statement out of {am['n']}.")
    write("txt_stress.tex", text)


def paired_text() -> None:
    r = pd.read_csv(R9 / "p_paired_ratios_20ms.csv")
    ok = r[r.scored & (r["O per min before"] > 0.5)]

    def med(g):
        d = ok[ok.group == g]
        return len(d), d.starts.median(), d.O.median(), d.E.median(), int((np.abs(np.log(d.O / d.E)) < np.log(1.25)).sum())
    n, s, o, e, k = med("hPSC, gabazine")
    nv, sv, ov, ev, kv = med("hPSC, vehicle")
    no, so, oo, eo, ko = med("mouse organoids, gabazine")
    write("txt_paired.tex", f"The same pattern appears where the same wells were recorded before and after the drug, with a vehicle arm \\cite{{kapucu2022comparative}}. In the {n} hPSC wells given gabazine the rate of network events "
          f"fell (median ratio after/before {s:.2f}) while the peaks reported per minute rose ({o:.2f}); the one-hump expectation rose by the same factor ({e:.2f}), within 1.25-fold of the reported change in {k} of {n} wells. "
          f"In the {nv} vehicle wells all three stayed where they were ({sv:.2f}, {ov:.2f}, {ev:.2f}). The opposite also occurs: in {no} mouse organoids \\cite{{vandermolen2026preconfigured}} the peaks rose less "
          f"({oo:.2f}) than the change of the events would give ({eo:.2f}; events {so:.2f}).")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    paired_text()
    data_table()
    truth_table()
    readout_text()
    stress()
    return 0


if __name__ == "__main__":
    sys.exit(main())
