#!/usr/bin/env python
"""Round 9, extensions 2 and 3: the second wave inside an event (which electrodes, what order, what time) and the
trough between two waves (common silence or lower rate). (discovery; src/netresp/secondwave.py)

Preparations: Trujillo organoids (all 64 electrodes; before / after), Figshare wells (bicuculline wells against control
wells), Tampere hPSC and rat wells (before / after gabazine or vehicle), DANDI mouse organoids (before / after).
Predictions Q3 and Q4 were written down before the first run.

    python -I analysis/142_r9_second_wave.py run show
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netresp import peaknull as pn, secondwave as sw, waves as wv  # noqa: E402
from netresp.config import project_path                         # noqa: E402

OUT = project_path("results", "round9")
SEED = 20261211


def one(args):
    prep, group, unit, stage, rec, el, edge, seed = args
    rng = np.random.default_rng(seed)
    det = pn.Detector()
    c = wv.binned(rec, el, det.bin_s)
    ev = pn.outer_events(np.asarray(c, float), drop_ends=not edge)
    if edge and len(ev):
        ev = ev[(ev[:, 0] >= 50) & (ev[:, 1] <= c.shape[1] - 100)]
    base = {"preparation": prep, "group": group, "unit": unit, "stage": stage, "electrodes": len(el)}
    wave = {**base, **(sw.second_wave(c, [rec.trains[e] - rec.t0 for e in el], ev, rng) if len(ev) >= 8 else {"events": len(ev)})}
    silence = []
    use = pn_choose(el)
    halves = wv.halves(use)
    for swap, (a, b) in enumerate((halves, halves[::-1])):
        ca, cb = wv.binned(rec, a, det.bin_s), wv.binned(rec, b, det.bin_s)
        eva = pn.outer_events(np.asarray(ca, float), drop_ends=not edge)
        if edge and len(eva):
            eva = eva[(eva[:, 0] >= 50) & (eva[:, 1] <= ca.shape[1] - 100)]
        if len(eva) < 8:
            continue
        na, nb = pn.Native(ca, eva), pn.Native(cb, eva)
        for sb in (2, 4):
            silence.append({**base, "swap": swap, "sigma_ms": 10 * sb, **sw.trough_silence(na, nb, sb, rng, det)})
    return wave, silence


def pn_choose(el, per_half: int = 8):
    if len(el) <= 2 * per_half:
        return list(el)
    return [el[i] for i in np.linspace(0, len(el) - 1, 2 * per_half).round().astype(int)]


def jobs():
    from netresp.io import external, figshare, paired_public, tampere
    out, k = [], 0

    def add(prep, group, unit, stage, rec, el, edge=False):
        nonlocal k
        k += 1
        out.append((prep, group, unit, stage, rec, el, edge, SEED + k))
    for day, wells in external.trujillo().items():
        for w, pair in wells.items():
            el = wv.active(pair["pre"])
            for stage, rec in pair.items():
                add("human organoids (Trujillo)", f"{pair['pre'].condition}, {pair['pre'].meta['age']}", f"{day}|{w}", stage, rec, el, True)
    for r in figshare.load():
        add("mouse cultures (Figshare)", f"culture {r.meta['day'] - 16}, {'bicuculline' if r.condition == 'BIC' else 'control'}", r.unit, "single", r, wv.active(r))
    for prep, lab in (("tampere_hpsc", "hPSC cultures (Tampere)"), ("tampere_rat", "rat cultures (Tampere)")):
        pre, post = tampere.load_stage(prep, "baseline"), tampere.load_stage(prep, "post")
        for w in sorted(pre):
            if pre[w].condition not in ("Gabazine", "Control"):
                continue
            el = wv.active(pre[w])
            if len(el) < 8:
                continue
            for stage, rec in (("pre", pre[w]), ("post", post[w])):
                add(lab, "gabazine" if pre[w].condition == "Gabazine" else "vehicle", w, stage, rec, el)
    for name, pair in paired_public.organoids().items():
        el = wv.active(pair["baseline"])
        for stage, rec in (("pre", pair["baseline"]), ("post", pair["post"])):
            add("mouse organoids (DANDI 001603)", "gabazine", name, stage, rec, el)
    return out


def run() -> None:
    waves, silence = [], []
    with ProcessPoolExecutor(5) as pool:
        for w, s in pool.map(one, jobs()):
            waves.append(w)
            silence += s
    pd.DataFrame(waves).to_csv(OUT / "s_second_wave.csv", index=False)
    pd.DataFrame(silence).to_csv(OUT / "s_trough_silence.csv", index=False)


def show() -> None:
    w = pd.read_csv(OUT / "s_second_wave.csv")
    cols = {"events": "events", "event length, median (s)": "event length (s)", "share with a late rise": "share with late rise", "order, main peak": "order main", "order, main peak: shuffled 95 %": "shuffled 95 %", "spread of latencies, main peak (ms)": "spread main (ms)",
            "order, late peak": "order late", "order, late peak: shuffled 95 %": "shuffled 95 % ", "spread of latencies, late peak (ms)": "spread late (ms)", "order, main (learnt) to late (tested)": "main -> late"}
    print("== order of the electrodes: learnt on every second event, tested on the others (rank correlation over electrodes; medians over units)")
    for prep, d in w.groupby("preparation", sort=False):
        g = d.groupby(["group", "stage"], sort=False)
        tab = g[[c for c in cols if c in d]].median().rename(columns=cols).round(2)
        tab.insert(0, "units", g.size())
        tab["main above shuffled"] = g.apply(lambda v: f"{int((v['order, main peak'] > v['order, main peak: shuffled 95 %']).sum())}/{int(v['order, main peak'].notna().sum())}")
        if "order, late peak" in d:
            tab["late above shuffled"] = g.apply(lambda v: f"{int((v['order, late peak'] > v['order, late peak: shuffled 95 %']).sum())}/{int(v['order, late peak'].notna().sum())}")
            tab["late > 0.3"] = g.apply(lambda v: int((v["order, late peak"] > 0.3).sum()))
            tab["late > 0"] = g.apply(lambda v: f"{int((v['order, late peak'] > 0).sum())}/{int(v['order, late peak'].notna().sum())}")
        print(f"\n-- {prep}")
        print(tab.to_string())
    pc = {"late pattern vs main pattern, same event": "late vs main, same event", "late pattern vs main pattern, other event": "late vs main, other event", "late pattern vs late pattern, other event": "late vs late, other event",
          "mean late pattern vs mean main pattern": "mean late vs mean main", "mean late pattern vs mean main pattern, electrodes permuted": "the same, electrodes permuted"}
    print("\n== which electrodes carry the late wave? cosine between the shares of the electrodes (medians over units)")
    for prep, d in w.groupby("preparation", sort=False):
        if not set(pc) <= set(d.columns):
            continue
        g = d.groupby(["group", "stage"], sort=False)
        tab = g[list(pc)].median().rename(columns=pc).round(3)
        tab.insert(0, "units read", g[list(pc)[0]].apply(lambda v: int(v.notna().sum())))
        print(f"-- {prep}")
        print(tab.to_string())
    tc = {"events with a later peak": "events with a later peak", "share of events with a later peak": "share of events", "latency of the next peak, median (s)": "latency (s)", "CV of the latency": "CV of latency", "CV of latency / event length": "CV of latency / length",
          "latency against event length (rank correlation)": "latency vs length"}
    print("\n== when does the next peak come? a fixed latency or a latency that scales with the event (medians over units)")
    for prep, d in w.groupby("preparation", sort=False):
        if not set(tc) <= set(d.columns):
            continue
        g = d.groupby(["group", "stage"], sort=False)
        tab = g[list(tc)].median().rename(columns=tc).round(2)
        tab.insert(0, "units read", g[list(tc)[1]].apply(lambda v: int(v.notna().sum())))
        tab["units where the latency itself is the steadier"] = g.apply(lambda v: f"{int((v['CV of the latency'] < v['CV of latency / event length']).sum())}/{int(v['CV of the latency'].notna().sum())}")
        print(f"-- {prep}")
        print(tab.to_string())
    s = pd.read_csv(OUT / "s_trough_silence.csv")
    for sg in (20, 40):
        d = s[(s.sigma_ms == sg) & s.get("silent share at troughs", pd.Series(dtype=float)).notna()] if "silent share at troughs" in s else s.iloc[0:0]
        if d.empty:
            continue
        u = d.groupby(["preparation", "group", "unit", "stage"], sort=False).mean(numeric_only=True).reset_index()
        u["same - other"] = u["silent share at troughs"] - u["silent share at troughs, other event"]
        u["same - independent"] = u["silent share at troughs"] - u["silent share at troughs, same spikes spread independently"]
        g = u.groupby(["preparation", "group", "stage"], sort=False)
        tab = g[["troughs", "silent share at troughs", "silent share at troughs, other event", "silent share at troughs, same spikes spread independently", "same - other", "same - independent", "spikes at troughs",
                 "spikes at troughs, other event", "silent share at peaks"]].median().round(3)
        tab.insert(0, "units read", g.size())
        tab["units with same > other"] = g.apply(lambda v: f"{int((v['same - other'] > 0).sum())}/{len(v)}")
        tab["units with same > independent"] = g.apply(lambda v: f"{int((v['same - independent'] > 0).sum())}/{len(v)}")
        print(f"\n== the trough between two late peaks (chosen on one half, filter SD {sg} ms): share of the OTHER half's electrodes without a spike within +-20 ms (medians over units)")
        print(tab.to_string())


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 360)
    pd.set_option("display.max_columns", 40)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ["run", "show"]:
        {"run": run, "show": show}[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
