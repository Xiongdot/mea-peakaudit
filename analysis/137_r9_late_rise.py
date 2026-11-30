#!/usr/bin/env python
"""Round 9, S1: "Is there a chance of another wave, and is it taken?" across preparations. (discovery)

For every network event (cut on one half of the electrodes): is there activity left 200-280 ms after the first peak;
does the other half of the electrodes rise from the valley (140-280 ms) to the late peak (300-500 ms); and does it do
so in events that were still active, and in events that had fallen silent (src/netresp/laterise.py). The windows are
those of the round-8 review's reading of Trujillo et al.; they are applied unchanged to every preparation.

  Trujillo organoids   all 64 electrodes, 32 per half; before / after for every well of both days
  Figshare             48 wells of two cultures, bicuculline wells against control wells (different wells)
  Tampere              hPSC and rat wells before / after gabazine or vehicle (same well)
  DANDI 001603         four mouse organoids before / after gabazine (same organoid)

    python -I analysis/137_r9_late_rise.py run show
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netresp import laterise as lr, peaknull as pn, waves as wv  # noqa: E402
from netresp.config import project_path                         # noqa: E402

OUT = project_path("results", "round9")
SEED = 20261205


def read(rec, electrodes, rng, edge: bool = False) -> list:
    rows = []
    halves = wv.halves(electrodes)
    for swap, (a, b) in enumerate((halves, halves[::-1])):
        ca, cb = wv.binned(rec, a, 0.01), wv.binned(rec, b, 0.01)
        ev = pn.outer_events(np.asarray(ca, float), drop_ends=not edge)
        if edge and len(ev):
            ev = ev[(ev[:, 0] >= 50) & (ev[:, 1] <= ca.shape[1] - 100)]
        dur = (ev[:, 1] - ev[:, 0]) * 0.01 if len(ev) else np.zeros(0)
        rows.append({"swap": swap, "events": len(ev), "events per min": len(ev) / (rec.duration / 60.0), "event length (s)": float(np.median(dur)) if len(dur) else np.nan,
                     **(lr.late_rise(ca, cb, ev, rng) if len(ev) >= 4 else {})})
    return rows


def run() -> None:
    from netresp.io import external, figshare, paired_public, tampere
    rng = np.random.default_rng(SEED)
    rows = []

    def add(prep, group, unit, stage, rec, el, edge=False):
        for r in read(rec, el, rng, edge):
            rows.append({"preparation": prep, "group": group, "unit": unit, "stage": stage, **r})

    for day, wells in external.trujillo().items():
        for w, pair in wells.items():
            el = wv.active(pair["pre"])
            for stage, rec in pair.items():
                add("human organoids (Trujillo)", f"{pair['pre'].condition}, {pair['pre'].meta['age']}", f"{day}|{w}", stage, rec, el, edge=True)
    print("   Trujillo: done", flush=True)
    for r in figshare.load():
        add("mouse cultures (Figshare)", f"culture {r.meta['day'] - 16}, {'bicuculline' if r.condition == 'BIC' else 'control'}", r.unit, "single", r, wv.active(r))
    print("   Figshare: done", flush=True)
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
    print("   Tampere: done", flush=True)
    for name, pair in paired_public.organoids().items():
        el = wv.active(pair["baseline"])
        for stage, rec in (("pre", pair["baseline"]), ("post", pair["post"])):
            add("mouse organoids (DANDI 001603)", "gabazine", name, stage, rec, el)
    print("   organoids: done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "s_late_rise.csv", index=False)


def show() -> None:
    t = pd.read_csv(OUT / "s_late_rise.csv")
    u = t.groupby(["preparation", "group", "unit", "stage"], sort=False).mean(numeric_only=True).reset_index()
    cols = {"events": "events", "event length (s)": "length (s)", "still active (10 %)": "still active", "late rise / first peak": "late rise", "other event": "other event",
            "late rise, active (10 %)": "rise if active", "late rise, silent (10 %)": "rise if silent", "with a rise, active (10 %)": "share rising, active", "with a rise, silent (10 %)": "share rising, silent"}
    print("== is there a chance of another wave, and is it taken? medians over units (mean of the two electrode halves per unit)")
    for prep, d in u.groupby("preparation", sort=False):
        g = d.groupby(["group", "stage"], sort=False)
        tab = g[list(cols)].median().rename(columns=cols).round(3)
        tab.insert(0, "units", g.size())
        tab["units read"] = g["late rise / first peak"].apply(lambda v: int(v.notna().sum()))
        print(f"\n-- {prep}")
        print(tab.to_string())
        if set(d.stage) >= {"pre", "post"}:
            p = d.pivot_table(index=["group", "unit"], columns="stage", values=["still active (10 %)", "late rise / first peak", "late rise, active (10 %)", "events per min"])
            for grp, q in p.groupby(level="group", sort=False):
                def chg(c):
                    v = (q[(c, "post")] - q[(c, "pre")]).dropna()
                    return f"{int((v > 0).sum())} up / {int((v < 0).sum())} down of {len(v)}"
                print(f"   {grp}: events per min {chg('events per min')}; still active {chg('still active (10 %)')}; late rise {chg('late rise / first peak')}; late rise among the active {chg('late rise, active (10 %)')}")
    t12 = u[(u.preparation.str.startswith("human")) & (u.unit.str.endswith("|12") | u.unit.str.endswith("|8"))]
    print("\n-- Trujillo, the two bicuculline wells, unit by unit")
    print(t12[["unit", "group", "stage", "events", "still active (10 %)", "still active (20 %)", "late rise / first peak", "other event", "late rise, active (10 %)", "late rise, silent (10 %)"]].round(3).to_string(index=False))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
    pd.set_option("display.max_columns", 40)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ["run", "show"]:
        {"run": run, "show": show}[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
