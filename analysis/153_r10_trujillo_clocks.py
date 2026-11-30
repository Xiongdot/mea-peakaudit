#!/usr/bin/env python
"""Round 10: the organoid recordings of Trujillo et al. with ONE list of events per recording and two clocks.
(discovery; after the round-9 review, which found three read-outs of the same well pointing three ways)

For every well, day and stage, with the sixteen electrodes chosen before the drug and both assignments of the halves:
  - the events (outer events on the locating half, edges of the record left out) - one list for everything below;
  - late peaks against the one-hump reference at 20 and 40 ms on that list (O, E and the statement; the ratio only
    when E is at least 10);
  - the default read-out of the tool on the other half (late peaks minus troughs over the mean level), with its
    numerator, its divisor, the number of pairs, the same from another event and under one hump;
  - the targeted read-out (valley 140-280 ms, late peak 300-500 ms) with latencies counted from the start of the
    event and from its main peak: how many events reach the window, are still active, give a readable pair; the rise
    on the other half in spikes per bin and as a share of its first peak; another event; one hump.

    python -I analysis/153_r10_trujillo_clocks.py run show
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netresp import laterise as lr, peaknull as pn, waves as wv  # noqa: E402
from netresp.config import project_path                         # noqa: E402
from netresp.io import external                                 # noqa: E402

OUT = project_path("results", "round10")
SEED = 20261202


def chosen(rec_pre) -> list:
    act = wv.active(rec_pre)
    return act if len(act) < 16 else [act[i] for i in np.linspace(0, len(act) - 1, 16).round().astype(int)]


def events_inside(c: np.ndarray) -> np.ndarray:
    ev = pn.outer_events(np.asarray(c, float), drop_ends=False)
    return ev[(ev[:, 0] >= 50) & (ev[:, 1] <= c.shape[1] - 100)] if len(ev) else ev


def run() -> None:
    det = pn.Detector()
    tool, clocks = [], []
    k = 0
    for day, wells in external.trujillo().items():
        for w, pair in wells.items():
            el = chosen(pair["pre"])
            if len(el) < 12:
                continue
            halves = wv.halves(el)
            for stage, rec in pair.items():
                for swap, (a, b) in enumerate((halves, halves[::-1])):
                    k += 1
                    rng, extra = np.random.default_rng([SEED, k]), np.random.default_rng([SEED, k, 1])
                    ca, cb = wv.binned(rec, a, det.bin_s), wv.binned(rec, b, det.bin_s)
                    ev = events_inside(ca)
                    base = {"day": day, "age": rec.meta["age"], "well": w, "group": rec.condition, "stage": stage, "swap": swap, "events": len(ev)}
                    if len(ev) < 4:
                        tool.append({**base, "status": "fewer than 4 events"})
                        continue
                    phi_b = pn.dispersions(np.asarray(cb, float), ev, (2.0, 4.0))["private"]
                    for r in pn.calibrate_half(ca, cb, rng, (2.0, 4.0), det, 200, min_events=4, ev=ev, with_native=False, with_thinned=False, extra_rng=extra):
                        tool.append({**base, **{x: r.get(x) for x in ("sigma_ms", "status", "event length (s)", "O late", "E late", "E late lo", "E late hi", "one hump: late", "readout contrast", "readout pairs",
                                                                       "readout other event", "readout other lo", "readout other hi", "readout level", "readout difference", "readout hump", "readout hump lo",
                                                                       "readout hump hi", "readout label")}})
                    for sb in (2.0, 4.0):
                        ph = phi_b.get(sb, 1.0)
                        for clock, row in lr.two_clocks(ca, cb, ev, rng, sb, phi_b=ph if np.isfinite(ph) and ph > 0 else 1.0).items():
                            clocks.append({**{x: base[x] for x in ("day", "age", "well", "group", "stage", "swap")}, "sigma_ms": int(10 * sb), "clock": clock, **row})
    pd.DataFrame(tool).to_csv(OUT / "x_trujillo_onelist_tool.csv", index=False)
    pd.DataFrame(clocks).to_csv(OUT / "x_trujillo_onelist_clocks.csv", index=False)


def show() -> None:
    t = pd.read_csv(OUT / "x_trujillo_onelist_tool.csv")
    c = pd.read_csv(OUT / "x_trujillo_onelist_clocks.csv")
    order = {"pre": 0, "post": 1}
    for (day, w), d in t[t.status == "ok"].groupby(["day", "well"], sort=False):
        if w != 12:
            continue
        print(f"\n=========== well 12, {d.age.iloc[0]} ({day}), bicuculline: every row is one half of the electrodes locating and the other half being read")
        cols = ["stage", "swap", "sigma_ms", "events", "O late", "E late", "E late lo", "E late hi", "one hump: late", "readout pairs", "readout difference", "readout level", "readout contrast", "readout other event",
                "readout hump", "readout hump hi", "readout label"]
        print(d.sort_values(["sigma_ms", "stage", "swap"], key=lambda v: v.map(order) if v.name == "stage" else v)[cols].round(2).to_string(index=False))
        cc = c[(c.day == day) & (c.well == w)]
        cols = ["sigma_ms", "clock", "stage", "swap", "events", "events read", "reach the window", "still active", "readable pairs", "first peak on B", "rise on B, all events", "rise on B, still active",
                "rise on B, readable pairs", "rise / first peak", "rise on B, other event", "rise on B, one hump", "one hump hi"]
        print(cc.sort_values(["sigma_ms", "clock", "stage", "swap"], key=lambda v: v.map(order) if v.name == "stage" else v)[cols].round(2).to_string(index=False))
    print("\n=========== all wells and days, 20 ms, main-peak clock and start clock: sums over the two assignments of the halves (events) and means (rises)")
    d = c[c.sigma_ms == 20]
    g = d.groupby(["day", "well", "group", "clock", "stage"], sort=False)
    s = pd.DataFrame({"events": g["events read"].sum(), "reach": g["reach the window"].sum(), "active": g["still active"].sum(), "pairs": g["readable pairs"].sum(), "first peak B": g["first peak on B"].mean().round(2),
                      "rise B": g["rise on B, all events"].mean().round(2), "rise B, active": g["rise on B, still active"].mean().round(2), "rise/first": g["rise / first peak"].mean().round(3),
                      "other event": g["rise on B, other event"].mean().round(2), "one hump": g["rise on B, one hump"].mean().round(2), "one hump hi": g["one hump hi"].mean().round(2)}).reset_index()
    s["second rise stated"] = np.where((s["rise B"] > s["one hump hi"]) & ((s["rise B"] - s["one hump"]) >= 0.10 * s["first peak B"]), "yes", "no")   # above the one-hump band and by a tenth of the first peak
    print(s.sort_values(["clock", "day", "well", "stage"], key=lambda v: v.map(order) if v.name == "stage" else v).to_string(index=False))
    print("\n=========== all wells and days: the tool on the same lists (two halves per row)")
    for sg in (20, 40):
        d = t[(t.status == "ok") & (t.sigma_ms == sg)]
        g = d.groupby(["day", "well", "group", "stage"], sort=False)
        s = pd.DataFrame({"events": g["events"].mean(), "O late": g["O late"].mean(), "E late": g["E late"].mean().round(1), "halves": g["one hump: late"].agg(lambda v: " / ".join(v)), "pairs": g["readout pairs"].sum(),
                          "difference": g["readout difference"].mean().round(2), "level": g["readout level"].mean().round(2), "contrast": g["readout contrast"].mean().round(2), "other": g["readout other event"].mean().round(2),
                          "hump": g["readout hump"].mean().round(2), "labels": g["readout label"].agg(lambda v: " / ".join(v))}).reset_index()
        s["O/E"] = np.where(s["E late"] >= 10, (s["O late"] / s["E late"]).round(2).astype(str), "E < 10")
        print(f"-- {sg} ms")
        print(s.sort_values(["day", "well", "stage"], key=lambda v: v.map(order) if v.name == "stage" else v).to_string(index=False))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 400)
    pd.set_option("display.max_columns", 60)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ["run", "show"]:
        {"run": run, "show": show}[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
