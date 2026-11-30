#!/usr/bin/env python
"""Round 9, X1 + S1: human cortical organoids of Trujillo et al. 2019 - a published case in which bicuculline gives MORE
network events and takes the nested second peak away. Material the method was not developed on. (discovery)

  probe  The independent read-out of the round-8 review, recomputed with our own code (1-ms bins, Gaussian SD 20 ms;
         first peaks on one half of the 64 electrodes at >= 75 % of the largest and >= 0.5 spikes per ms, at least
         1 s apart; valley 140-280 ms and late peak 300-500 ms after it on that half; the other half read at these
         instants). Against results/round9/review_trujillo_*.csv (read as data).
  tool   The calibration of analysis/133, unchanged, on every well of both days before and after the drugs
         (controls and the other drugs included). Sixteen electrodes that were active before the drugs, evenly
         spaced over the array, eight per half, the same before and after - the detector's thresholds were set
         for six to eight electrodes. Events at the edge of the four-minute record are left out.
         Prediction written before the run (P6): well 12 at six months is flagged before the drug at 40 ms by the
         one-hump reference and not after it; outer starts rise in the four bicuculline well-days.
  rise   "Is there a chance of another wave, and is it taken?" (src/netresp/laterise.py) on the same halves.

    python -I analysis/135_r9_trujillo.py probe tool rise
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netresp import laterise as lr, peaknull as pn, waves as wv  # noqa: E402
from netresp.config import project_path                         # noqa: E402
from netresp.io import external                                 # noqa: E402

OUT = project_path("results", "round9")
SEED = 20261203


def probe() -> None:
    rows = []
    for day, wells in external.trujillo().items():
        for w, pair in wells.items():
            for stage, rec in pair.items():
                T = int(np.floor(1000 * rec.duration))
                x = np.zeros((2, T))
                for c in range(1, 65):
                    s = np.floor(rec.trains[f"{c:02d}"] * 1000.0 + 1e-9).astype(int)
                    np.add.at(x[(c - 1) % 2], s[(s >= 0) & (s < T)], 1)
                for split in (0, 1):
                    xa, xb = (x[0], x[1]) if split == 0 else (x[1], x[0])
                    a, b = gaussian_filter1d(xa, 20, truncate=2.5), gaussian_filter1d(xb, 20, truncate=2.5)
                    pk = find_peaks(a, height=max(a.max() * 0.75, 0.5), distance=1000)[0]
                    pk = pk[(pk > 500) & (pk + 800 < T)]
                    row = {"day": day, "well": w, "group": rec.condition, "stage": stage, "split": split, "events": len(pk)}
                    if len(pk):
                        late = 300 + np.array([np.argmax(a[p + 300:p + 501]) for p in pk])
                        vall = 140 + np.array([np.argmin(a[p + 140:p + 281]) for p in pk])
                        init = np.array([b[p - 25:p + 26].mean() for p in pk])
                        rise = b[pk + late] - b[pk + vall]
                        live = np.array([xa[p + 200:p + 281].mean() / max(xa[p - 25:p + 26].mean(), 1e-10) for p in pk])
                        row.update({"rise / first peak": rise.mean() / max(init.mean(), 1e-10), "alive 10 %": int((live >= 0.1).sum()), "alive 20 %": int((live >= 0.2).sum())})
                    rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "x_trujillo_probe.csv", index=False)
    u = t.pivot_table(index=["day", "well", "group"], columns="stage", values=["events", "rise / first peak"], aggfunc="mean")
    print("== the review's read-out recomputed (mean of the two electrode splits): first peaks and late rise / first peak, before -> after")
    for (day, w, g), r in u.iterrows():
        print(f"   {day} well {w:2d} {g:9s} events {r[('events', 'pre')]:5.1f} -> {r[('events', 'post')]:5.1f}   late rise {r[('rise / first peak', 'pre')]:+.3f} -> {r[('rise / first peak', 'post')]:+.3f}")
    d = t[(t.well == 12)]
    print("-- well 12, events still active 200-280 ms after the first peak (10 % | 20 % of the peak), per split: " + "; ".join(
        f"{r.day} {r.stage} split {r.split}: {r['alive 10 %']:.0f} | {r['alive 20 %']:.0f} of {r.events}" for _, r in d.iterrows()))
    ref = OUT / "review_trujillo_well_summary.csv"
    if ref.exists():
        e = pd.read_csv(ref)
        m = t.groupby(["day", "well", "stage"]).mean(numeric_only=True).reset_index().pivot(index=["day", "well"], columns="stage")
        cmp = pd.DataFrame({"events pre": m[("events", "pre")], "events post": m[("events", "post")], "rise pre": m[("rise / first peak", "pre")], "rise post": m[("rise / first peak", "post")]}).reset_index()
        cmp["day"] = cmp.day.astype(int)
        j = cmp.merge(e, left_on=["day", "well"], right_on=["date", "well"])
        print(f"-- against the review's table ({len(j)} well-days): events identical before {int(np.isclose(j['events pre'], j.pre_events).sum())}, after {int(np.isclose(j['events post'], j.post_events).sum())}; "
              f"largest difference in the late rise: before {np.nanmax(np.abs(j['rise pre'] - j.pre_independent_rise_fraction_main)):.4f}, after {np.nanmax(np.abs(j['rise post'] - j.post_independent_rise_fraction_main)):.4f}")


def chosen(rec_pre) -> list:
    act = wv.active(rec_pre)
    if len(act) < 16:
        return act
    return [act[i] for i in np.linspace(0, len(act) - 1, 16).round().astype(int)]


def events_inside(c: np.ndarray) -> np.ndarray:
    ev = pn.outer_events(np.asarray(c, float), drop_ends=False)
    return ev[(ev[:, 0] >= 50) & (ev[:, 1] <= c.shape[1] - 100)] if len(ev) else ev


def tool() -> None:
    rng = np.random.default_rng(SEED)
    det = pn.Detector()
    rows, rise = [], []
    for day, wells in external.trujillo().items():
        for w, pair in wells.items():
            el = chosen(pair["pre"])
            if len(el) < 12:
                continue
            halves = wv.halves(el)
            for stage, rec in pair.items():
                for swap, (a, b) in enumerate((halves, halves[::-1])):
                    ca, cb = wv.binned(rec, a, det.bin_s), wv.binned(rec, b, det.bin_s)
                    ev = events_inside(ca)
                    base = {"day": day, "age": rec.meta["age"], "well": w, "group": rec.condition, "stage": stage, "swap": swap, "minutes": rec.duration / 60.0}
                    for r in pn.calibrate_half(ca, cb, rng, pn.SIGMAS, det, 200, min_events=4, ev=ev):
                        rows.append({**base, **r})
                    rise.append({**base, "events": len(ev), **(lr.late_rise(ca, cb, ev, rng) if len(ev) >= 4 else {})})
        print(f"   {day}: done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "x_trujillo_tool.csv", index=False)
    pd.DataFrame(rise).to_csv(OUT / "x_trujillo_rise.csv", index=False)


def show() -> None:
    t = pd.read_csv(OUT / "x_trujillo_tool.csv")
    key = ["day", "well", "group", "stage"]
    g = t.groupby(key, sort=False)
    st = g.agg(events=("events", "mean"), starts=("starts per min", "mean")).reset_index()
    p = st.pivot(index=["day", "well", "group"], columns="stage", values="starts")
    print("\n== outer events per minute (mean of the two halves), before -> after")
    print("   " + "; ".join(f"{d} w{w} {gr}: {r.pre:.1f} -> {r.post:.1f}" for (d, w, gr), r in p.iterrows()))
    bic = p[p.index.get_level_values("group") == "BIC"]
    print(f"   bicuculline well-days with more outer events after: {int((bic.post > bic.pre).sum())} of {len(bic)}; control well-days: {int((p[p.index.get_level_values('group') == 'control'].post > p[p.index.get_level_values('group') == 'control'].pre).sum())} of {int((p.index.get_level_values('group') == 'control').sum())}")
    for sg in (20, 40, 80):
        d = t[(t.sigma_ms == sg)]
        ok = d[d.status == "ok"]
        u = ok.groupby(key, sort=False).agg(events=("events", "mean"), O=("O late", "mean"), E=("E late", "mean"), En=("E native late", "mean"), Ot=("O thin late", "mean"), Et=("E thin late", "mean"),
                                           same=("readout contrast", "mean"), other=("readout other event", "mean")).reset_index()
        for name, col in (("hump", "one hump: late"), ("thin", "thinned: late"), ("native", "native: late")):
            s = ok.groupby(key, sort=False)[col].agg(lambda v: v.iloc[0] if v.nunique() == 1 else "halves disagree").reset_index().rename(columns={col: name})
            u = u.merge(s, on=key)
        u["O/E hump"], u["O/E thin"], u["O/E native"] = u.O / u.E, u.Ot / u.Et, u.O / u.En
        print(f"\n-- filter SD {sg} ms, late peaks: reported O, expected E (one hump; thinned; native), statements (both halves), read-out on the other half (same event | other event)")
        print(u[["day", "well", "group", "stage", "events", "O", "E", "O/E hump", "hump", "O/E thin", "thin", "En", "O/E native", "native", "same", "other"]].round(2).to_string(index=False))
        missing = d[d.status != "ok"].groupby(key, sort=False).size()
        if len(missing):
            print("   not scored (fewer than 4 events inside the record): " + ", ".join(f"{k[0]} w{k[1]} {k[2]} {k[3]}" for k in missing.index))
    r = pd.read_csv(OUT / "x_trujillo_rise.csv")
    u = r.groupby(key, sort=False).mean(numeric_only=True).reset_index()
    cols = ["day", "well", "group", "stage", "events read", "still active (10 %)", "still active (20 %)", "late rise / first peak", "other event", "late rise, active (10 %)", "late rise, silent (10 %)",
            "with a rise, active (10 %)", "with a rise, silent (10 %)"]
    print("\n== is there a chance of another wave, and is it taken? (mean of the two halves; rise of the OTHER half from the valley to the late peak, as a share of its first peak)")
    print(u[[c for c in cols if c in u]].round(3).to_string(index=False))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
    pd.set_option("display.max_columns", 40)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ["probe", "tool", "show"]:
        {"probe": probe, "tool": tool, "rise": show, "show": show}[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
