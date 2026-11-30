#!/usr/bin/env python
"""Round 10, extension attempt 2: a read-out that also sees a SINGLE second wave per event.

The default read-out pairs consecutive late peaks; with one late peak per event there is no pair (organoid well 12 at
eight months before the drug: 33 late peaks, 0 pairs). Here a late peak is paired with the trough since the peak
before it, late or not. Tested (a) on challenge wells with one wave per event - plateau, fixed latency, varying
latency, depth 0.4 and 0.2, Poisson trains; (b) on challenge wells with three waves, where the default pairing works,
to see what the change costs; (c) on the organoid recordings.

    python -I analysis/159_r10_first_pair.py
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netresp import challenge as ch, peaknull as pn, waves as wv  # noqa: E402
from netresp.config import project_path                         # noqa: E402

OUT = project_path("results", "round10")


def read(ca, cb, ev, seed, first_pair, sigmas=(2.0, 4.0)):
    na, nb = pn.Native(ca, ev), pn.Native(cb, ev)
    phi = pn.dispersions(np.asarray(cb, float), ev, sigmas)["private"]
    out = {}
    for sb in sigmas:
        rng = np.random.default_rng([seed, int(sb), int(first_pair)])
        r = pn.readout(na, nb, sb, rng, sims=40, first_pair=first_pair)
        ph = phi.get(sb, 1.0)
        b = pn.readout_baseline(na, nb, sb, rng, ph if np.isfinite(ph) and ph > 0 else 1.0, sims=60, first_pair=first_pair)
        out[int(10 * sb)] = {"pairs": r["pairs"], "same": r["contrast"], "other": r["other event"], "hump": b["hump"],
                             "label": pn.readout_label(r["contrast"], r["pairs"], r["other event"], b["hump"], b["hump hi"], other_peak=b["other event (peak-aligned)"])}
    return out


def synthetic(args):
    k, waves, sc, depth = args
    rng = np.random.default_rng([1000 + k, 99])
    rng.choice([2, 3, 4])
    density = float(np.exp(rng.uniform(np.log(0.5), np.log(8.0))))
    rec, _ = ch.challenge_well(1000 + k, sc, "poisson", waves=waves, density=density, depth=depth)
    a, b = wv.halves(wv.active(rec))
    rows = []
    for fp in (False, True):
        labs = {20: [], 40: []}
        pairs = {20: [], 40: []}
        for x, y in ((a, b), (b, a)):
            ca, cb = wv.binned(rec, x, 0.01).astype(float), wv.binned(rec, y, 0.01).astype(float)
            ev = pn.outer_events(ca)
            if len(ev) < 10:
                continue
            for sg, r in read(ca, cb, ev, 1000 + k, fp).items():
                labs[sg].append(r["label"])
                pairs[sg].append(r["pairs"])
        for sg in (20, 40):
            v = labs[sg]
            yes = len(v) == 2 and all(x in ("stable template", "event-specific") for x in v)
            rows.append({"well": k, "waves": waves, "version": sc, "depth": depth, "pairing": "late peak with the peak before it" if fp else "consecutive late peaks (default)", "sigma_ms": sg,
                         "statement": "abstain" if (len(v) < 2 or "not scorable" in v) else ("yes" if yes else "no"), "label": v[0] if len(set(v)) == 1 and v else "mixed", "pairs": float(np.sum(pairs[sg]))})
    return rows


def organoids():
    from netresp.io import external
    rows = []
    for day, wells in external.trujillo().items():
        for w, pair in wells.items():
            act = wv.active(pair["pre"])
            el = act if len(act) < 16 else [act[i] for i in np.linspace(0, len(act) - 1, 16).round().astype(int)]
            if len(el) < 12:
                continue
            a, b = wv.halves(el)
            for stage, rec in pair.items():
                for swap, (x, y) in enumerate(((a, b), (b, a))):
                    ca, cb = wv.binned(rec, x, 0.01).astype(float), wv.binned(rec, y, 0.01).astype(float)
                    ev = pn.outer_events(ca, drop_ends=False)
                    ev = ev[(ev[:, 0] >= 50) & (ev[:, 1] <= ca.shape[1] - 100)] if len(ev) else ev
                    if len(ev) < 4:
                        continue
                    for fp in (False, True):
                        for sg, r in read(ca, cb, ev, 7000 + int(w) + swap, fp).items():
                            rows.append({"day": day, "well": w, "group": rec.condition, "stage": stage, "swap": swap, "pairing": "first" if fp else "default", "sigma_ms": sg, "events": len(ev), **r})
    return pd.DataFrame(rows)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
    pd.set_option("display.max_columns", 40)
    jobs = [(k, waves, sc, depth) for k in range(24) for waves in (1, 3) for sc, depth in (("A", 0.0), ("B", 0.2), ("C", 0.2), ("B", 0.4), ("C", 0.4))]
    with ProcessPoolExecutor(6) as pool:
        t = pd.DataFrame([r for part in pool.map(synthetic, jobs) for r in part])
    t.to_csv(OUT / "e_first_pair_challenge.csv", index=False)
    print("== challenge wells (Poisson trains, 24 wells): wells called 'common rise' by the read-out on the other electrodes; A = plateau (should be 0), B / C = waves")
    t["what"] = t.version + np.where(t.depth > 0, " " + t.depth.astype(str), "")
    for waves, d in t.groupby("waves"):
        print(f"-- {waves} wave(s) per event")
        g = d.groupby(["pairing", "sigma_ms", "what"])
        tab = pd.DataFrame({"yes": g.statement.apply(lambda v: f"{int((v == 'yes').sum())}/{len(v)}"), "abstain": g.statement.apply(lambda v: int((v == "abstain").sum())), "pairs (median)": g.pairs.median()})
        print(tab.unstack("what").to_string())
        r = d[(d.statement == "yes") & d.version.isin(["B", "C"])]
        print(pd.crosstab([r.pairing, r.sigma_ms, r.version], r.label).to_string())
    o = organoids()
    o.to_csv(OUT / "e_first_pair_organoids.csv", index=False)
    print("\n== organoid recordings (Trujillo), bicuculline and control wells: pairs summed over the two halves; read-out same event / one hump (means); labels of the two halves")
    for sg in (20, 40):
        d = o[(o.sigma_ms == sg) & o.group.isin(["BIC", "control"])]
        g = d.groupby(["day", "well", "group", "stage", "pairing"], sort=False)
        tab = pd.DataFrame({"pairs": g.pairs.sum(), "same": g.same.mean().round(2), "other": g.other.mean().round(2), "hump": g.hump.mean().round(2), "labels": g.label.agg(lambda v: " / ".join(v))}).unstack("pairing")
        print(f"-- {sg} ms")
        print(tab.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
