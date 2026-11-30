#!/usr/bin/env python
"""Round 10, branch attempt 3: is the bias of the native reference in sparse rat wells caused by exchanging events of
unequal length - and does matching the length more tightly remove it? (discovery)

For the rat wells at baseline (and, as a check that nothing else moves, the control wells of the first mouse plate):
the matching of events weighs the log length with scale 0.2 (as before), 0.05 and 0.02. For each: the real late peak
count over the native expectation, and the self-check (a surrogate taken as the data against surrogates of itself),
three independent self-checks per half.

    python -I analysis/156_r10_rat_selfcheck.py run show
"""
from __future__ import annotations

import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netresp import peaknull as pn, waves as wv                 # noqa: E402
from netresp.config import project_path                         # noqa: E402

OUT = project_path("results", "round10")
SCALES = (0.2, 0.05, 0.02)


def m133():
    spec = importlib.util.spec_from_file_location("cal133", project_path("analysis", "133_r9_calibrate_wells.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def one(args):
    group, unit, rec, electrodes, seed = args
    det = pn.Detector()
    rows = []
    for swap, (a, b) in enumerate((wv.halves(electrodes), wv.halves(electrodes)[::-1])):
        c = wv.binned(rec, a, det.bin_s).astype(float)
        ev = pn.outer_events(c)
        if len(ev) < 10:
            continue
        dur = (ev[:, 1] - ev[:, 0]) * det.bin_s
        for scale in SCALES:
            rng = np.random.default_rng([seed, swap, int(1000 * scale)])
            na = pn.Native(c, ev, length_scale=scale)
            ref = na.expected(rng, (2.0, 4.0), det, 100)
            checks = [pn.native_self_check(na, rng, (2.0, 4.0), det, 60) for _ in range(3)]
            perm = na.permutations(rng)
            mismatch = float(np.median(np.abs(np.log(dur[perm] / dur[None, :])))) if perm is not None else np.nan
            for sb in (2.0, 4.0):
                o = float(na.count(na.real, sb, det)[1])
                so, se = float(np.mean([k[sb][0] for k in checks])), float(np.mean([k[sb][1] for k in checks]))
                rows.append({"group": group, "unit": unit, "swap": swap, "length scale": scale, "sigma_ms": int(10 * sb), "events": len(ev), "CV of event length": float(dur.std() / dur.mean()),
                             "median |ln length ratio| donor / event": mismatch, "O": o, "E": float(ref[sb][:, 1].mean()), "statement": pn.statement(o, ref[sb][:, 1]), "self O": so, "self E": se})
    return rows


def run() -> None:
    jobs = [j for j in m133().jobs() if j[0] in ("rat, baseline (all wells)", "mouse 1, control", "mouse 2, bicuculline")]
    with ProcessPoolExecutor(8) as pool:
        rows = [r for part in pool.map(one, jobs) for r in part]
    pd.DataFrame(rows).to_csv(OUT / "v_rat_selfcheck.csv", index=False)


def show() -> None:
    t = pd.read_csv(OUT / "v_rat_selfcheck.csv")
    t = t[(t.E >= 10) | (t.O >= 10)].copy()
    t["real O/E"] = t.O / t.E
    t["self-check"] = np.where(t["self E"] >= 10, t["self O"] / t["self E"], np.nan)
    t["off"] = np.abs(np.log(t["self-check"])) > np.log(1.1)
    print("== native reference with the length of the events matched more and more tightly (medians over scorable halves)")
    g = t.groupby(["group", "sigma_ms", "length scale"], sort=False)
    out = pd.DataFrame({"halves": g.size(), "length mismatch of donors": g["median |ln length ratio| donor / event"].median().round(3), "CV of event length": g["CV of event length"].median().round(2),
                        "real O/E": g["real O/E"].median().round(2), "self-check": g["self-check"].median().round(2), "self-check off by > 10 %": g["off"].sum(),
                        "halves 'more'": g["statement"].apply(lambda v: int((v == "more").sum())), "'more' with the self-check within 10 %": g.apply(lambda v: int(((v["statement"] == "more") & ~v["off"]).sum()))})
    print(out.sort_index(level=[0, 1], sort_remaining=False).to_string())
    print("\n== recordings (both halves scorable): stated 'more' in both halves, and of these with the self-check within 10 % in both halves")
    rows = {}
    for (grp, sg, sc), d in t.groupby(["group", "sigma_ms", "length scale"], sort=False):
        u = d.groupby("unit").agg(n=("statement", "size"), more=("statement", lambda v: (v == "more").all()), ok=("off", lambda v: not v.any()))
        u = u[u.n == 2]
        rows[(grp, sg, sc)] = {"recordings": len(u), "more": int(u.more.sum()), "more and self-check passed": int((u.more & u.ok).sum()), "self-check failed": int((~u.ok).sum())}
    print(pd.DataFrame(rows).T.sort_index(level=[0, 1], sort_remaining=False).to_string())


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
