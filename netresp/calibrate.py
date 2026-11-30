"""One entry for the calibration read-out of a recording:

    python -m netresp.calibrate spikes.csv --duration 900 --out result_dir

`spikes.csv` has the columns `time_s` and `channel`; optional `recording` (several recordings in one file) and
`condition` (a label carried through; with two recordings of the same `unit` column the second is also given
relative to the first). `--duration` is the recorded time in seconds (or a column `duration_s`).

For every recording three things are reported (after the round-8 review):

  1  starts   independent network events per minute, with the range when the joining gap is 0.5, 1 or 2 s and when
              any one electrode is left out;
  2  peaks    for every filter width: peaks the detector reports inside the events (O), the number expected with one
              rise and fall per event (E) with a 95 % interval, O - E, the number of events scored, O / E when E is
              at least 10 - for three references (see `netresp.peaknull`): one hump; one hump after random deletion
              to a quarter of the spikes; whole electrode traces from other events - and a statement that is made
              only when both halves of the electrodes agree;
  3  others   what the electrodes that did NOT choose the peaks do at the late peaks and troughs, for the same event
              and for another event.

The detector's thresholds (height 1.5, prominence 1.0 spikes per 10-ms bin) were set for six to eight electrodes, so
at most `--per-half` (default 8) electrodes per half are used, evenly spaced over the active ones.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pandas as pd

from . import peaknull as pn, waves as wv
from .data import Recording

REFS = (("one hump", "one hump: late", "O late", "E late"), ("thinned", "thinned: late", "O thin late", "E thin late"), ("native", "native: late", "O segments late", "E native late"))


def choose(rec: Recording, per_half: int = 8, min_rate: float = 0.1) -> List[str]:
    act = wv.active(rec, min_rate=min_rate)
    if len(act) <= 2 * per_half:
        return act
    return [act[i] for i in np.linspace(0, len(act) - 1, 2 * per_half).round().astype(int)]


def starts(rec: Recording, electrodes: Sequence[str], bin_s: float = 0.010) -> dict:
    c = wv.binned(rec, list(electrodes), bin_s).astype(float)
    minutes = rec.duration / 60.0
    out = {f"starts per min, gap {g:g} s": len(pn.outer_events(c, gap_bins=int(round(g / bin_s)), drop_ends=False)) / minutes for g in (0.5, 1.0, 2.0)}
    loo = [len(pn.outer_events(np.delete(c, k, axis=0), drop_ends=False)) / minutes for k in range(c.shape[0])] if c.shape[0] > 3 else []
    out["one electrode left out: lowest"], out["one electrode left out: highest"] = (min(loo), max(loo)) if loo else (np.nan, np.nan)
    return out


def calibrate_recording(rec: Recording, per_half: int = 8, sigmas: Sequence[float] = pn.SIGMAS, sims: int = 200, seed: int = 1, min_events: int = 10,
                        self_check: bool = True) -> pd.DataFrame:
    """One row per half of the electrodes and filter width."""
    rng = np.random.default_rng(seed)
    chk = np.random.default_rng([seed, 104729]) if self_check else None    # its own stream: the other numbers do not depend on it
    extra = np.random.default_rng([seed, 130003])                           # read-out baseline and band of the thinned reference: its own stream too
    det = pn.Detector()
    el = choose(rec, per_half)
    halves = wv.halves(el)
    base = {"recording": rec.unit, "condition": rec.condition, "minutes": rec.duration / 60.0, "electrodes used": len(el), **(starts(rec, el) if len(el) >= 4 else {})}
    rows = []
    for swap, (a, b) in enumerate((halves, halves[::-1])):
        if len(a) < 3 or len(b) < 3:
            rows.append({**base, "half": swap, "status": "too few electrodes"})
            continue
        for r in pn.calibrate_half(wv.binned(rec, a, det.bin_s), wv.binned(rec, b, det.bin_s), rng, sigmas, det, sims, min_events=min_events, self_check=chk, extra_rng=extra):
            rows.append({**base, "half": swap, **r})
    t = pd.DataFrame(rows)
    if "native self-check E late" in t:                               # ruling of the round-9 review: where the self-check fails, the native branch abstains
        off = t["native self-check: late"].isin(["more", "fewer"])        # the surrogate taken as the data is itself stated more or fewer than its surrogates
        t["native: late (as computed)"] = t["native: late"]
        t.loc[off, "native: late"] = "abstained (self-check)"
    return t


SELF_CHECK_TOLERANCE = 0.10


def agreed(v: pd.Series) -> str:
    v = v.astype(str)
    return v.iloc[0] if v.nunique() == 1 else "halves disagree (" + " / ".join(v) + ")"


def summary(t: pd.DataFrame) -> str:
    """The three lines per recording, as text."""
    lines = []
    for name, d in t.groupby("recording", sort=False):
        f = d.iloc[0]
        lines.append(f"recording {name}" + (f" [{f['condition']}]" if isinstance(f.get("condition"), str) and f["condition"] else "") + f": {f['minutes']:.1f} min, {int(f['electrodes used'])} electrodes used")
        if "starts per min, gap 1 s" in d:
            lines.append(f"  1 starts   {f['starts per min, gap 1 s']:.2f} events per min (gap 0.5 s: {f['starts per min, gap 0.5 s']:.2f}; 2 s: {f['starts per min, gap 2 s']:.2f}; "
                         f"one electrode left out: {f['one electrode left out: lowest']:.2f}-{f['one electrode left out: highest']:.2f})")
        ok = d[d.get("status", "") == "ok"] if "status" in d else d.iloc[0:0]
        if not ok.empty and "active time (s)" in ok:
            q = ok[ok.sigma_ms == ok.sigma_ms.min()]
            n, act, pk = q["events"].mean(), q["active time (s)"].mean(), q["O"].mean()
            if n > 0 and act > 0:
                lines.append(f"             on the halves: {n / f['minutes']:.2f} starts per min x {act / n:.2f} s per start x {pk / act:.2f} peaks per s of event = {pk / f['minutes']:.1f} peaks per min "
                             f"({int(q.sigma_ms.iloc[0])} ms; compare the three factors between conditions, not only their product)")
        if ok.empty:
            lines.append("  2 peaks    not scored: " + ", ".join(sorted(set(d["status"].astype(str)))))
            continue
        for sg, q in ok.groupby("sigma_ms", sort=True):
            parts = []
            for label, col, o, e in REFS:
                if col not in q:
                    continue
                O, E = q[o].mean(), q[e].mean()
                lo, hi = q[e + " lo"].mean(), q[e + " hi"].mean()
                if label == "thinned" and "thinned (unit): late" in q:   # band in the unit of the observation (mean of 20 thinnings of one record)
                    col, lo, hi = "thinned (unit): late", q["E thin late lo (unit)"].mean(), q["E thin late hi (unit)"].mean()
                parts.append(f"{label}: O {O:.0f}, E {E:.1f} [{lo:.0f}, {hi:.0f}], O-E {O - E:+.0f}" + (f", O/E {O / E:.2f}" if E >= 10 else ", E below 10: no ratio") + f" -> {agreed(q[col])}")
            if "native self-check E late" in q and q["native self-check E late"].mean() >= 10:
                r = q["native self-check O late"].mean() / q["native self-check E late"].mean()
                parts.append(f"native self-check: O/E {r:.2f}" + (" (a surrogate is itself stated " + "/".join(sorted(set(q["native self-check: late"]) & {"more", "fewer"})) + " than its surrogates: the native reference is biased on this recording and its statement is withheld)"
                                                                 if q["native self-check: late"].isin(["more", "fewer"]).any() else ""))
            lines.append(f"  2 peaks    {int(sg):3d} ms, {q['events'].mean():.0f} events, late peaks | " + " | ".join(parts))
            if "readout contrast" in q and q["readout contrast"].notna().any():
                line = (f"  3 others   {int(sg):3d} ms: read-out at late peaks minus troughs, same event {q['readout contrast'].mean():+.2f}; other event {q['readout other event'].mean():+.2f} "
                        f"[{q['readout other lo'].mean():+.2f}, {q['readout other hi'].mean():+.2f}]")
                if "readout hump" in q:
                    if "readout other event (peak-aligned)" in q:
                        line += f", aligned at the main peak {q['readout other event (peak-aligned)'].mean():+.2f}"
                    line += (f"; one hump {q['readout hump'].mean():+.2f} [{q['readout hump lo'].mean():+.2f}, {q['readout hump hi'].mean():+.2f}]; {q['readout pairs'].sum():.0f} peak-trough pairs "
                             f"({' / '.join(str(int(v)) for v in q['readout pairs'])} per half); difference {q['readout difference'].mean():.2f} over a level of {q['readout level'].mean():.2f} spikes per bin"
                             f" -> {agreed(q['readout label'])}")
                else:
                    line += f"; {q['readout pairs'].mean():.0f} peak-trough pairs"
                lines.append(line)
            elif "readout label" in q:
                lines.append(f"  3 others   {int(sg):3d} ms: no late peak-trough pair on the locating electrodes -> not scorable")
    return "\n".join(lines)


def read_csv(path: Path, duration: float | None) -> List[Recording]:
    t = pd.read_csv(path)
    if not {"time_s", "channel"} <= set(t.columns):
        raise SystemExit("the file needs the columns time_s and channel")
    if "recording" not in t:
        t["recording"] = path.stem
    recs = []
    for name, d in t.groupby("recording", sort=False):
        dur = float(d["duration_s"].iloc[0]) if "duration_s" in d else duration
        if dur is None:
            raise SystemExit("give --duration (seconds) or a column duration_s")
        trains = {str(ch): np.sort(g["time_s"].to_numpy(float)) for ch, g in d.groupby("channel")}
        recs.append(Recording("user", str(name), "single", str(d["condition"].iloc[0]) if "condition" in d else "", trains, 0.0, dur, {}))
    return recs


def settings_from(path: Path) -> dict:
    """Command-line defaults from the `calibrate` block of a parameter file."""
    import yaml
    block = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).get("calibrate", {})
    keys = {"per_half": "per_half", "draws": "draws", "seed": "seed", "min_events": "min_events"}
    out = {arg: block[key] for key, arg in keys.items() if key in block}
    if "sigmas_ms" in block:
        out["sigmas_ms"] = ",".join(str(v) for v in block["sigmas_ms"])
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m netresp.calibrate", description="Reported peaks against the peaks expected with one rise and fall per network event.")
    ap.add_argument("spikes", type=Path)
    ap.add_argument("--duration", type=float, default=None, help="recorded time in seconds")
    ap.add_argument("--out", type=Path, default=Path("calibration_out"))
    ap.add_argument("--per-half", type=int, default=8)
    ap.add_argument("--sigmas-ms", default="10,20,40,80")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-self-check", action="store_true", help="skip the self-check of the native reference")
    ap.add_argument("--min-events", type=int, default=10, help="recordings with fewer events on a half are not scored (default 10; the four-minute organoid recordings of the paper were run with 4)")
    ap.add_argument("--config", type=Path, default=None, help="YAML file with a fixed parameter set (configs/*.yaml); options given on the command line take precedence")
    pre, _ = ap.parse_known_args(argv)
    if pre.config is not None:
        ap.set_defaults(**settings_from(pre.config))
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sig = tuple(float(s) / 10.0 for s in a.sigmas_ms.split(","))
    a.out.mkdir(parents=True, exist_ok=True)
    tables = [calibrate_recording(r, a.per_half, sig, a.draws, a.seed + k, min_events=a.min_events, self_check=not a.no_self_check) for k, r in enumerate(read_csv(a.spikes, a.duration))]
    t = pd.concat(tables, ignore_index=True)
    t.to_csv(a.out / "calibration.csv", index=False)
    text = summary(t)
    (a.out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
