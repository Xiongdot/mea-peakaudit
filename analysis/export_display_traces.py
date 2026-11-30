"""Export display-only traces from already analysed public recordings.

Usage: python analysis/export_display_traces.py
The raw data are read only. Output goes to results/work/paper/.
"""
import importlib.util
import pickle
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from netresp import calibrate, peaknull as pn, waves as wv
from netresp.io import external, tampere

from netresp.config import project_path  # noqa: E402

OUT = project_path("results", "paper")          # working copy of the frozen plotting inputs
DET = pn.Detector()


def hpsc():
    data = {}
    records = [tampere.load_stage("tampere_hpsc", stage) for stage in ("baseline","post")]
    well = "A8"
    length = 120 * 100
    stages = {}
    names = calibrate.choose(records[0][well], 6)
    channels = wv.halves(names)[0]
    for stage, recs in zip(("pre", "post"), records):
        c = wv.binned(recs[well], channels, .01)
        x = c.sum(0)
        ev = pn.outer_events(c)
        y = gaussian_filter1d(x.astype(float), 2)
        pk = DET.peaks(x, 2)
        keep = np.zeros(x.size, dtype=bool)
        for a, b in ev:
            keep[a:b+5] = True
        pk = pk[keep[pk]]
        stages[stage] = (c, y, ev, pk)

    def excerpt(start, stage):
        c, y, ev, pk = stages[stage]
        stop = start + length
        overlap = (ev[:,0] < stop) & (ev[:,1]+5 > start)
        events = ev[overlap]
        peaks = pk[(pk >= start) & (pk < stop)]
        return {"counts":c[:,start:stop], "rate":y[start:stop], "events":events-start, "peaks":peaks-start}

    for start in range(0,180000-length+1,12000):
        pre, post = [excerpt(start,stage) for stage in stages]
        starts = [(data["events"][:,0] >= 0).sum() for data in (pre,post)]
        peaks = [len(data["peaks"]) for data in (pre,post)]
        if starts[0] > starts[1] and peaks[0] < peaks[1]:
            break
    else:
        raise RuntimeError("No equal-length excerpt showing the paired pattern")
    print("hPSC",well,"start",start*.01,"starts",starts,"peaks",peaks)
    data["offset_s"]=start*.01
    for stage, example in zip(stages,(pre,post)):
        for key, arr in example.items():
            data[f"{stage}_{key}"] = arr
    np.savez_compressed(OUT / "hpsc_A8_display.npz", **data)


def load_thinning_module():
    path = PROJECT / "analysis" / "130_r9_thinning.py"
    spec = importlib.util.spec_from_file_location("frozen_thinning", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def thinning():
    from netresp.io.figshare import _parse
    from netresp.data import Recording
    mod = load_thinning_module()
    cache = PROJECT / "cache" / "figshare_wells.pkl"
    if cache.exists():
        with cache.open("rb") as stream:
            raw = pickle.load(stream)[17]
    else:
        raw = _parse(17)
    trains = raw["A1"]
    t0 = min(t[0] for well in raw.values() for t in well.values() if t.size)
    t1 = max(t[-1] for well in raw.values() for t in well.values() if t.size)
    rec = Recording("figshare", "17|A1", "single", "Control", trains, t0, t1, {})
    c = mod.bins900(rec)
    windows = mod.review_windows(c[::2])
    pooled = c[1::2].sum(0)
    rng = np.random.default_rng(32091)
    smooth = gaussian_filter1d(pooled.astype(float), 2)
    scaled = .5 * smooth
    retained = gaussian_filter1d(rng.binomial(pooled, .5).astype(float), 2)
    traces = np.stack((smooth, scaled, retained))
    for left, right in windows:
        if not 154 <= right - left <= 300:
            continue
        loc = [find_peaks(x[left:right], height=1.5, prominence=1, distance=8)[0] for x in traces]
        if len(loc[2]) >= max(len(loc[1])+3, len(loc[0])+2):
            print("thinning excerpt", left, right, [len(x) for x in loc])
            np.savez_compressed(OUT / "mouse_A1_display.npz", time=np.arange(right-left)*.01,
                                traces=traces[:,left:right], start_bin=left,
                                peaks_full=loc[0], peaks_scaled=loc[1], peaks_retained=loc[2])
            return
    raise RuntimeError("No illustrative event found with the display-only seed")


def organoid():
    pair = external.trujillo()["161217"][12]
    names = calibrate.choose(pair["pre"], 8)
    groups = wv.halves(names)
    output = {}
    offsets = np.arange(-15, 61)
    for stage, rec in pair.items():
        for swap, (a, b) in enumerate((groups, groups[::-1])):
            ca, cb = [wv.binned(rec, names, .01).astype(float) for names in (a, b)]
            windows = pn.outer_events(ca, drop_ends=False)
            windows = windows[(windows[:,0]>=50)&(windows[:,1]<=ca.shape[1]-100)]
            sa, sb = [gaussian_filter1d(c.sum(0), 2) for c in (ca, cb)]
            peak = [left+int(np.argmax(sa[left:right])) for left,right in windows]
            for clock, ref in (("peak", peak), ("onset", windows[:,0]+5)):
                ref = np.asarray(ref)
                lo = np.array([14+np.argmin(sa[t+14:t+29]) for t in ref])
                hi = np.array([30+np.argmax(sa[t+30:t+51]) for t in ref])
                assert np.all(ref[:,None]+offsets < sb.size)
                curves = sb[ref[:,None]+offsets]
                values = sb[ref+hi] - sb[ref+lo]
                for k, val in {"trials":curves, "lo":lo, "hi":hi, "delta":values}.items():
                    output[f"{stage}_{swap}_{clock}_{k}"] = val
                print(stage, swap, clock, len(curves), round(values.mean(), 3))
    np.savez_compressed(OUT / "organoid_w12_display.npz", t=offsets*.01, **output)


if __name__ == "__main__":
    hpsc()
    thinning()
    organoid()

