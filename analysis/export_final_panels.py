"""Rebuild the display inputs of Figs. 2, 3 and 4a from the raw recordings: the traces of one example event each and,
for Fig. 3, the model draws of the DIV18 A4 example with the seeds of the census.

    python analysis/export_final_panels.py [thin] [method] [benchmark]

All output is written to results/work/paper/ (the frozen copies in results/frozen/paper/ are not touched).
"""
from contextlib import contextmanager
import importlib.util
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from netresp import calibrate, challenge, peaknull as pn, waves
from netresp.io import figshare

from netresp.config import project_path  # noqa: E402

OUT = project_path("results", "paper")          # working copy of the frozen plotting inputs
DET = pn.Detector()
SB = 2.0


def module(filename):
    spec = importlib.util.spec_from_file_location("round_script", PROJECT / "analysis" / filename)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def write(event, name):
    np.savez_compressed(OUT / name, **event)


def thinning(records):
    old = module("130_r9_thinning.py")
    rec = next(r for r in records if r.unit == "17|A1")
    channels = old.bins900(rec)
    windows = old.review_windows(channels[::2])
    c = channels[1::2]
    rng = np.random.default_rng(32091)
    retained = rng.binomial(c, .5)
    full = gaussian_filter1d(c.sum(0).astype(float), SB)
    sm = [full, .5*full, gaussian_filter1d(retained.sum(0).astype(float), SB)]
    for left, right in windows:
        if not 154 <= right-left <= 300:
            continue
        traces = np.stack([x[left:right] for x in sm])
        peaks = [find_peaks(x, height=1.5, prominence=1, distance=8)[0] for x in traces]
        if len(peaks[2]) >= max(len(peaks[1])+3, len(peaks[0])+2):
            print("thinning", int(left), int(right), [len(x) for x in peaks], flush=True)
            write(dict(time=np.arange(right-left)*.01,traces=traces,start_bin=left,
                       original=c[:,left:right],retained=retained[:,left:right],
                       p0=peaks[0],p1=peaks[1],p2=peaks[2]),"fig2_thinning.npz")
            return
    raise ValueError("No display event passes the registered selection rule")


@contextmanager
def capture():
    """Retain the underlying draws without changing either method's random stream."""
    counts, baselines = [], []
    original_count = pn.expected_parametric
    original_baseline = pn.readout_baseline
    original_contrast = pn._contrast

    def count(layout, late, phi, sb, rng, det=DET, sims=200):
        if sb == SB and sims == 200:
            # Clone the current RNG for a few illustrative draws, leaving the original untouched.
            look = np.random.default_rng()
            look.bit_generator.state = rng.bit_generator.state
            sample = np.array([gaussian_filter1d(pn.draw(look, layout, np.clip(phi,.2,4)),SB)
                               for _ in range(3)])
        result = original_count(layout, late, phi, sb, rng, det, sims)
        if sb == SB and sims == 200:
            counts.append((result[:,1],sample))
        return result

    def baseline(na, nb, sb, rng, phi_b=1.0, det=DET, sims=100, first_pair=False):
        values = []
        def contrast(*args, **kwargs):
            value,pairs = original_contrast(*args, **kwargs)
            values.append(value)
            return value,pairs
        with patch.object(pn, "_contrast", contrast):
            result = original_baseline(na, nb, sb, rng, phi_b, det, sims, first_pair)
        if sb == SB:
            baselines.append(np.asarray(values[1:sims+1]))
        return result

    with patch.object(pn,"expected_parametric",count), patch.object(pn,"readout_baseline",baseline):
        yield counts,baselines


def event_arrays(rec, el, swap=0):
    a,b=waves.halves(el)
    if swap:
        a,b=b,a
    ca,cb=[waves.binned(rec, g, .01).astype(float) for g in (a,b)]
    ev=pn.outer_events(ca)
    na,nb=[pn.Native(c,ev) for c in (ca,cb)]
    af,bf=[gaussian_filter1d(x.real,SB) for x in (na,nb)]
    bm=gaussian_filter1d(pn.hump_means(nb),SB)
    pk=DET.of_smooth(af)
    pk=pk[na.late[pk]]
    return ca,cb,ev,na,af,bf,bm,pk


def event_pairs(af, pk, na, idx):
    local=pk[na.rec[pk]==idx]
    valid=[(a,a+1+int(np.argmin(af[a+1:b])),b) for a,b in zip(local[:-1],local[1:]) if b-a>=2]
    return np.array(valid,dtype=int).reshape(-1,3)


def method():
    f=pd.read_csv(project_path("results", "round10", "k_calibration_r10.csv"))
    f=f[(f.sigma_ms==20)&f.group.eq("mouse 2, bicuculline")].copy()
    f["margin"]=f["readout contrast"]-np.maximum(f["readout hump hi"],f["readout hump"]+.10)
    both=f.groupby("unit")["margin"].min()
    candidates=both[both>0].index
    one=f[f.unit.isin(candidates)&f.swap.eq(0)].copy()
    one["count_gap"]=(one["O late"]/one["E late"]-1).abs()
    well=one.sort_values(["count_gap","unit"]).iloc[0].unit
    frozen=f[f.unit.eq(well)].sort_values("swap")
    script=module("154_r10_rerun_wells.py")
    job=next(x for x in script.m133().jobs() if x[1]==well)
    group,unit,rec,el,seed=job
    print("fig3 replay",unit,flush=True)
    with capture() as (counts, baselines):
        rows=script.one(job)
    rows=pd.DataFrame(rows).query("sigma_ms == 20").sort_values("swap")
    check=["O late","E late","E late lo","E late hi","readout contrast","readout hump",
           "readout hump lo","readout hump hi","readout pairs"]
    assert np.allclose(rows[check],frozen[check],rtol=1e-7,atol=1e-8)
    counts=[next(item for item in counts if np.isclose(item[0].mean(),expected)) for expected in rows["E late"]]
    assert len(baselines)==2 and all(len(x)==100 for x in baselines), [len(x) for x in baselines]
    ca,cb,ev,na,af,bf,bm,pk=event_arrays(rec,el)
    for j,(l,r) in enumerate(ev):
        pairs=event_pairs(af,pk,na,j)
        if not 125 <= r-l <= 360 or len(pairs)<3:
            continue
        value=(bf[pairs[:,[0,2]]].mean(1)-bf[pairs[:,1]])-(bm[pairs[:,[0,2]]].mean(1)-bm[pairs[:,1]])
        best=int(np.argmax(value))
        if value[best] > 2:
            break
    else:
        raise RuntimeError("No displayed event with a clear held-out contrast")
    native_idx=np.flatnonzero(na.rec==j)
    layout_idx=10+sum(int(e-s)+40 for s,e in ev[:j])
    params=counts[0][1][:,layout_idx:layout_idx+r-l]
    where=pairs[best]-native_idx[0]
    assert np.all((where>=0)&(where<r-l))
    print(unit,"event",j+1,"counts",rows[["O late","E late"]].values.tolist(),
          "readout",rows[["readout contrast","readout hump"]].values.tolist(),flush=True)
    write(dict(well=well,event=j+1,start_bin=l,raw=ca[:,l:r].sum(0),countfit=pn.one_hump(ca[:,l:r].sum(0)),
               count_hists=np.stack([v[0] for v in counts]), sampled=params, a=af[native_idx],
               b=bf[native_idx], bfit=bm[native_idx], pair=where, nulls=np.stack(baselines),
               observed=rows["O late"].to_numpy(), contrast=rows["readout contrast"].to_numpy(),
               pairs=rows["readout pairs"].to_numpy()),"fig3_method.npz")


def benchmark(records):
    f=pd.read_csv(project_path("results", "round10", "d_challenge_real.csv")).query("sigma_ms == 20")
    base=f[f.version.eq("untouched")&f["other half"].eq("no")]
    candidates=[]
    for unit in base[base.background.str.startswith("Figshare")].well:
        d=f.loc[f.well.eq(unit)]
        a=d.loc[d.version.eq("A")].iloc[0]
        b=d.loc[d.version.eq("B")&d.depth.eq(.4)].iloc[0]
        if a["peaks per min"]=="yes" and a["other half"]=="no" and b["other half"]=="yes":
            candidates.append((float(b["excess over hump"]),unit))
    if not candidates:
        raise RuntimeError("No recorded background with the required pattern")
    _, unit=sorted(candidates,reverse=True)[0]
    control=[rec for rec in records if rec.condition!="BIC"]
    ix,rec=next((ix,r) for ix,r in enumerate(control) if r.unit==unit)
    seed=5000+ix
    el=calibrate.choose(rec,8)
    plate, _=challenge.write_tail(rec,el,"A",seed,depth=0.)
    wave, _=challenge.write_tail(rec,el,"B",seed,depth=.4)
    dataset=[rec,plate,wave]
    print("fig4 replay",unit,"seed",seed,flush=True)
    traces=[event_arrays(r,el) for r in dataset]
    pooled=waves.binned(rec,el,.01)
    ev=pn.outer_events(pooled)
    population=gaussian_filter1d(pooled.sum(0).astype(float),SB)
    a0,b0=waves.halves(el)
    for index,(l,r) in enumerate(ev):
        p=l+int(np.argmax(population[l:r]))
        start=p-35
        stop=p+175
        if start<0 or stop>population.size:
            continue
        # The same original clock is used for all three displayed versions.
        # Select a window with readable within-event pairs in both modified versions.
        chosen=[]
        for ca,cb,windows,n,af,bf,bm,pk in traces[1:]:
            hit=np.flatnonzero((windows[:,0] <= p+35)&(windows[:,1] >= p+115))
            if len(hit)!=1:
                break
            i=int(hit[0])
            ids=np.flatnonzero(n.rec==i)
            pairs=event_pairs(af,pk,n,i)
            absolute=pairs-ids[0]+windows[i,0]
            restricted=(absolute[:,0]>=p+35)&(absolute[:,2]<=p+145)
            if not restricted.any():
                break
            value=(bf[pairs[:,[0,2]]].mean(1)-bf[pairs[:,1]])-(bm[pairs[:,[0,2]]].mean(1)-bm[pairs[:,1]])
            allowed=np.flatnonzero(restricted)
            choice=allowed[int(np.argmin(abs(value[allowed])))] if len(chosen)==0 else allowed[int(np.argmax(value[allowed]))]
            if (len(chosen)==0 and abs(value[choice])>0.55) or (len(chosen)==1 and value[choice]<1.0):
                break
            model=np.full(stop-start,np.nan)
            src0=max(start,windows[i,0]);src1=min(stop,windows[i,1])
            model[src0-start:src1-start]=bm[ids[src0-windows[i,0]:src1-windows[i,0]]]
            chosen.append((absolute[choice]-start,model))
        if len(chosen)==2:
            break
    else:
        raise RuntimeError("No joint example passed the trace display criteria")
    def smooth(x):
        return gaussian_filter1d(x.sum(0).astype(float),SB)[start:stop]
    a,b=[np.stack([smooth(v[k]) for v in traces]) for k in (0,1)]
    # Use the exact event-layout version on the marked held-out samples.
    bfit=np.array([m for _,m in chosen])
    for j in (1,2):
        ca,cb,windows,n,af,bf,bm,pk=traces[j]
        i=int(np.flatnonzero((windows[:,0]<=p+35)&(windows[:,1]>=p+115))[0])
        ids=np.flatnonzero(n.rec==i)
        src0=max(start,windows[i,0]);src1=min(stop,windows[i,1])
        sel=ids[src0-windows[i,0]:src1-windows[i,0]]
        a[j,src0-start:src1-start]=af[sel]
        b[j,src0-start:src1-start]=bf[sel]
    add=np.stack([gaussian_filter1d((waves.binned(v,el,.01)-pooled).sum(0).astype(float),SB)[start:stop] for v in dataset])
    pairs=np.array([v for v,_ in chosen])
    print(unit,"event",index+1,"start bin",start,"pairs",pairs.tolist(),flush=True)
    write(dict(well=unit,event=index+1,start_bin=start,time=(np.arange(stop-start)-35)*.01,
               a=a,b=b,bfit=bfit,added=add,pairs=pairs),"fig4_challenge.npz")


if __name__=="__main__":
    tasks=sys.argv[1:] or ["thin","method","benchmark"]
    if any(t in tasks for t in ["thin","benchmark"]):
        records=figshare.load()
    if "thin" in tasks:
        thinning(records)
    if "benchmark" in tasks:
        benchmark(records)
    if "method" in tasks:
        method()

