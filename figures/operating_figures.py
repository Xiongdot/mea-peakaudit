"""Cross-segment sensitivity, operating points, and published-rule audit."""
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from figure_components import DATA, INK, BLUE, TEAL, GREY, LIGHT, ax_at, title, save, plt

from figure4_decisions import PREPARATIONS, PREP_COLORS, PREP_MARKERS, recorded_margins


def plot_roughness(f):
    title(f,.505,.420,"d","Roughness and thinning across segments")
    data=pd.read_csv(DATA/"v_crosstime.csv")
    keys=["plate","unit","group"]
    checks=[(-.70,-.55,45),(-.78,-.59,46)]
    for direction in range(2):
        train=data.loc[data.time.eq(direction),keys+["rough","rate"]]
        test=data.loc[data.time.eq(1-direction),keys+["fold","O"]]
        merged=train.merge(test,on=keys,validate="one_to_one")
        keep=merged.loc[np.isfinite(merged.rough) & np.isfinite(merged.fold) & merged.O.ge(5) & merged.fold.gt(0)]
        strata=[keep.plate,keep.group]
        score=keep.groupby(["plate","group"])[["rough","fold","rate"]].rank(pct=True)
        score-=score.groupby(strata).transform("mean")
        xy=score[["rough","fold"]].to_numpy()
        rate=score.rate.to_numpy()
        residual=xy-rate[:,None]*(rate@xy)[None,:]/(rate@rate)
        rho=np.corrcoef(xy.T)[0,1]
        partial=np.corrcoef(residual.T)[0,1]
        assert (round(rho,2),round(partial,2),len(keep))==checks[direction]
        a=ax_at(f,.587+.208*direction,.112,.164,.235)
        a.axvline(0,color=GREY,ls=(0,(2,2)),lw=.50,zorder=0)
        a.axhline(0,color=GREY,ls=(0,(2,2)),lw=.50,zorder=0)
        a.scatter(xy[:,0],xy[:,1],c=BLUE if direction==0 else TEAL,s=10,lw=0,alpha=.71)
        a.set(xlim=(-.58,.58),ylim=(-.58,.58),xticks=[-.4,0,.4],yticks=[-.4,0,.4])
        a.tick_params(labelsize=8.15,pad=1.8)
        a.set_title(f"Segment {direction+1} → {2-direction}",fontsize=8.55,pad=5)
        a.text(.045,.96,fr"$r = {rho:.2f}$" + f"  (n = {len(keep)})",transform=a.transAxes,ha="left",va="top",fontsize=8.45,
               bbox={"fc":"white","ec":"none","pad":.72,"alpha":.94})
        if direction:
            a.set_yticklabels([])
        else:
            a.set_ylabel("Thinning-response rank",fontsize=8.3,labelpad=3)
    f.text(.775,.035,"Roughness rank",ha="center",va="center",fontsize=8.55)


def operating():
    """Show scored outcomes, then link baseline spike density to evidence on the same versions."""
    real = recorded_margins()
    shallow = real.loc[real.depth.eq(.2)]
    plateau = real.loc[real.depth.eq(0)]
    syn = pd.read_csv(DATA / "d_challenge_synthetic.csv")
    syn = syn.loc[syn.version.isin(["A","B","C"])]
    f = plt.figure(figsize=(7.15,3.04))
    title(f,.017,.953,"a","Synthetic waves by depth")
    title(f,.375,.953,"b","Shallow waves on recorded backgrounds")

    ax = ax_at(f,.108,.244,.237,.550)
    positions = [(5.25,4.62),(3.40,2.77),(1.55,.92)]
    outcome_colors = [TEAL, "#e2e7e9", "#f3f5f5"]
    test = {20: [(54,31),(119,18),(144,0)], 40: [(60,78),(84,60),(120,24)]}
    for i,(depth,ys) in enumerate(zip([.1,.2,.4],positions)):
        ax.text(-.20,np.mean(ys),str(depth),transform=ax.get_yaxis_transform(),
                ha="right",va="center",fontsize=8.2,fontweight="bold")
        for sigma,y in zip((20,40),ys):
            call = syn.loc[syn.sigma_ms.eq(sigma)&syn.depth.eq(depth),"other half"]
            counts = [int(call.eq(k).sum()) for k in ["yes","abstain","no"]]
            assert len(call)==144 and tuple(counts[:2])==test[sigma][i]
            left=0
            for j,n in enumerate(counts):
                if n:
                    ax.barh(y,100*n/144,left=left,height=.43,color=outcome_colors[j],
                            edgecolor=("#929ea4" if j else "white"),linewidth=.42,
                            hatch="/" if j==1 else "",zorder=3)
                left+=100*n/144
            ax.text(-.04,y,str(sigma),transform=ax.get_yaxis_transform(),ha="right",va="center",
                    color=INK,fontsize=7.6)
    ax.set(xlim=(0,100),ylim=(.25,5.86),yticks=[],xticks=[0,25,50,75,100],xlabel="Matched versions (%)")
    ax.xaxis.label.set_size(8.65)
    ax.tick_params(axis="x",labelsize=8.2,pad=2.3)
    ax.spines["left"].set_visible(False)
    ax.text(-.20,1.045,"Depth",transform=ax.transAxes,ha="right",fontsize=8.1,color=INK)
    ax.text(-.04,1.045,"ms",transform=ax.transAxes,ha="right",fontsize=8.1,color=INK)
    ax.grid(axis="x",color=LIGHT,lw=.60,zorder=0)
    f.legend(handles=[Patch(fc=c,ec=("none" if i==0 else "#929ea4"),lw=.43,hatch="/" if i==1 else "",label=l)
                      for i,(c,l) in enumerate(zip(outcome_colors,("Positive","Abstain","Negative")))],
             loc="center left",bbox_to_anchor=(.055,.043),frameon=False,ncol=3,fontsize=8.1,
             handlelength=1.01,handletextpad=.36,columnspacing=.65,borderpad=0)

    observed=shallow.margin.dropna()
    low=min(-.12, observed.min()-.03)
    high=max(.23, observed.max()+.03)
    span=high-low
    unscored_y=low-.17*span
    split_line=low-.074*span
    ticks=MaxNLocator(nbins=4).tick_values(low,high)
    ticks=ticks[(ticks>=low)&(ticks<=high)]
    if ticks.min() >= 0:
        ticks=np.insert(ticks,0,-.10)
    summary=[]
    for i,sigma in enumerate((20,40)):
        ax = ax_at(f,.483+.255*i,.337,.226,.471)
        d = shallow.loc[shallow.sigma_ms.eq(sigma)]
        p = plateau.loc[plateau.sigma_ms.eq(sigma)]
        assert len(d)==94 and len(p)==47
        assert (d.call.eq("yes").sum(),p.call.eq("yes").sum()) == ((50,0) if sigma==20 else (87,5))
        ax.set(xscale="log",xlim=(.46,12.7),ylim=(low-.23*span,high),yticks=ticks)
        ax.set_xticks([.5,1,2,4,8],["0.5","1","2","4","8"])
        ax.minorticks_off()
        ax.tick_params(labelsize=8.65,pad=2.1)
        ax.axhspan(low-.23*span,split_line,color=LIGHT,alpha=.66,zorder=0)
        ax.axhline(0,c=INK,lw=1.0,ls=(0,(3,2)),zorder=1)
        ax.axhline(split_line,c=GREY,lw=.51,zorder=1)
        ax.set_title(f"{sigma}-ms Gaussian SD",fontsize=9,pad=4)
        for prep in PREPARATIONS:
            subset=d.loc[d.preparation.eq(prep)].sort_values(["well","version"])
            positions=subset.density
            scored=subset.margin.notna()
            ax.scatter(positions[scored],subset.margin[scored],marker=PREP_MARKERS[prep],color=PREP_COLORS[prep],
                       alpha=.68,lw=.28,edgecolor="white",s=14,zorder=3)
            ax.scatter(positions[~scored],np.full((~scored).sum(),unscored_y),
                       marker="x",color=PREP_COLORS[prep],lw=.7,s=13,alpha=.72,zorder=3)
        if i==0:
            ax.set_ylabel("Decision margin",fontsize=8.65,labelpad=3.5)
            ax.text(-.060,unscored_y,"Abstain",ha="right",va="center",fontsize=8.0,
                    transform=ax.get_yaxis_transform(),color=INK)
        else:
            ax.tick_params(labelleft=False)
        totals=d.groupby("preparation").call.agg(["size",lambda x: x.eq("yes").sum()])
        totals.columns=["n","p"]
        rows=[f"{totals.loc[p0,'p']}/{totals.loc[p0,'n']}" for p0 in PREPARATIONS]
        summary.append(rows+[f"{p.call.eq('yes').sum()}/47"])
    f.text(.723,.244,"Baseline spikes per 10-ms bin",ha="center",fontsize=8.65,color=INK)
    a=ax_at(f,.394,.025,.576,.180,off=True)
    a.set(xlim=(0,1),ylim=(0,4))
    columns=(.66,.89)
    a.text(.002,3.56,"Positive calls",ha="left",va="center",fontsize=8.45,fontweight="bold")
    for x, label in zip(columns,("20-ms SD","40-ms SD")):
        a.text(x,3.56,label,ha="center",va="center",fontsize=8.45,fontweight="bold")
    a.hlines(3.08,0,1,color=GREY,lw=.55)
    for j,label in enumerate(("Mouse shallow waves","Human hPSC shallow waves","Newly positive plateaus")):
        y=2.64-.91*j
        a.text(.002,y,label,ha="left",va="center",fontsize=8.45,color=INK)
        for x,values in zip(columns,summary):
            a.text(x,y,values[j],ha="center",va="center",fontsize=8.45,color=INK,
                   fontweight="bold" if j in (1,2) else "normal")
    a.hlines(.31,0,1,color=GREY,lw=.50)
    save(f,5)


def audit_table():
    data=pd.read_csv(DATA/"window_counts.csv")
    data=data[data.pad_ms.eq(0)]
    cols=["windows","peaks_total","extra"]
    full=data[data.band.eq("all")].groupby(["sd_ms","condition","well"])[cols].mean().groupby(level=[0,1]).median()
    stratum=data[data.band.eq("1to2")].groupby(["sd_ms","condition"])[["multi","windows"]].sum()
    for width,bic in [(100,[87.25,130.,50.5]),(20,[87.25,146.5,72.5])]:
        assert full.loc[(width,"BIC")].tolist()==bic
        assert full.loc[(width,"control")].tolist()==[87.5,78.5,0.]
    assert stratum.loc[100].to_dict()=={"multi":{"BIC":181,"control":0},"windows":{"BIC":356,"control":843}}
    assert stratum.loc[20].to_dict()=={"multi":{"BIC":293,"control":2},"windows":{"BIC":356,"control":843}}

