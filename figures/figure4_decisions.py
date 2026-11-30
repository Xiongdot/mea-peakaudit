"""Publication panels for matched recorded and synthetic challenge decisions."""
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from figure_components import DATA, BLUE, GREY, INK, TEAL, ax_at, title

PREPARATIONS = ("Mouse", "Human hPSC")
PREP_MARKERS = {"Mouse": "o", "Human hPSC": "s"}
PREP_COLORS = {"Mouse": BLUE, "Human hPSC": TEAL}
VERSIONS = {"A": "Plateau", "B": "Fixed", "C": "Jittered"}


def recorded_margins():
    data = pd.read_csv(DATA / "heldout_margins.csv")
    assert len(data) == 564 and data.call.eq("abstain").equals(data.margin.isna())
    data["preparation"] = np.where(data.background.str.startswith("Tampere"), "Human hPSC", "Mouse")
    data["timing"] = data.version.map(VERSIONS)
    return data.loc[data.version.ne("untouched")].copy()


def synthetic_transitions():
    data = pd.read_csv(DATA / "d_challenge_synthetic.csv").query("sigma_ms == 20")
    data = data.loc[data.version.isin(["A", "B", "C"]) & data.depth.isin([0, .2, .4])].copy()
    assert len(data) == 360 and not data.duplicated(["background", "well", "version", "depth"]).any()
    assert data.truth.eq(data.version.map({"A":"no", "B":"yes", "C":"yes"})).all()
    assert data["peaks per min"].isin(["yes", "no"]).all()
    assert data["other half"].isin(["yes", "no", "abstain"]).all()
    data["peak_rate_result"] = data["peaks per min"].eq(data.truth).map({True: "Correct", False: "Wrong"})
    data["heldout_result"] = np.where(data["other half"].eq("abstain"), "Abstain",
                                     data["other half"].eq(data.truth).map({True: "Correct", False: "Wrong"}))
    tables = []
    for depth in [0, .2, .4]:
        part = data.loc[data.depth.eq(depth)]
        table = pd.crosstab(part.peak_rate_result, part.heldout_result).reindex(
            index=["Correct", "Wrong"], columns=["Correct", "Wrong", "Abstain"], fill_value=0
        )
        tables.append(table.to_numpy(dtype=int))
    assert np.sum(tables, axis=0).tolist() == [[263, 7, 24], [53, 0, 13]]
    assert [int(t.sum()) for t in tables] == [72, 144, 144]
    return tables


def background_panel(f):
    """Show the same signed margins and align decision counts below each condition."""
    title(f, .022, .624, "b", "Decision margins and positive calls on recorded backgrounds")
    read = recorded_margins().query("sigma_ms == 20")
    frozen = pd.read_csv(DATA / "d_challenge_real.csv").query("sigma_ms == 20")
    read = read.merge(frozen[["background","well","version","depth","peaks per min","one hump"]],
                      on=["background","well","version","depth"], validate="one_to_one")
    assert len(read) == 235 and read["one hump"].eq("no").all()
    xmin = min(-.22, float(read.margin.min())-.018)
    xmax = max(.32, float(read.margin.max())+.018)
    cases = [(0, "Plateau (no added wave)", 0, 2, 27), (.2, "Shallow waves (0.2)", 50, 4, 55),
             (.4, "Deep waves (0.4)", 90, 4, 54)]
    centers = []
    counts = []
    for j,(depth,name,positive,abstain,peakrate) in enumerate(cases):
        part = read.loc[read.depth.eq(depth)]
        assert (part.call.eq("yes").sum(),part.call.eq("abstain").sum(),part["peaks per min"].eq("yes").sum()) == (positive,abstain,peakrate)
        a = ax_at(f,.146+.286*j,.397,.223,.143)
        a.set(xlim=(xmin,xmax),ylim=(-.50,3.55),yticks=[])
        for spine in ("left","right","top"):
            a.spines[spine].set_visible(False)
        a.set_xticks([x for x in (-.2,0,.3,.6,.9,1.2) if xmin <= x <= xmax])
        a.tick_params(labelsize=8.35, pad=2)
        a.axvline(0, color=INK, lw=1.10, ls=(0,(3.2,1.9)), zorder=1)
        a.axhline(1.50, color=GREY, lw=.53)
        a.text(0,1.15,name, transform=a.transAxes, ha="left", fontsize=9.3, fontweight="bold")
        if depth == 0:
            rows = [("Mouse","Plateau",2.48),("Human hPSC","Plateau",.51)]
        else:
            rows = [("Mouse","Fixed",3),("Mouse","Jittered",2),
                    ("Human hPSC","Fixed",1),("Human hPSC","Jittered",0)]
        rng = np.random.default_rng(1928)
        for prep,timing,y in rows:
            lane = part.loc[part.preparation.eq(prep)&part.timing.eq(timing)].sort_values("well")
            scorable = lane.loc[lane.margin.notna()]
            jitter = rng.uniform(-.24,.24,len(scorable))
            a.scatter(scorable.margin,y+jitter,s=14,marker=PREP_MARKERS[prep],
                      color=PREP_COLORS[prep],edgecolor="white",lw=.28,alpha=.76,zorder=3)
            if depth > 0:
                a.text(-.040,y,timing,transform=a.get_yaxis_transform(),ha="right",va="center",fontsize=8.15,color=INK)
            else:
                a.text(-.055,y,prep,transform=a.get_yaxis_transform(),ha="right",va="center",
                       fontsize=8.55,color=PREP_COLORS[prep],fontweight="bold")
        centers.append(.146+.286*j+.223/2)
        n = len(part)
        count_excess = part["one hump"].eq("yes").sum()
        counts.append(tuple(f"{value}/{n}" for value in (peakrate,count_excess,positive,abstain)))
    labels = ("Peak-rate positive", "Count-excess positive", "Held-out positive", "Held-out abstention")
    emphasis = {(0,0), (1,2), (2,0), (2,2)}
    for row,label in enumerate(labels):
        y = .331-.022*row
        f.text(.025,y,label,ha="left",va="center",fontsize=8.25,color=INK)
        for column,(x,values) in enumerate(zip(centers,counts)):
            f.text(x,y,values[row],ha="center",va="center",fontsize=8.55,color=INK,
                   fontweight="bold" if (row,column) in emphasis else "normal")
    f.text(.549,.357,"Held-out rise minus decision threshold",ha="center",va="center",fontsize=8.65)
    handles=[Line2D([],[],marker=PREP_MARKERS[p],color=PREP_COLORS[p],ls="none",ms=4.6,label=p) for p in PREPARATIONS]
    f.legend(handles=handles,loc="center right",bbox_to_anchor=(.980,.623),frameon=False,ncol=2,
             fontsize=8.55,handlelength=.8,handletextpad=.35,columnspacing=.9,borderpad=0)


def synthetic_panel(f):
    """Show peak-rate and held-out calls on the same versions as aligned tables."""
    title(f,.022,.229,"c","Paired decisions by known waveform")
    a=ax_at(f,.026,.023,.944,.180,off=True)
    a.set(xlim=(0,12),ylim=(0,4.0))
    starts=[2.64,5.79,8.94]
    a.text(7.14,3.88,"Held-out decision",ha="center",va="center",fontsize=8.4,color=INK)
    a.text(0.04,2.07,"Peak-rate decision",ha="left",va="center",fontsize=8.2,fontweight="bold")
    for y,label in [(1.28,"Correct"),(.53,"Wrong")]:
        a.text(.12,y,label,ha="left",va="center",fontsize=8.3,color=INK)
    for left,table,name in zip(starts,synthetic_transitions(),
                               ("Plateau (72)","Shallow waves (144)","Deep waves (144)")):
        a.text(left+1.30,3.23,name,ha="center",va="center",fontsize=8.85,fontweight="bold")
        for j,(label,background) in enumerate(zip(("Correct","Wrong","Abstain"),
                                                  ("#edf5f2","#fbf1eb","#eff1f2"))):
            x=left+.36+j*.94
            a.text(x,2.35,label,ha="center",va="center",fontsize=8.05,color=INK)
            a.add_patch(Rectangle((x-.46,.13),.92,1.54,facecolor=background,edgecolor="none"))
            for i,y in enumerate((1.28,.53)):
                value=int(table[i,j])
                a.text(x,y,str(value),ha="center",va="center",fontsize=9.5,
                       color=INK if value else "#566066",fontweight="bold" if value else "normal")
        a.hlines([1.67,.90,.13],left-.10,left+2.70,colors="#bec4c7",linewidths=[.55,.35,.55])
