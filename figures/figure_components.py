"""Shared plotting style, human recordings, and supplementary organoid figure."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon, Rectangle
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent


class _Inputs:
    """Plotting inputs by file name: the frozen tables of the paper (results/frozen), or, with MEA_PEAKAUDIT_FIGURES=work,
    the working copies that the analysis scripts write (results/work)."""

    def __truediv__(self, name):
        import os
        base = REPO / "results" / ("work" if os.environ.get("MEA_PEAKAUDIT_FIGURES") == "work" else "frozen")
        for folder in ("paper", "round10", "round9", "round8"):
            if (base / folder / name).exists():
                return base / folder / name
        raise FileNotFoundError(name)


DATA, FIG = _Inputs(), ROOT / "out"
INK = "#1b2025"
MUTE = "#515b62"
GREY = "#a6adb1"
LIGHT = "#e9edf0"
BLUE = "#236489"
BLUE_PALE = "#e5f0f5"
ORANGE = "#ae4c22"
ORANGE_PALE = "#f9ede3"
TEAL = "#176c64"
TEAL_PALE = "#e5f1ed"
PURPLE = "#785787"
PURPLE_PALE = "#efe8f2"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8.6, "axes.labelsize": 8.6, "xtick.labelsize": 8.25,
    "ytick.labelsize": 8.25, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "axes.linewidth": .64, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.width": .55, "ytick.major.width": .55,
    "xtick.major.size": 2.8, "ytick.major.size": 2.8, "pdf.fonttype": 42,
    "mathtext.fontset": "dejavusans", "axes.unicode_minus": True,
})


def ax_at(f, x, y, w, h, off=False):
    a = f.add_axes([x, y, w, h])
    if off:
        a.axis("off")
    return a


def title(f, x, y, panel, heading):
    f.text(x, y, panel, fontweight="bold", fontsize=10.5, va="center")
    f.text(x+.026, y, heading, fontsize=9, fontweight="bold", va="center")


def save(f, n):
    (FIG / "png").mkdir(parents=True, exist_ok=True)
    f.savefig(FIG/f"main_fig{n}.pdf", facecolor="white", metadata={"CreationDate":None})
    f.savefig(FIG/"png"/f"main_fig{n}.png", dpi=175, facecolor="white")
    plt.close(f)


def neuron(a, x, y, scale, generator):
    for angle in generator.uniform(-.45,.45,5)+np.linspace(.2, 5.5, 5):
        r = (.13+generator.random()*.12)*scale
        dx,dy = r*np.cos(angle),r*np.sin(angle)*.7
        a.plot([x,x+.55*dx,x+dx],[y,y+.48*dy+.013,y+dy],c=TEAL,lw=.67,solid_capstyle="round")
        a.plot([x+.56*dx,x+dx-.20*dy],[y+.48*dy+.013,y+dy+.030],c=TEAL,lw=.45)
    a.add_patch(Circle((x,y),.025*scale,facecolor=TEAL,edgecolor="white",linewidth=.32,zorder=4))


def apparatus(a):
    a.set(xlim=(0,1),ylim=(0,1))
    a.add_patch(Polygon([[.10,.74],[.15,.74],[.20,.32],[.81,.32],[.86,.74],[.91,.74],[.86,.24],[.15,.24]],
                        closed=True,facecolor=LIGHT,edgecolor=MUTE,lw=.8))
    a.add_patch(Polygon([[.168,.65],[.843,.65],[.806,.333],[.204,.333]],
                        closed=True,facecolor=BLUE_PALE,edgecolor="none"))
    a.plot([.168,.843],[.65,.65],color=BLUE,lw=.65,alpha=.7)
    a.add_patch(Rectangle((.146,.20),.718,.052,fc="#bbc6ce",ec=MUTE,lw=.55))
    rng=np.random.default_rng(76)
    for n,x in enumerate([.26,.41,.57,.72]):
        a.add_patch(Rectangle((x-.030,.269),.06,.035,fc="#b48b53",ec="#785c36",lw=.45))
        a.plot([x,x],[.269,.222],c="#886b47",lw=.55)
        neuron(a,x+.025,.356+(n%2)*.035,.67,rng)
    a.text(.51,.84,"Neurons in culture",ha="center",va="bottom",color=INK)
    for label, point, position, align in [
        ("Recording\nelectrodes", (.72,.287), (.99,.137), "right"),
        ("MEA substrate", (.24,.22), (.075,-.060), "left"),
    ]:
        a.annotate(label, point, position, ha=align, va="top", fontsize=8.65, color=INK,
                   arrowprops={"arrowstyle":"-","lw":.65,"color":MUTE,"shrinkA":4,"shrinkB":0})


def paired():
    d=np.load(DATA/"hpsc_A8_display.npz")
    f=plt.figure(figsize=(7.15,4.18))
    title(f,.022,.969,"a","Extracellular recording")
    title(f,.286,.969,"b","Same human well before and after gabazine")
    apparatus(ax_at(f,.039,.513,.203,.362,True))
    for index,stage in enumerate(["pre","post"]):
        x0=.314+.339*index
        raster=ax_at(f,x0,.692,.318,.18)
        rate=ax_at(f,x0,.482,.318,.187)
        counts, signal=d[f"{stage}_counts"],d[f"{stage}_rate"]
        ev=d[f"{stage}_events"]*.01
        pk=d[f"{stage}_peaks"]
        for l,r in ev:
            for a in [raster,rate]:
                a.axvspan(l,r,fc=BLUE_PALE,ec="none",alpha=.70,zorder=0)
        for j,row in enumerate(counts):
            t=np.flatnonzero(row)*.01
            raster.vlines(t,j+.17,j+.83,color=INK,lw=.29,alpha=.80)
        raster.set(xlim=(0,120),ylim=(0,6),xticks=[],yticks=[])
        raster.spines[["left","bottom"]].set_visible(False)
        t=np.arange(signal.size)*.01
        rate.plot(t,signal,c=INK,lw=.67)
        rate.scatter(t[pk],signal[pk],s=11,c=ORANGE,marker="o",lw=.40,edgecolor="white",zorder=6)
        ymax=max(d["pre_rate"].max(),d["post_rate"].max())*1.17
        starts = ev[ev[:,0]>=0,0]
        rate.scatter(starts,np.full(starts.size,ymax*.97),marker="v",color=BLUE,s=10,lw=0)
        rate.set(xlim=(0,120),ylim=(0,ymax),xticks=[0,60,120])
        rate.yaxis.set_major_locator(MaxNLocator(3,integer=True))
        rate.get_xticklabels()[0].set_horizontalalignment("left")
        rate.get_xticklabels()[-1].set_horizontalalignment("right")
        if index==0:
            raster.set_ylabel("6 electrodes",labelpad=10)
            rate.set_ylabel("Spikes per 10-ms bin",labelpad=4)
        else:
            rate.set_yticklabels([])
        raster.text(0,1.29,"Before gabazine" if index==0 else "After gabazine",transform=raster.transAxes,
                    fontweight="bold",fontsize=8.6)
        raster.text(0,1.10,f"{starts.size} starts",transform=raster.transAxes,color=BLUE,fontsize=8.4)
        raster.text(.47,1.10,f"{pk.size} peaks",transform=raster.transAxes,color=ORANGE,fontsize=8.4)
    f.text(.66,.418,"Excerpt time (s)",ha="center")
    handles=[Line2D([],[],marker="v",color=BLUE,ls="",ms=4,label="Event start"),
             Line2D([],[],marker="o",color=ORANGE,ls="",ms=4,label="Detected peak"),
             Rectangle((0,0),1,1,fc=BLUE_PALE,ec="none",alpha=.70,label="Event window")]
    f.legend(handles=handles,loc="center",bbox_to_anchor=(.66,.382),ncol=3,frameon=False,
             handletextpad=.40,columnspacing=1.0,fontsize=8.35)
    title(f,.022,.326,"c","Fold changes across all paired wells")
    p=pd.read_csv(DATA/"v_paired_robust.csv")
    mets=[("starts","Network starts",BLUE,"v"), ("O 20 ms","Observed peaks",ORANGE,"o"),
          ("E 20 ms","Expected peaks",PURPLE,"D")]
    for m, *_ in mets:
        p[m]=p[m+" post"]/p[m+" pre"]
    values=p[p.choice.str.startswith("round 9")].set_index("unit")
    random=p[p.choice.str.startswith("random")]
    med=values.groupby("group")[[k for k,*_ in mets]].median()
    assert med.loc["gabazine"].round(2).tolist()==[.64,1.47,1.45]
    f.text(.417,.326,"Gabazine medians",ha="left",va="center",fontsize=8.35,color=INK)
    for x, value, label, color in zip(
        (.572,.699,.842), med.loc["gabazine"], ("starts","observed","expected"), (BLUE,ORANGE,PURPLE)
    ):
        f.text(x,.326,f"{value:.2f}× {label}",ha="left",va="center",
               fontsize=8.55,fontweight="bold",color=color)
    for j,group in enumerate(["gabazine","vehicle"]):
        a=ax_at(f,.157+j*.406,.130,.33,.146)
        wells=values[values.group==group].index
        positions=np.arange(4)[::-1]
        a.axvline(1,c=MUTE,lw=1.13,ls=(0,(3.4,2.2)),zorder=0)
        a.set(xlim=(.30,2.44),ylim=(-.55,3.6),yticks=positions,yticklabels=wells,xticks=[.5,1,1.5,2])
        a.spines["left"].set_visible(False)
        a.tick_params(axis="y",length=0)
        a.set_title(group.capitalize(),loc="left",fontsize=8.7,pad=4,fontweight="bold")
        for offset,(key,_,col,marker) in zip([.22,0,-.22],mets):
            m=random.groupby("unit")[key].agg(["min","max"]).loc[wells]
            a.hlines(positions+offset,m["min"],m["max"],color=col,alpha=.68,lw=1.03)
            a.scatter(values.loc[wells,key],positions+offset,c=col,s=17,marker=marker,
                      lw=.28,edgecolor="white",zorder=4)
    f.legend(handles=[Line2D([],[],marker=m,color=c,ls="",ms=4,label=label) for _,label,c,m in mets],
             loc="center",bbox_to_anchor=(.525,.024),ncol=3,frameon=False,handletextpad=.38,columnspacing=.90,fontsize=8.35)
    f.text(.525,.063,"Post / pre rate",ha="center",color=INK)
    save(f,1)


def organoid():
    f=plt.figure(figsize=(7.15,3.03))
    title(f,.020,.954,"a","Main peak sets time zero")
    title(f,.365,.954,"b","Event onset sets time zero")
    title(f,.706,.954,"c","Held-out late rise")
    d=np.load(DATA/"organoid_w12_display.npz")
    x=d["t"]*1000
    colors=[INK,ORANGE]
    ranges=[(.14,.28,BLUE_PALE),(.30,.50,ORANGE_PALE)]
    for i,clock in enumerate(["peak","onset"]):
        a=ax_at(f,.097+i*.344,.29,.244,.524)
        for l,r,c in ranges:
            a.axvspan(1000*l,1000*r,fc=c,ec="none",zorder=0)
        a.axvline(0,ls=(0,(2,2)),lw=.65,c=GREY)
        for stage,col in zip(["pre","post"],colors):
            n=d[f"{stage}_1_{clock}_trials"]
            a.plot(x,n.mean(axis=0),c=col,lw=1.28)
        a.set(xlim=(-150,600),ylim=(0,45),xticks=[0,250,500],yticks=[0,15,30,45])
        if i==0:
            a.set_ylabel("Spikes per 10-ms bin",labelpad=3)
        else:
            a.set_yticklabels([])
        a.set_xlabel("Time from reference (ms)",labelpad=2)
    f.legend(handles=[Line2D([],[],color=c,lw=1.25,label=l) for c,l in zip(colors,["Before bicuculline","After bicuculline"])]
             +[Rectangle((0,0),1,1,fc=c,ec="none",label=l)
               for (_,_,c),l in zip(ranges,["Trough window","Late window"])],
             loc="center",bbox_to_anchor=(.383,.085),ncol=4,fontsize=7,frameon=False,handletextpad=.34,columnspacing=.88)
    a=ax_at(f,.740,.270,.231,.558)
    v=pd.read_csv(DATA/"x_trujillo_onelist_clocks.csv")
    v=v[(v.well==12)&v.age.eq("6 months")&v.sigma_ms.eq(20)].set_index(["clock","stage","swap"]).sort_index()
    row0="rise on B, all events"
    row1="rise on B, one hump"
    for i,clock in enumerate(["main peak","start"]):
        for j,stage in enumerate(["pre","post"]):
            for swap in [0,1]:
                item=v.loc[(clock,stage,swap)]
                assert abs(d[f"{stage}_{swap}_{['peak','onset'][i]}_delta"].mean()-item[row0])<1e-9
                y=3-2*i-j+(swap-.5)*.25
                col=colors[j]
                a.plot([item[row1],item[row0]],[y+.057,y-.057],lw=.72,c=col,alpha=.73)
                m="o" if swap==0 else "s"
                a.scatter(item[row1],y+.057,marker=m,s=16,facecolors="white",edgecolors=col,lw=.8,zorder=4)
                a.scatter(item[row0],y-.057,marker=m,s=15,facecolors=col,edgecolors=col,lw=.5,zorder=5)
    a.axvline(0,c=GREY,ls=(0,(2,2)),lw=.65)
    a.set(xlim=(-4.2,22.1),ylim=(-.55,3.48),yticks=[2.5,.5],yticklabels=["Peak\nclock","Onset\nclock"],xticks=[0,10,20])
    a.set_xlabel("Rise (spikes per bin)",labelpad=2)
    a.spines["left"].set_visible(False)
    a.tick_params(axis="y",length=0,labelsize=7)
    f.text(.73,.083,"● Observed    ○ Single-rise baseline",fontsize=7,color=MUTE)
    save(f,"S9")


