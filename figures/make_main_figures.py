"""Render the five manuscript figures and the supplementary organoid panel (Fig. S9) from the frozen inputs.

    python figures/make_main_figures.py        # -> figures/out/main_fig1.pdf ... main_fig5.pdf, main_figS9.pdf

With MEA_PEAKAUDIT_FIGURES=work the inputs are taken from results/work (recomputed tables) instead of results/frozen.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))        # the modules next to this file

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from figure_components import (
    DATA, BLUE, ORANGE, ORANGE_PALE, PURPLE, PURPLE_PALE, INK, MUTE, TEAL, LIGHT, GREY,
    ax_at, title, save, paired, organoid, plt,
)


from figure4_decisions import background_panel, synthetic_panel
from operating_figures import audit_table, operating, plot_roughness


def raster(a, counts, t):
    for i, ch in enumerate(counts):
        a.vlines(t[ch > 0], i+.13, i+.88, lw=.55, color=INK)
    a.set(ylim=(0,len(counts)),xlim=(t[0],t[-1]),yticks=[],xticks=[])
    a.spines[["left","bottom"]].set_visible(False)


def fig2():
    f=plt.figure(figsize=(7.15,4.47))
    d=np.load(DATA/"fig2_thinning.npz")
    t=d["time"]
    title(f,.025,.963,"a","Recorded and retained spikes")
    title(f,.501,.963,"b","One event, three observations")
    for y,key,name in [(.757,"original","All spikes"),(.602,"retained","Random 50% retained")]:
        a=ax_at(f,.110,y,.342,.112)
        raster(a,d[key],t)
        a.set_title(name,loc="left",fontsize=8.55,pad=2,color=INK)
    a.spines["bottom"].set_visible(True)
    a.set_xticks([0,.5,1.,1.5])
    a.tick_params(axis="x",labelsize=8.25,pad=1.7)
    a.set_xlabel("Time within event (s)",labelpad=2)
    f.text(.047,.759,"6 electrodes",rotation=90,ha="center",va="center",fontsize=8.4)
    high=d["traces"].max()*1.15
    for i,(name,col) in enumerate([("All spikes",MUTE),("Signal × 0.5",PURPLE),("Random 50% retained",ORANGE)]):
        a=ax_at(f,.574,.826-i*.12,.389,.092)
        if i==2:
            a.plot(t,d["traces"][1],c=PURPLE,lw=.90,ls="--")
        z=d["traces"][i]; pk=d[f"p{i}"]
        a.plot(t,z,c=col,lw=1.23)
        a.scatter(t[pk],z[pk],s=14,c=col,lw=.36,edgecolors="white",zorder=6)
        a.set(xlim=(0,t[-1]),ylim=(0,high),yticks=[0,round(high/2)])
        a.text(.01,1.02,name,transform=a.transAxes,ha="left",va="bottom",color=INK,fontsize=8.35)
        a.text(.99,1.02,f"{pk.size} peaks",transform=a.transAxes,ha="right",va="bottom",
               color=INK,fontsize=8.5)
        if i<2:
            a.spines["bottom"].set_visible(False)
            a.set_xticks([])
        else:
            a.set_xticks([0,.5,1,1.5])
            a.set_xlabel("Time within event (s)",labelpad=2)
    f.text(.518,.752,"Spikes per 10-ms bin",rotation=90,ha="center",va="center",fontsize=8.55,color=INK)
    f.text(.768,.482,"Scaling and retention share a mean but differ in fluctuations",
           ha="center",va="center",fontsize=8.15,color=INK)
    title(f,.024,.420,"c","Paired counts across 14 DIV17 control wells")
    a=ax_at(f,.108,.090,.337,.279)
    raw=pd.read_csv(DATA/"t_thinning_wells.csv").query("group == 'DIV17 control' and q == .5 and sigma_ms == 20")
    xcols=["full","scaled","random"]
    assert len(raw)==14 and (raw.random>raw.full).sum()==13
    for row in raw[xcols].to_numpy():
        a.plot(range(3),row,color=MUTE,lw=.79,marker="o",ms=3.0,alpha=.57)
    for i,(v,c) in enumerate(zip(raw[xcols].median(),[MUTE,PURPLE,ORANGE])):
        a.hlines(v,i-.12,i+.12,color=c,lw=2.55)
        a.annotate(f"{v:.0f}",(i,v),xytext=(6,6),textcoords="offset points",fontsize=9.1,color=c,fontweight="bold",
                   bbox={"fc":"white","ec":"none","pad":.55})
    a.set(xlim=(-.37,2.46),ylim=(0,1360),xticks=[0,1,2],xticklabels=["All spikes","Signal × 0.5","Random 50%"],
          yticks=[0,400,800,1200],ylabel="Peaks per 900 s")
    plot_roughness(f)
    save(f,2)


def fig3():
    f=plt.figure(figsize=(7.15,4.43))
    d=np.load(DATA/"fig3_method.npz")
    t=np.arange(len(d["raw"]))*.01
    title(f,.023,.962,"a","Fit one rise and fall to a recorded event")
    title(f,.510,.962,"c","Measure the same rise on held-out electrodes")
    ax=ax_at(f,.103,.733,.350,.150)
    ax.step(t,d["raw"],where="mid",c="#7b8589",lw=.72)
    ax.plot(t,d["countfit"],c=PURPLE,lw=1.58)
    ax.set(xlim=(0,t[-1]),xticks=[])
    ax.yaxis.set_major_locator(MaxNLocator(3,integer=True))
    ax.legend(handles=[Line2D([],[],c="#7b8589",label="Recorded"),Line2D([],[],c=PURPLE,label="Single-rise fit")],
              loc="lower left",bbox_to_anchor=(0,1.015),frameon=False,ncol=2,fontsize=8.25,
              borderpad=0,handlelength=1.20,handletextpad=.45,columnspacing=1.35)
    b=ax_at(f,.103,.526,.350,.136)
    for y in d["sampled"]:
        b.plot(t,y,c=PURPLE,alpha=.70,lw=.90)
    b.set(xlim=(0,t[-1]),xlabel="Time within event (s)")
    b.yaxis.set_major_locator(MaxNLocator(3,integer=True))
    f.text(.052,.705,"Spikes per 10-ms bin",rotation=90,ha="center",va="center",fontsize=8.55,color=INK)
    title(f,.023,.422,"b","Count peaks in the recording and in the model")
    b=ax_at(f,.103,.123,.350,.244)
    draws=d["count_hists"][0]; O=int(d["observed"][0]); E=draws.mean()
    lo,hi=np.quantile(draws,[.025,.975])
    bins=np.histogram_bin_edges(draws,bins=15)
    b.axvspan(lo,hi,color=PURPLE_PALE,alpha=.67,zorder=0)
    b.hist(draws,bins=bins,color=PURPLE,alpha=.74)
    b.axvline(E,color=PURPLE,lw=1.1,ls="--")
    b.axvline(O,color=ORANGE,lw=1.35)
    b.set(xlabel="Late peak count across the well",ylabel="Model draws")
    b.yaxis.set_major_locator(MaxNLocator(4,integer=True))
    b.xaxis.set_major_locator(MaxNLocator(5,integer=True))
    for value,label,color,dx,align in [(O,f"O = {O:d}",ORANGE,-3,"right"),
                                       (E,f"E = {E:.1f}",PURPLE,3,"left")]:
        b.annotate(label, (value,1), xycoords=("data","axes fraction"), xytext=(dx,3),
                   textcoords="offset points", color=color, fontsize=9.1, fontweight="bold", ha=align)
    marks=d["pair"]
    for j,(key,col,name) in enumerate([("a",BLUE,"A  Locating"),("b",TEAL,"B  Held-out")]):
        a=ax_at(f,.594,.733-j*.190,.365,.150)
        y=d[key][:t.size]
        a.plot(t,y,c=col,lw=1.14)
        if key=="b":
            a.plot(t,d["bfit"][:t.size],c=PURPLE,ls="--",lw=.92)
            a.legend(handles=[Line2D([],[],c=PURPLE,ls="--",lw=1.05,label="Single-rise fit")],
                     loc="lower right",bbox_to_anchor=(1,1.012),borderpad=0,
                     frameon=False,fontsize=8.15,handlelength=1.45,handletextpad=.40)
        for k,ii in enumerate(marks):
            a.axvline(t[ii],c=GREY,lw=.6,ls=(0,(2,2)),zorder=0)
            a.scatter(t[ii],y[ii],s=14,marker="v" if k==1 else "o",c=col,edgecolors="white",lw=.35,zorder=4)
            if key=="b":
                a.scatter(t[ii],d["bfit"][ii],s=12,facecolors="white",edgecolors=PURPLE,lw=.7,zorder=4)
        a.set_xlim(0,t[-1])
        a.text(.0,1.055,name,transform=a.transAxes,color=col,fontsize=8.6,fontweight="bold")
        if key=="a":
            a.text(.99,1.055,"● Peak   ▼ Trough",transform=a.transAxes,ha="right",
                   color=INK,fontsize=8.05)
        a.yaxis.set_major_locator(MaxNLocator(3,integer=True))
        if j==0: a.set_xticks([])
        else: a.set_xlabel("Time within event (s)")
    f.text(.546,.713,"Spikes per 10-ms bin",rotation=90,ha="center",va="center",fontsize=8.55,color=INK)
    title(f,.510,.422,"d","Repeat with the electrode roles exchanged")
    a=ax_at(f,.594,.123,.365,.244)
    null=d["nulls"]
    observed=d["contrast"]
    for i,yy in enumerate([1,0]):
        draws=null[i]
        lo,hi=np.quantile(draws,[.025,.975])
        a.scatter(draws, yy+np.linspace(-.076,.076,draws.size),s=5,color=PURPLE,alpha=.29,lw=0)
        a.hlines(yy,lo,hi,color=PURPLE,lw=2.35)
        a.plot(draws.mean(),yy,"D",color=PURPLE,ms=3.8)
        a.plot(observed[i],yy,"o",color=TEAL,ms=6.0,mec="white",mew=.45,zorder=6)
        a.vlines(max(hi,draws.mean()+.1),yy-.17,yy+.17,color=MUTE,lw=1.13,ls=(0,(2,1.5)),zorder=5)
    a.set(ylim=(-.6,1.65),yticks=[1,0],yticklabels=["A → B","B → A"],xlabel="Normalized held-out rise")
    a.spines["left"].set_visible(False)
    a.tick_params(axis="y",length=0,labelsize=8.7,pad=3)
    a.legend(handles=[Line2D([],[],c=PURPLE,lw=2,label="95% band"),
                      Line2D([],[],c=MUTE,ls=(0,(2,1.5)),lw=1.13,label="Threshold"),
                      Line2D([],[],c=TEAL,ls="",marker="o",ms=5,label="Observed")],
             loc="upper left",bbox_to_anchor=(.0,1.04),fontsize=8.15,frameon=False,ncol=3,handlelength=1.0,
             handletextpad=.40,columnspacing=.83,borderpad=0)
    f.text(.278,.019,"Observed count within reference band",ha="center",va="center",
           fontsize=8.7,fontweight="bold",color=PURPLE)
    f.text(.777,.019,"Shared rises in both assignments",ha="center",va="center",
           fontsize=8.7,fontweight="bold",color=TEAL)
    save(f,3)


def fig4():
    f=plt.figure(figsize=(7.15,6.58))
    d=np.load(DATA/"fig4_challenge.npz")
    t=d["time"]
    title(f,.022,.970,"a","Insert plateau activity or shared waves into one recorded background")
    limits=[max(d[k].max(),1)*1.17 for k in ["a","b","added"]]
    level_keys=["a","b","added"]
    for j,name in enumerate(["Recorded background","Background + plateau","Background + shared waves"]):
        for k,key in enumerate(level_keys):
            a=ax_at(f,.132+.285*j,.858-.076*k,.245,.065)
            col=[BLUE,TEAL,MUTE][k]
            if j and k<2:
                a.axvspan(0,1.4,color=ORANGE_PALE,alpha=.77,zorder=0)
            a.plot(t,d[key][j],c=col,lw=1.17)
            if j and k==1:
                a.plot(t,d["bfit"][j-1],c=PURPLE,lw=1.03,ls="--")
            if j and k<2:
                pair=d["pairs"][j-1]
                for i,tick in enumerate(pair):
                    tt=t[tick]
                    a.axvline(tt,c=GREY,lw=.55,ls=(0,(2,2)),zorder=0)
                    a.scatter(tt,d[key][j,tick],s=10,c=col,lw=.27,edgecolors="white",
                              marker="v" if i==1 else "o",zorder=5)
                    if k==1:
                        a.scatter(tt,d["bfit"][j-1,tick],s=10,facecolors="white",edgecolors=PURPLE,lw=.65,zorder=5)
            a.set(xlim=(t[0],t[-1]),ylim=(0,limits[k]),yticks=[0,int(limits[k]*.68)])
            if j:
                a.set_yticklabels([])
            if k!=2:
                a.set_xticks([])
                a.spines["bottom"].set_visible(False)
            else:
                a.set_xticks([0,.5,1,1.5])
            if j==0:
                f.text(.090,.891-.076*k,["A","B","Inserted"][k],ha="right",va="center",
                       fontsize=8.2,color=[BLUE,TEAL,INK][k])
            if k==0:
                a.set_title(name,loc="left",fontsize=8.55,pad=3,fontweight="bold")
    f.text(.013,.815,"Spikes per 10-ms bin",rotation=90,ha="center",va="center",fontsize=8.55,color=INK)
    f.text(.540,.652,"Time from original population peak (s)",ha="center",fontsize=8.55,color=INK)
    background_panel(f)
    synthetic_panel(f)
    save(f,4)


if __name__=="__main__":
    paired()
    fig2()
    fig3()
    fig4()
    operating()
    audit_table()
    organoid()

