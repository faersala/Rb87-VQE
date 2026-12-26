"""Offline SVG figures for archived sweeps. No imports into the VQE pipeline."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

MOLECULES = {"H2":("H₂", .74), "LiH":("LiH", 1.60)}
INK, GRAY, TEAL, ORANGE, BLUE, PLUM = "#162e42","#536e80","#00786f","#bf4e17","#245aa3","#834e8e"
STYLE = {
    "font.family":"DejaVu Sans", "font.size":10., "text.color":INK, "axes.labelcolor":INK,
    "xtick.color":GRAY, "ytick.color":GRAY, "axes.edgecolor":"#b7c7d1",
    "axes.spines.top":False, "axes.spines.right":False, "axes.spines.left":False,
    "axes.formatter.useoffset":False, "axes.axisbelow":True, "lines.solid_capstyle":"round",
    "grid.color":"#dbe4ea", "grid.linewidth":.75, "legend.frameon":False,
    "svg.hashsalt":"p7-rb87", "svg.fonttype":"path", "figure.facecolor":"white"
}


def _figure(index, heading, description, rows=1):
    fig, axes = plt.subplots(rows,2,squeeze=False,figsize=(12.3, 5.75 if rows==1 else 8.5))
    fig.subplots_adjust(left=.094,right=.97,bottom=.18 if rows==1 else .126,
                        top=.675 if rows==1 else .772,wspace=.28,hspace=.32)
    inch = fig.get_figheight()
    fig.text(.04,1-.32/inch,f"⁸⁷Rb   /   MOLECULAR VQE      •      {index:02d}",
             color=TEAL,fontsize=9,fontweight="bold")
    fig.text(.04,1-.72/inch,heading,fontsize=19,fontweight="bold")
    fig.text(.04,1-1.02/inch,description,fontsize=10.5,color=GRAY)
    for axis in axes.flat:
        axis.grid(axis="y")
        axis.tick_params(axis="both",length=0,pad=6)
        axis.margins(x=.035,y=.095)
        axis.yaxis.set_major_locator(MaxNLocator(6))
    return fig,axes


def _save(fig,out,filename,legend,footer):
    top = 1-1.15/fig.get_figheight()
    fig.legend(legend,[h.get_label() for h in legend],loc="upper left",
               bbox_to_anchor=(.03,top),ncols=len(legend),columnspacing=2.1,handlelength=2.7)
    fig.text(.04,.18/fig.get_figheight(),footer,fontsize=9,color=GRAY)
    fig.savefig(out/filename,metadata={"Date":None,"Creator":"Platform 7 / molecular VQE"})
    svg = out/filename
    svg.write_text("".join(line.rstrip()+"\n" for line in svg.read_text().splitlines()))
    plt.close(fig)


def _column(rows,key):
    return np.array([r.get(key) for r in rows],dtype=float)


def _title(axis,name,extra=""):
    axis.set_title(MOLECULES[name][0]+extra,loc="left",fontsize=13,pad=8,fontweight="bold")


def _curve(axis,x,y,label,color,marker="",ls="-",lw=1.8):
    return axis.plot(x,y,color=color,label=label,marker=marker,markerfacecolor="white",
                     markeredgewidth=1.3,markersize=4.6,linestyle=ls,lw=lw)[0]


def _magnitude(axis):
    axis.set_yscale("symlog",linthresh=1.,linscale=.54)
    low,high = axis.get_ylim()
    axis.set_ylim(min(0.,low),high)
    axis.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x:g}"))


def potential(data,out):
    fig,axes = _figure(1,"Molecular potential curves",
        "Total energy in the selected STO-3G space, including nuclear repulsion and frozen-core terms.")
    for axis,(name,rows) in zip(axes[0],data.items()):
        x = _column(rows,"r")
        _title(axis,name)
        axis.set(xlabel="Internuclear distance (Å)",ylabel="Total energy (Ha)")
        hf = _curve(axis,x,_column(rows,"hf"),"Hartree–Fock",GRAY,ls="--")
        fci = _curve(axis,x,_column(rows,"fci"),"FCI reference",INK,lw=2.5)
        measured = _curve(axis,x,_column(rows,"energy"),"Measured VQE",TEAL,"o",lw=1.1)
    _save(fig,out,"potential.svg",[hf,fci,measured],
          "Markers show independent final measurements. Connecting lines indicate sampled geometry order only.")


def accuracy(data,out):
    fig,axes = _figure(2,"Energy accuracy and state fidelity",
        "Each point is a separate solve. Energy mitigation leaves the prepared quantum state unchanged.",2)
    for j,(name,rows) in enumerate(data.items()):
        top,bottom = axes[:,j]
        x = _column(rows,"r")
        _title(top,name)
        top.set_ylabel("Absolute error (mHa)")
        top.axhspan(0.,1.6,color="#e7f4ed")
        target = top.axhline(1.6,color=ORANGE,ls="--",lw=1.4,label="Target")
        err = _curve(top,x,_column(rows,"abs_mha"),"Measured error",BLUE,"o",lw=1.3)
        _magnitude(top)
        top.tick_params(labelbottom=False)
        bottom.set(xlabel="Internuclear distance (Å)",ylabel="Ground-state fidelity (%)")
        bottom.axhspan(99.,100.,color="#e7f4ed")
        bottom.axhline(99.,color=ORANGE,ls="--",lw=1.4)
        cond = _curve(bottom,x,100*_column(rows,"conditional"),"Conditional fidelity",PLUM,ls=":")
        score = _curve(bottom,x,100*_column(rows,"fidelity"),"Including failures",TEAL,"o",lw=1.3)
        bottom.set_ylim(max(0.,bottom.get_ylim()[0]),100.15)
    _save(fig,out,"accuracy.svg",[err,cond,score,target],
          "Green regions mark ≤1.6 mHa and ≥99%. Error axis is linear below 1 mHa and logarithmic above it.")


def _control_rows(controls,name,tag):
    target = MOLECULES[name][1]
    return [r for r in controls if r["name"]==name and r["tag"]==tag and
            np.isclose(r["r"],target,atol=1e-8,rtol=0)]


def convergence(controls,out):
    fig,axes = _figure(3,"VQE optimization histories",
        "Objective values relative to FCI, evaluated offline. Markers show calls in order, including unfavorable proposals.")
    keys = [("ideal_exact","Ideal expectation",INK),("ideal_shots","Ideal finite shots",BLUE),
            ("chosen","Selected physical model",TEAL)]
    for axis,name in zip(axes[0],MOLECULES):
        _title(axis,name,f"   ·   {MOLECULES[name][1]:.2f} Å")
        axis.set(xlabel="Objective call",ylabel="Energy minus FCI (mHa)")
        axis.axhspan(-1.6,1.6,color="#e7f4ed")
        axis.axhline(0,color=GRAY,lw=.9)
        axis.xaxis.set_major_locator(MaxNLocator(6,integer=True))
        for tag,_,color in keys:
            for r in _control_rows(controls,name,tag):
                y = 1000*(np.asarray(r.get("trace") or [],dtype=float)-r["fci"])
                if not len(y):
                    continue
                axis.plot(np.arange(len(y))+1,y,color=color,lw=1.1,marker="o",ms=3.1,alpha=.89)
        axis.set_yscale("symlog",linthresh=1.,linscale=.54)
        axis.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x:g}"))
    legend = [Line2D([],[],color=color,marker="o",ms=4,label=label) for _,label,color in keys]
    _save(fig,out,"convergence.svg",legend,
          "Signed log scale beyond ±1 mHa. Sampling can give negative deviations. Final scoring uses fresh shots.")


def time_budget(controls,out):
    fig,axes = _figure(4,"Energy error under hardware time budgets",
        "Single-geometry estimates at fixed time limits. Missing energy outputs count as failures and have no plotted error.")
    budgets = [60,600,3600,86400]
    for axis,name in zip(axes[0],MOLECULES):
        _title(axis,name,f"   ·   {MOLECULES[name][1]:.2f} Å")
        axis.set(xlabel="Physical time budget",ylabel="Absolute error (mHa)")
        axis.set_xticks(range(4),["1 min","10 min","1 h","24 h"])
        axis.axhspan(0.,1.6,color="#e7f4ed")
        target = axis.axhline(1.6,color=ORANGE,lw=1.4,ls="--",label="1.6 mHa target")
        rows = _control_rows(controls,name,"timed")
        for i,b in enumerate(budgets):
            values = _column([r for r in rows if r.get("budget")==b],"abs_mha")
            valid = values[np.isfinite(values)]
            if len(valid):
                axis.scatter(np.full_like(valid,i),valid,s=68,c=TEAL,edgecolors="white",lw=1.15,zorder=3)
            else:
                axis.text(i,.18,"No output" if len(values) else "No run",color=GRAY,
                          transform=axis.get_xaxis_transform(),ha="center",va="center",fontsize=9,
                          bbox=dict(facecolor="white",edgecolor="none",alpha=.9,pad=2.))
        _magnitude(axis)
        axis.set_xlim(-.45,3.45)
    marker = Line2D([],[],color=TEAL,marker="o",linestyle="",ms=6,label="Measured estimate")
    _save(fig,out,"time.svg",[marker,target],
          "Budgets are hardware time, independent of simulation runtime. Error scale changes at 1 mHa.")


def render(folder):
    out = folder/"figures"
    out.mkdir(parents=True,exist_ok=True)
    curves = {name:sorted(json.loads((folder/name/"points.json").read_text()),key=lambda r:r["r"])
              for name in MOLECULES}
    controls = json.loads((folder/"controls.json").read_text())
    with mpl.rc_context(STYLE):
        potential(curves,out)
        accuracy(curves,out)
        convergence(controls,out)
        time_budget(controls,out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    render(parser.parse_args().directory)
