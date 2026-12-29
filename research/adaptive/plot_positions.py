"""Plot paired position contrasts for the manuscript with shared axes."""
import csv

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from .paper import ROOT, CAPS, BITS
from .revision import RESULTS

def main():
    rows = {}
    with (RESULTS/"paired.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if (r["method"], r["comparator"], r["block"]) == ("WDN","B","all"):
                rows[r["metric"], int(r["cap"]), int(r["bits"])] = r
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.right": False, "axes.spines.top": False})
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(7.02, 2.43))
    x = np.arange(len(CAPS))
    for ax, bit, label in zip(axes, BITS, ("FP32", "INT8", "INT4")):
        ax.grid(axis="y", color="#e3e8ed", linewidth=.5)
        ax.axhline(0, color="#404f59", lw=.8)
        for task, legend, color, marker in (
                ("early","First 64","#b34a19","^"),
                ("mix","Mixed","#263759","s"),
                ("recent","Last 64","#007765","o")):
            triples = np.array([[float(rows[task,c,bit][k]) for k in ("diff","lo95","hi95")]
                                for c in CAPS])
            y, lo, hi = triples.T
            ax.errorbar(x, y, yerr=np.stack((y-lo, hi-y)), fmt=marker+"-", ms=3.4,
                        color=color, mfc="white", mew=.9, lw=1.15, elinewidth=.8,
                        capsize=1.65, label=legend)
        ax.set_title(label, fontsize=9, weight="bold", pad=3)
        ax.set_xticks(x, list(map(str,CAPS)))
        ax.set_ylim(-.56,.15)
        ax.set_yticks(np.arange(-5,2)/10)
        ax.tick_params(length=2,width=.6,pad=2)
        ax.spines["left"].set_color("#84939e")
        ax.spines["bottom"].set_color("#84939e")
    axes[0].set_ylabel("MSE difference (WDN − B)", fontsize=8)
    fig.text(.53,.13,"Per-stream storage ceiling (KiB)",ha="center")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,
               frameon=False,bbox_to_anchor=(.53,-.024))
    fig.subplots_adjust(top=.89,bottom=.28,left=.093,right=.99,wspace=.11)
    path = ROOT.parents[1]/"papers"/"v3"/"adaptive-positions.pdf"
    fig.savefig(path,metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)

if __name__ == "__main__":
    main()
