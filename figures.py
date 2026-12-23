#paper figures from results/*.csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

S1, S2, S3, GRID, TXT, TXT2 = "#257de0", "#f47230", "#00b894", "#e6e6e6", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans"})
NAMES = {"mace": "MACE-MP-0", "chgnet": "CHGNet", "sevennet": "SevenNet-0",
         "orb_mptrj": "ORB (MPtrj only)", "orb_alex": "ORB (+Alexandria)",
         "mattersim": "MatterSim (large private data)"}

#figure 1: shift breaks benchmark-calibrated fdr
d = pd.read_csv("results/e1_shift.csv")
d = d[d.q != "threshold"].copy()
d["q"] = d.q.astype(float)
g = d.groupby(["model", "target", "q"]).fdp.agg(["mean", "std", "size"]).reset_index()
g["se"] = g["std"] / np.sqrt(g["size"])
order = ["mace", "chgnet", "sevennet", "orb_mptrj", "orb_alex", "mattersim"]
tg = [("step1_in_dist", "Same distribution (WBM step 1)", "#9c9c9c"),
      ("step5", "Shifted: WBM step 5", S1),
      ("step4-5_new_chemsys", "Shifted: steps 4-5, chemical systems new to MP", S2)]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, q in zip(axes, [0.1, 0.2]):
    for k, (t, lab, c) in enumerate(tg):
        sub = g[(g.q == q) & (g.target == t)].set_index("model").loc[order]
        y = np.arange(len(order)) + (k - 1) * 0.22
        ax.errorbar(sub["mean"], y, xerr=1.96 * sub["se"], fmt="o", ms=5, color=c,
                    ecolor=c, elinewidth=1, capsize=0, label=lab, mec="white", mew=1)
    ax.axvline(q, color=TXT, lw=1, ls="--")
    ax.text(q, 1.0, f" nominal {q}", color=TXT, fontsize=8, va="bottom", transform=ax.get_xaxis_transform())
    ax.set_xlim(0, 0.45)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_xlabel("Realized false discovery rate")
    ax.set_title(f"Target FDR {int(q*100)}%", fontsize=9, color=TXT, loc="left", pad=14)
axes[0].set_yticks(range(len(order)), [NAMES[m] for m in order])
axes[0].invert_yaxis()
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig("results/fig1_shift_fdr.png", dpi=200, bbox_inches="tight")
fig.savefig("results/fig1_shift_fdr.pdf", bbox_inches="tight")

#figure 2: designed calibration keeps fdr and gains power
e = pd.read_csv("results/e2_designed.csv")
e = e[e.method != "threshold"]
cfg = [("cfbh_benchmark_cal", "source", "Benchmark labels (no guarantee)", "#9c9c9c", "s"),
       ("wcs", "uniform", "Designed: uniform sample + WCS", S1, "o"),
       ("wcs", "tail", "Designed: near-hull sample + WCS", S2, "o")]
fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), sharex=True)
for col, model in enumerate(["mace", "chgnet"]):
    for meth, des, lab, c, mk in cfg:
        sub = e[(e.model == model) & (e.method == meth) & (e.design == des) & (e.q == 0.1)]
        a = sub.groupby("budget").agg(fdr=("fdp", "mean"), fse=("fdp", "sem"),
                                      disc=("discoveries", "mean"), dse=("discoveries", "sem"))
        axes[0, col].errorbar(a.index, a.fdr, yerr=1.96 * a.fse, marker=mk, ms=5, lw=2,
                              color=c, label=lab, mec="white", mew=1, capsize=0, elinewidth=1)
        axes[1, col].errorbar(a.index, a.disc, yerr=1.96 * a.dse, marker=mk, ms=5, lw=2,
                              color=c, label=lab, mec="white", mew=1, capsize=0, elinewidth=1)
    axes[0, col].axhline(0.1, color=TXT, lw=1, ls="--")
    axes[0, col].set_title(NAMES[model], fontsize=9, loc="left", color=TXT)
    axes[0, col].set_ylim(0, 0.25)
    axes[1, col].set_xscale("log")
    axes[1, col].set_xticks([100, 250, 500, 1000], ["100", "250", "500", "1,000"])
    axes[1, col].set_xlabel("Calibration budget (DFT labels)")
    for r in range(2):
        axes[r, col].grid(axis="y", color=GRID, lw=0.8)
axes[0, 0].set_ylabel("Realized FDR (target 10%)")
axes[1, 0].set_ylabel("Confirmed stable materials\nper 10,000-candidate campaign")
h, l = axes[1, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig("results/fig2_designed_calibration.png", dpi=200, bbox_inches="tight")
fig.savefig("results/fig2_designed_calibration.pdf", bbox_inches="tight")
print("done")
