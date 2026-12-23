#figure 2: completed-hull fdr of certified shortlists by calibration label, six potentials
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

S1, S2, GREY, GRID, TXT, TXT2 = '#257de0', '#f47230', '#9c9c9c', '#e6e6e6', '#191919', '#666666'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#bbbbbb', 'axes.labelcolor': TXT, 'xtick.color': TXT2,
                     'ytick.color': TXT2, 'axes.spines.top': False, 'axes.spines.right': False, 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
NAMES = {'mace': 'MACE-MP-0', 'chgnet': 'CHGNet', 'sevennet': 'SevenNet-0', 'orb_mptrj': 'ORB (MPtrj only)',
         'orb_alex': 'ORB (+Alexandria)', 'mattersim': 'MatterSim'}
order = list(NAMES)
d = pd.read_csv('results/hull_study.csv.gz')
d = d[(d.design == 'screen') & (d.B == 1000)]
g = d.groupby(['model', 'target', 'q']).fdp_full.agg(['mean', 'sem']).reset_index()
tg = [('mp', 'MP-hull labels', GREY), ('aware', 'Campaign-aware labels (one DFT per audit)', S1),
      ('oracle', 'WBM-completed-hull labels (oracle)', S2)]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, q in zip(axes, [0.1, 0.2]):
    for k, (t, lab, c) in enumerate(tg):
        sub = g[(g.q == q) & (g.target == t)].set_index('model').loc[order]
        y = np.arange(len(order)) + (k - 1) * 0.22
        ax.errorbar(sub['mean'], y, xerr=1.96 * sub['sem'], fmt='o', ms=5, color=c, ecolor=c, elinewidth=1,
                    capsize=0, label=lab, mec='white', mew=1)
    ax.axvline(q, color=TXT, lw=1, ls='--')
    ax.text(q, 1.0, f' target {q}', color=TXT, fontsize=8, va='bottom', transform=ax.get_xaxis_transform())
    ax.set_xlim(0, 0.7)
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.set_xlabel('FDR against the completed hull')
    ax.set_title(f'Target FDR {int(q*100)}%', fontsize=9, color=TXT, loc='left', pad=14)
axes[0].set_yticks(range(len(order)), [NAMES[m] for m in order])
axes[0].invert_yaxis()
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig('results/fig2_hull_fdr.png', dpi=200, bbox_inches='tight')
fig.savefig('results/fig2_hull_fdr.pdf', bbox_inches='tight')
