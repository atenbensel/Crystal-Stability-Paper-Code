#appendix table: campaign-aware fdr with 95% intervals and yield against the oracle, every audit design
import numpy as np
import pandas as pd

NAMES = {'mace': 'MACE-MP-0', 'chgnet': 'CHGNet', 'sevennet': 'SevenNet-0', 'orb_mptrj': 'ORB (MPtrj)',
         'orb_alex': 'ORB (+Alex.)', 'mattersim': 'MatterSim'}
d = pd.read_csv('results/hull_study.csv.gz')
d = d[d.design != 'threshold']
key = ['model', 'design', 'B', 'q']
aw = d[d.target == 'aware'].groupby(key)
fdr = aw.fdp_full.mean(); half = 1.96 * aw.fdp_full.std(ddof=1) / np.sqrt(aw.size())
ya = aw.stable_full.mean(); yo = d[d.target == 'oracle'].groupby(key).stable_full.mean()
lines = []
for m in NAMES:
    for des, dn in (('screen', 'Screened'), ('uniform', 'Uniform')):
        for B in (250, 1000):
            cells = []
            for q in (0.1, 0.2):
                k = (m, des, B, q)
                cells.append(f'{fdr[k]:.3f} [{max(0, fdr[k]-half[k]):.3f}, {fdr[k]+half[k]:.3f}] & {ya[k]:.0f} / {yo[k]:.0f}')
            name = NAMES[m] if des == 'screen' and B == 250 else ''
            lines.append(f'{name} & {dn} & {B:,} & ' .replace(',', '{,}') + ' & '.join(cells) + r'\\')
    if m != 'mattersim': lines.append(r'\addlinespace')
open('results/table_yield.tex', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines[:6]))
