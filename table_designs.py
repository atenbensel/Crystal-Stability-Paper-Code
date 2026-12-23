#appendix table: completed-hull fdr for every audit design, budget and label type
import pandas as pd
NAMES = {'mace': 'MACE-MP-0', 'chgnet': 'CHGNet', 'sevennet': 'SevenNet-0', 'orb_mptrj': 'ORB (MPtrj)',
         'orb_alex': 'ORB (+Alex.)', 'mattersim': 'MatterSim'}
d = pd.read_csv('results/hull_study.csv.gz')
g = d.groupby(['target', 'design', 'B', 'q', 'model'], dropna=False).fdp_full.mean()
lines = []
for q in (0.1, 0.2):
    lines.append(f'\\multicolumn{{9}}{{l}}{{$q={q}$}}\\\\')
    for m, nm in NAMES.items():
        cells = []
        for t in ('mp', 'aware', 'oracle'):
            for des, B in (('uniform', 250), ('uniform', 1000), ('screen', 250), ('screen', 1000))[::1]:
                pass
        row = [nm]
        for t in ('mp', 'aware'):
            for des, B in (('uniform', 250), ('uniform', 1000), ('screen', 250), ('screen', 1000)):
                row.append(f'{g[(t, des, B, q, m)]:.3f}')
        lines.append(' & '.join(row) + '\\\\')
thr = d[d.design == 'threshold'].groupby(['target', 'model']).fdp_full.mean()
tl = ['Threshold rule, MP score: ' + ', '.join(f'{NAMES[m]} {thr[("mp", m)]:.2f}' for m in NAMES),
      'Threshold rule, aware score: ' + ', '.join(f'{NAMES[m]} {thr[("aware", m)]:.2f}' for m in NAMES)]
open('results/table_designs.tex', 'w').write('\n'.join(lines))
open('results/table_threshold.txt', 'w').write('\n'.join(tl))
print('\n'.join(lines)); print('\n'.join(tl))
