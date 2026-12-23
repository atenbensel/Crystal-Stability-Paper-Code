#score-only pair and closure cost on the same e2 campaigns as hull_study.py
import zlib
from itertools import combinations
from multiprocessing import Pool
import numpy as np
import pandas as pd
import cdlib as C
from hull_study import MODELS, REPS, QS, BUD, CAMP, table, w

#wbm phases per chemical system, all rounds
cs_count = w.chemsys.value_counts().to_dict()

def subsystems(cs):
    el = cs.split('-')
    return {'-'.join(sorted(c)) for r in range(1, len(el) + 1) for c in combinations(el, r)}

def closure_count(chemsys_sel, ids_sel):
    #wbm competitors in every subsystem of the selected compositions, minus the selected crystals
    subs = set().union(*[subsystems(c) for c in set(chemsys_sel)]) if len(chemsys_sel) else set()
    return sum(cs_count.get(s, 0) for s in subs) - len(set(ids_sel))

def run(model):
    P = table(model)
    s_mp = P['pred_' + model].to_numpy(); s_aw = P['aware_' + model].to_numpy()
    y_mp = P.y.to_numpy(); y_aw = P.y_aware.to_numpy(); y_f = P.y_full.to_numpy()
    cs = P.chemsys.to_numpy(); ids = P.material_id.to_numpy()
    combos = {'mp': (s_mp, y_mp), 'aware': (s_aw, y_aw), 'oracle': (s_aw, y_f)}
    extra = {'mpscore_aware': (s_mp, y_aw), 'awscore_mp': (s_aw, y_mp)}
    #same campaign draws as hull_study.py
    rng = np.random.default_rng(zlib.crc32(model.encode()))
    rng2 = np.random.default_rng(zlib.crc32((model + 'extra').encode()))
    rows = []
    for r in range(REPS):
        ii = rng.choice(len(P), CAMP, replace=False)
        #replay the audit draws of hull_study.py so the next campaign matches
        for name in combos:
            for B in BUD:
                for design in ('uniform', 'screen'):
                    n = CAMP if design == 'uniform' else max(3000, 5 * B)
                    rng.choice(n, B, replace=False)
        for name, (s0, y0) in {**extra, 'aware': combos['aware']}.items():
            s = s0[ii]; y = y0[ii]; yf = y_f[ii]
            order = np.argsort(s, kind='stable')
            for B in BUD:
                for design in ('uniform', 'screen'):
                    S = np.arange(CAMP) if design == 'uniform' else order[:max(3000, 5 * B)]
                    a = rng2.choice(len(S), B, replace=False)
                    m = np.ones(len(S), bool); m[a] = False
                    ca, te = S[~m], S[m]
                    for q in QS:
                        sel = te[C.cfbh(s[ca], y[ca], s[te], q)]
                        k = len(sel)
                        row = dict(model=model, target=name, design=design, B=B, q=q, rep=r, n_sel=k,
                                   fdp_full=(k - yf[sel].sum()) / max(k, 1), stable_full=int(yf[sel].sum()))
                        if name == 'aware':
                            row['closure'] = closure_count(cs[ii][sel], ids[ii][sel])
                        rows.append(row)
    return pd.DataFrame(rows)

if __name__ == '__main__':
    with Pool(4) as p: res = p.map(run, MODELS)
    df = pd.concat(res); df.to_csv('results/hull_extra.csv.gz', index=False)
    g = df.groupby(['model', 'target', 'design', 'B', 'q'])[['n_sel', 'fdp_full', 'closure']].mean().round(3)
    print(g.to_string())
