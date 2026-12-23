#certification against mp-hull, campaign-aware and completed-hull labels, six potentials, uniform and screened audits
import sys
import zlib
from multiprocessing import Pool
import numpy as np
import pandas as pd
import cdlib as C

MODELS = ['mace', 'chgnet', 'sevennet', 'orb_mptrj', 'orb_alex', 'mattersim']
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
QS = (0.1, 0.2)
BUD = (250, 1000)
CAMP = 10000
TOL = 1e-6
EH = 'e_above_hull_mp2020_corrected_ppd_mp'

w = pd.read_pickle('wbm.pkl')
w['y'] = (w[EH] <= 0).values
lab = pd.read_pickle('labels_full.pkl')[['material_id', 'y_full']]
w = w.merge(lab, on='material_id', how='left')
w['y_full'] = w.y_full.fillna(False).astype(bool) & w.y

def auc(score, y):
    r = pd.Series(score).rank().to_numpy()
    n1 = y.sum(); n0 = len(y) - n1
    return (r[~y].sum() - n0 * (n0 + 1) / 2) / (n1 * n0)

def table(model):
    a = pd.read_csv(f'results/aware_scores_{model}.csv.gz')
    P = w[w.step >= 4].merge(a, on='material_id').dropna(subset=['pred_' + model, 'aware_' + model]).reset_index(drop=True)
    #aware label: dft energy against mp phases plus the potential's predicted-stable candidates
    P['dist_aware'] = P['aware_' + model] - (P['pred_' + model] - P[EH])
    P['y_aware'] = P.dist_aware <= TOL
    return P

def run(model):
    P = table(model)
    s_mp = P['pred_' + model].to_numpy(); s_aw = P['aware_' + model].to_numpy()
    y_mp = P.y.to_numpy(); y_aw = P.y_aware.to_numpy(); y_f = P.y_full.to_numpy()
    summ = dict(model=model, n=len(P), auc_mp=auc(s_mp, y_f), auc_aware=auc(s_aw, y_f),
                share_mp=y_mp.mean(), share_aware=y_aw.mean(), share_full=y_f.mean(),
                aware_false_stable=(y_aw & ~y_f).sum(), aware_false_unstable=(~y_aw & y_f).sum())
    combos = {'mp': (s_mp, y_mp), 'aware': (s_aw, y_aw), 'oracle': (s_aw, y_f)}
    rng = np.random.default_rng(zlib.crc32(model.encode()))
    rows = []
    for r in range(REPS):
        ii = rng.choice(len(P), CAMP, replace=False)
        for name, (s0, y0) in combos.items():
            s = s0[ii]; y = y0[ii]; yf = y_f[ii]
            thr = C.threshold(s)
            rows.append(dict(model=model, target=name, design='threshold', B=0, q=np.nan, rep=r, n_sel=len(thr),
                             fdp_target=1 - y[thr].mean() if len(thr) else 0, fdp_full=1 - yf[thr].mean() if len(thr) else 0,
                             stable_full=int(yf[thr].sum()), label_hits_full=0,
                             a_cnt=int((y[thr] & ~yf[thr]).sum()), c_cnt=int((~y[thr] & yf[thr]).sum())))
            order = np.argsort(s, kind='stable')
            for B in BUD:
                for design in ('uniform', 'screen'):
                    S = np.arange(CAMP) if design == 'uniform' else order[:max(3000, 5 * B)]
                    a = rng.choice(len(S), B, replace=False)
                    m = np.ones(len(S), bool); m[a] = False
                    ca, te = S[~m], S[m]
                    for q in QS:
                        sel = te[C.cfbh(s[ca], y[ca], s[te], q)]
                        k = len(sel)
                        rows.append(dict(model=model, target=name, design=design, B=B, q=q, rep=r, n_sel=k,
                                         fdp_target=(k - y[sel].sum()) / max(k, 1), fdp_full=(k - yf[sel].sum()) / max(k, 1),
                                         stable_full=int(yf[sel].sum()), label_hits_full=int(yf[ca].sum()),
                                         a_cnt=int((y[sel] & ~yf[sel]).sum()), c_cnt=int((~y[sel] & yf[sel]).sum())))
    return pd.DataFrame(rows), summ

if __name__ == '__main__':
    with Pool(4) as p: res = p.map(run, MODELS)
    df = pd.concat([r[0] for r in res]); sm = pd.DataFrame([r[1] for r in res])
    df.to_csv('results/hull_study.csv.gz', index=False); sm.to_csv('results/hull_study_summary.csv', index=False)
    print(sm.round(3).to_string())
    g = df.groupby(['model', 'target', 'design', 'B', 'q'], dropna=False)[['n_sel', 'fdp_target', 'fdp_full', 'stable_full']].mean().round(3)
    print(g.to_string())
