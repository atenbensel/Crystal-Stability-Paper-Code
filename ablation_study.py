#campaign-size ablation: campaign-aware labels built from a random share of the wbm pool
import zlib
from multiprocessing import Pool
import numpy as np
import pandas as pd
import cdlib as C
import hull_study as H

FRACS = (0.04, 0.2, 0.5, 1.0)
MODELS = ('mace', 'mattersim', 'orb_alex')

def run(arg):
    model, f = arg
    tag = '' if f >= 1 else f'_f{f:g}'
    a = pd.read_csv(f'results/aware_scores_{model}{tag}.csv.gz')
    P = H.w[H.w.step >= 4].merge(a, on='material_id').dropna(subset=['pred_' + model, 'aware_' + model]).reset_index(drop=True)
    P['y_aware'] = (P['aware_' + model] - (P['pred_' + model] - P[H.EH])) <= H.TOL
    s = P['aware_' + model].to_numpy(); y0 = P.y_aware.to_numpy(); yf0 = P.y_full.to_numpy()
    rng = np.random.default_rng(zlib.crc32(f'{model}{f}'.encode()))
    rows = []
    for r in range(200):
        ii = rng.choice(len(P), H.CAMP, replace=False)
        ss, y, yf = s[ii], y0[ii], yf0[ii]
        S = np.argsort(ss, kind='stable')[:5000]
        a = rng.choice(len(S), 1000, replace=False)
        m = np.ones(len(S), bool); m[a] = False
        ca, te = S[~m], S[m]
        for q in (0.1, 0.2):
            sel = te[C.cfbh(ss[ca], y[ca], ss[te], q)]
            k = len(sel)
            rows.append(dict(model=model, frac=f, q=q, rep=r, n_sel=k, fdp_full=(k - yf[sel].sum()) / max(k, 1),
                             stable_full=int(yf[sel].sum()), a_sh=(y[sel] & ~yf[sel]).sum() / max(k, 1),
                             c_sh=(~y[sel] & yf[sel]).sum() / max(k, 1)))
    rows.append(dict(model=model, frac=f, q=np.nan, rep=-1, n_sel=len(P), fdp_full=np.nan, stable_full=int(y0.sum()),
                     a_sh=(y0 & ~yf0).sum(), c_sh=(~y0 & yf0).sum()))
    return pd.DataFrame(rows)

if __name__ == '__main__':
    with Pool(4) as p: df = pd.concat(p.map(run, [(m, f) for m in MODELS for f in FRACS]))
    df.to_csv('results/ablation_pool.csv', index=False)
    run_ = df[df.rep >= 0]
    print(run_.groupby(['model', 'frac', 'q'])[['n_sel', 'fdp_full', 'stable_full', 'a_sh', 'c_sh']].mean().round(3).to_string())
    print(df[df.rep < 0][['model', 'frac', 'stable_full', 'a_sh', 'c_sh']].to_string())
