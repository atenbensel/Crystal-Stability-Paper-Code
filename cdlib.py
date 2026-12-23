#certified discovery: conformal selection for ml-guided materials screening
from __future__ import annotations

import numpy as np

#benjamini-hochberg

def bh(p: np.ndarray, q: float) -> np.ndarray:
    #indices rejected by bh at level q
    m = len(p)
    if m == 0:
        return np.array([], dtype=int)
    order = np.argsort(p, kind="stable")
    ps = p[order]
    ok = ps <= q * np.arange(1, m + 1) / m
    if not ok.any():
        return np.array([], dtype=int)
    k = np.nonzero(ok)[0].max() + 1
    return order[:k]


#conformal p-values for "select if stable" (clipped score)
#score: v = m * 1{stable} + pred (m = +inf). for calibration nulls
#(unstable) v = pred; calibration positives never count. for a test
#candidate we use vhat = pred (its score if it were a null).


def _null_cum(cal_pred, cal_y, cal_w):
    #sorted calibration-null scores and cumulative weights
    null = ~cal_y
    s = cal_pred[null]
    ws = cal_w[null]
    o = np.argsort(s, kind="stable")
    return s[o], np.concatenate([[0.0], np.cumsum(ws[o])])


def conformal_pvalues(cal_pred, cal_y, test_pred, cal_w=None, test_w=None,
                      rng=None):
    #weighted conformal p-values (unweighted if weights are none)
    n = len(cal_pred)
    cal_w = np.ones(n) if cal_w is None else np.asarray(cal_w, float)
    test_w = np.ones(len(test_pred)) if test_w is None else np.asarray(test_w, float)
    s, cw = _null_cum(cal_pred, cal_y, cal_w)
    lo = np.searchsorted(s, test_pred, side="left")
    hi = np.searchsorted(s, test_pred, side="right")
    below = cw[lo]
    ties = cw[hi] - cw[lo]
    W = cal_w.sum()
    u = 1.0 if rng is None else rng.uniform(size=len(test_pred))
    return (below + u * (ties + test_w)) / (W + test_w)


#selection procedures

def cfbh(cal_pred, cal_y, test_pred, q):
    p = conformal_pvalues(cal_pred, cal_y, test_pred)
    return bh(p, q)


def wbh(cal_pred, cal_y, test_pred, cal_w, test_w, q):
    p = conformal_pvalues(cal_pred, cal_y, test_pred, cal_w, test_w)
    return bh(p, q)


def wcs(cal_pred, cal_y, test_pred, cal_w, test_w, q):
    #weighted conformalized selection, deterministic pruning
    m = len(test_pred)
    test_w = np.asarray(test_w, float)
    s, cw = _null_cum(cal_pred, cal_y, np.asarray(cal_w, float))
    W = float(np.sum(cal_w))
    #weighted nulls below
    A = cw[np.searchsorted(s, test_pred, side="left")]
    p = (A + cal_ties(s, cw, test_pred) + test_w) / (W + test_w)

    order = np.argsort(test_pred, kind="stable")
    A_sorted = A[order] + cal_ties(s, cw, test_pred)[order]
    pred_sorted = test_pred[order]
    thr = q * np.arange(1, m + 1) / m
    cand = np.nonzero(p <= q)[0]
    Rsize = np.zeros(m, dtype=int)
    for j in cand:
        wj = test_w[j]
        #p^{(j)}_l for all l in sorted order; j itself set to 0
        pj_all = (A_sorted + wj * (pred_sorted > test_pred[j])) / (W + wj)
        pos = np.searchsorted(pred_sorted, test_pred[j], side="left")
        #remove j's own entry and prepend 0 (sorted order is preserved)
        mask = np.ones(m, dtype=bool)
        #find j's index in sorted order (handle ties)
        jj = np.nonzero(order == j)[0][0]
        mask[jj] = False
        vals = np.concatenate([[0.0], pj_all[mask]])
        ok = vals <= thr
        Rsize[j] = (np.nonzero(ok)[0].max() + 1) if ok.any() else 0
    R1 = cand[p[cand] <= q * Rsize[cand] / m]
    if len(R1) == 0:
        return R1
    sizes = np.sort(Rsize[R1])
    r_star = 0
    for r in range(1, len(R1) + 1):
        if np.sum(sizes <= r) >= r:
            r_star = r
    return R1[Rsize[R1] <= r_star]


def cal_ties(s, cw, x):
    lo = np.searchsorted(s, x, side="left")
    hi = np.searchsorted(s, x, side="right")
    return cw[hi] - cw[lo]


def threshold(test_pred, t=0.0):
    return np.nonzero(test_pred <= t)[0]


#designed calibration

def design_probs(pred, budget, kind="uniform", strata=None, tail=0.1,
                 tail_share=0.7, pi_min=None, pi_max=0.95):
    #inclusion probabilities pi with sum(pi) ~= budget
    N = len(pred)
    if kind == "uniform":
        g = np.ones(N)
    elif kind == "tail":
        inside = pred <= tail
        g = np.where(inside, tail_share / max(inside.sum(), 1),
                     (1 - tail_share) / max((~inside).sum(), 1))
    elif kind == "strata":
        labs, inv, cnt = np.unique(strata, return_inverse=True, return_counts=True)
        g = 1.0 / cnt[inv]
    else:
        raise ValueError(kind)
    pi = budget * g / g.sum()
    if pi_min is not None:
        pi = np.maximum(pi, pi_min)
    return np.clip(pi, 1e-12, pi_max)


def draw_calibration(pi, rng):
    #poisson sampling: independent bernoulli(pi_i)
    return rng.uniform(size=len(pi)) < pi


#metrics and ledger

def evaluate(sel, test_y, n_cal=0, cal_pos=0):
    k = len(sel)
    tp = int(test_y[sel].sum()) if k else 0
    fdp = (k - tp) / k if k else 0.0
    total_pos = int(test_y.sum())
    power = tp / total_pos if total_pos else 0.0
    dft_calls = n_cal + k
    discoveries = tp + cal_pos
    return dict(n_sel=k, tp=tp, fdp=fdp, power=power, n_cal=n_cal,
                cal_pos=cal_pos, dft_calls=dft_calls,
                discoveries=discoveries,
                dft_per_discovery=dft_calls / discoveries if discoveries else np.inf)
