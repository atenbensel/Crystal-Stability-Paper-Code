#real-data experiments on matbench discovery / wbm
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import cdlib as C

MODELS = ["mace", "chgnet", "sevennet", "orb_mptrj", "orb_alex", "mattersim"]
Y_COL = "e_above_hull_mp2020_corrected_ppd_mp"


def load(path="wbm.pkl"):
    w = pd.read_pickle(path)
    w["y"] = w[Y_COL] <= 0
    return w


def e1(w, reps, rng, qs=(0.1, 0.2), n_cal=1000, campaign=10000):
    rows = []
    src = w[w.step == 1]
    targets = {
        "step5": w[w.step == 5],
        "step4-5_new_chemsys": w[(w.step >= 4) & (~w.cs_in_mp)],
        "step1_in_dist": w[w.step == 1],
    }
    for model in MODELS:
        col = "pred_" + model
        s = src.dropna(subset=[col])
        for tname, t in targets.items():
            t = t.dropna(subset=[col])
            for r in range(reps):
                ci = rng.choice(len(s), n_cal, replace=False)
                cal_pred = s[col].values[ci]
                cal_y = s.y.values[ci]
                ti = rng.choice(len(t), min(campaign, len(t)), replace=False)
                #keep calibration out of the pool
                if tname == "step1_in_dist":
                    ti = np.setdiff1d(ti, ci)
                tp = t[col].values[ti]
                ty = t.y.values[ti]
                for q in qs:
                    sel = C.cfbh(cal_pred, cal_y, tp, q)
                    ev = C.evaluate(sel, ty)
                    rows.append(dict(model=model, target=tname, q=q, rep=r, **ev))
                if r == 0:
                    ev = C.evaluate(C.threshold(tp), ty)
                    rows.append(dict(model=model, target=tname, q="threshold",
                                     rep=r, **ev))
    return pd.DataFrame(rows)


def e2(w, reps, rng, qs=(0.1, 0.2), budgets=(100, 250, 500, 1000),
       campaign=10000, wcs_reps=None):
    rows = []
    pool = w[w.step >= 4]
    src = w[w.step == 1]
    for model in ["mace", "chgnet"]:
        col = "pred_" + model
        P = pool.dropna(subset=[col])
        S = src.dropna(subset=[col])
        for r in range(reps):
            ii = rng.choice(len(P), campaign, replace=False)
            pred = P[col].values[ii]
            y = P.y.values[ii]
            #baseline: threshold screening (all predicted stable go to dft)
            ev = C.evaluate(C.threshold(pred), y)
            rows.append(dict(model=model, method="threshold", design="-",
                             budget=0, q=np.nan, rep=r, **ev))
            for B in budgets:
                #baseline: calibrate on b benchmark (step-1) labels
                ci = rng.choice(len(S), B, replace=False)
                for q in qs:
                    sel = C.cfbh(S[col].values[ci], S.y.values[ci], pred, q)
                    ev = C.evaluate(sel, y, n_cal=B, cal_pos=0)
                    rows.append(dict(model=model, method="cfbh_benchmark_cal",
                                     design="source", budget=B, q=q, rep=r, **ev))
                for design in ["uniform", "tail"]:
                    pi = C.design_probs(pred, B, design, tail=0.05,
                                        tail_share=0.7)
                    cal = C.draw_calibration(pi, rng)
                    t = ~cal
                    wts = (1 - pi) / pi
                    n_cal = int(cal.sum())
                    cal_pos = int(y[cal].sum())
                    for q in qs:
                        sel = C.wbh(pred[cal], y[cal], pred[t], wts[cal], wts[t], q)
                        rows.append(dict(model=model, method="wbh", design=design,
                                         budget=B, q=q, rep=r,
                                         **C.evaluate(sel, y[t], n_cal, cal_pos)))
                        if wcs_reps is None or r < wcs_reps:
                            sel = C.wcs(pred[cal], y[cal], pred[t], wts[cal], wts[t], q)
                            rows.append(dict(model=model, method="wcs", design=design,
                                             budget=B, q=q, rep=r,
                                             **C.evaluate(sel, y[t], n_cal, cal_pos)))
                        #naive: designed sample but weights ignored
                        sel = C.cfbh(pred[cal], y[cal], pred[t], q)
                        rows.append(dict(model=model, method="naive_unweighted",
                                         design=design, budget=B, q=q, rep=r,
                                         **C.evaluate(sel, y[t], n_cal, cal_pos)))
    return pd.DataFrame(rows)


def e4(w, reps, rng, qs=(0.1, 0.2), budgets=(250, 1000), campaign=10000):
    #h4: stability labels against the mp hull vs an mp+wbm completed hull
    lab = pd.read_pickle("labels_full.pkl")[["material_id", "y_full"]]
    w = w.merge(lab, on="material_id", how="left")
    rows = []
    pool = w[w.step >= 4]
    for model in ["mace", "chgnet"]:
        col = "pred_" + model
        P = pool.dropna(subset=[col])
        for r in range(reps):
            ii = rng.choice(len(P), campaign, replace=False)
            pred = P[col].values[ii]
            y_mp = P.y.values[ii]
            y_full = P.y_full.values[ii]
            for truth_name, truth in [("mp", y_mp), ("full", y_full)]:
                ev = C.evaluate(C.threshold(pred), truth)
                rows.append(dict(model=model, method="threshold", cal_labels="-",
                                 truth=truth_name, budget=0, q=np.nan, rep=r, **ev))
            for B in budgets:
                pi = C.design_probs(pred, B, "tail", tail=0.05, tail_share=0.7)
                cal = C.draw_calibration(pi, rng)
                t = ~cal
                wts = (1 - pi) / pi
                for cal_name, cal_y in [("mp", y_mp), ("full", y_full)]:
                    for q in qs:
                        sel = C.wbh(pred[cal], cal_y[cal], pred[t], wts[cal], wts[t], q)
                        for truth_name, truth in [("mp", y_mp), ("full", y_full)]:
                            ev = C.evaluate(sel, truth[t], int(cal.sum()),
                                            int(truth[cal].sum()))
                            rows.append(dict(model=model, method="wbh_tail",
                                             cal_labels=cal_name, truth=truth_name,
                                             budget=B, q=q, rep=r, **ev))
    return pd.DataFrame(rows)


def e5(w, reps, rng, qs=(0.1, 0.2), budgets=(250, 1000), campaign=10000):
    #campaign-aware score against completed-hull labels
    lab = pd.read_pickle("labels_full.pkl")[["material_id", "y_full"]]
    w = w.merge(lab, on="material_id", how="left")
    rows = []
    for model in ["mace", "chgnet"]:
        a = pd.read_csv(f"results/aware_scores_{model}.csv.gz")
        P = w[w.step >= 4].merge(a, on="material_id").dropna(subset=["pred_" + model, "aware_" + model])
        for r in range(reps):
            ii = rng.choice(len(P), campaign, replace=False)
            y = P.y_full.values[ii].astype(bool)
            for sname, scol in [("mp_hull_score", "pred_" + model), ("campaign_aware", "aware_" + model)]:
                pred = P[scol].values[ii]
                ev = C.evaluate(C.threshold(pred), y)
                rows.append(dict(model=model, score=sname, method="threshold", budget=0,
                                 q=np.nan, rep=r, **ev))
                for B in budgets:
                    pi = C.design_probs(pred, B, "tail", tail=0.05, tail_share=0.7)
                    cal = C.draw_calibration(pi, rng)
                    t = ~cal
                    wts = (1 - pi) / pi
                    for q in qs:
                        sel = C.wbh(pred[cal], y[cal], pred[t], wts[cal], wts[t], q)
                        rows.append(dict(model=model, score=sname, method="wbh_tail",
                                         budget=B, q=q, rep=r,
                                         **C.evaluate(sel, y[t], int(cal.sum()), int(y[cal].sum()))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--wcs-reps", type=int, default=100)
    ap.add_argument("--out", default="results")
    ap.add_argument("--only", default="e1,e2")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    w = load()
    rng = np.random.default_rng(20261207)
    if "e1" in a.only:
        d1 = e1(w, a.reps, rng)
        d1.to_csv(out / "e1_shift.csv", index=False)
    if "e2" in a.only:
        d2 = e2(w, a.reps, rng, wcs_reps=a.wcs_reps)
        d2.to_csv(out / "e2_designed.csv", index=False)
    if "e4" in a.only:
        d4 = e4(w, a.reps, rng)
        d4.to_csv(out / "e4_hull_noise.csv", index=False)
    if "e5" in a.only:
        d5 = e5(w, a.reps, rng)
        d5.to_csv(out / "e5_campaign_aware.csv", index=False)
    json.dump(vars(a), open(out / "run_config.json", "w"))
