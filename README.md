# Crystal-Stability-Paper-Code

Code and results for "Certified Crystal Stability Depends on the Reference Hull: Campaign-Aware Labels Restore False Discovery Rate Control When Predictions Cover Competing Phases" by Anna ten Bensel.

All input data come from Matbench Discovery version 1.3.1 (tag v1.3.1). `prepare_data.py` downloads the WBM candidates, the DFT labels, the MP reference energies and the model predictions from GitHub (about 40 MB). Everything runs on four CPU cores without a GPU.

## Setup

```
pip install -r requirements.txt
python prepare_data.py
```

`prepare_data.py` writes `wbm.pkl`, the 215,488 WBM candidates with predictions for the six potentials.

## Run order

| Step | Command | Output | Paper |
|---|---|---|---|
| 1 | `python hulls_fast.py` | `labels_full.pkl`, `results/hulls_completed.csv.gz` | MP-only and WBM-completed hulls, Section 3.2 |
| 2 | `python hulls_aware.py <model>` for mace, chgnet, sevennet, orb_mptrj, orb_alex, mattersim | `results/aware_scores_<model>.csv.gz` | campaign-aware scores and labels |
| 3 | `python hull_study.py 200` | `results/hull_study.csv.gz`, `results/hull_study_summary.csv` | Experiment E2, Tables 1, 2 and 4, Figure 2 |
| 4 | `python hull_extra.py` | `results/hull_extra.csv.gz` | score-only pairs and closure cost, Sections 3.4 and 4 |
| 5 | `sh run_ablation.sh`, then `python ablation_study.py` | `results/aware_scores_<model>_f<frac>.csv.gz`, `results/ablation_pool.csv` | Experiment E3, Table 3 |
| 6 | `python experiments.py --only e1` | `results/e1_shift.csv` | Experiment E1, Figure 1 |
| 7 | `python table_designs.py`, `python table_yield.py` | `results/table_designs.tex`, `results/table_yield.tex` | Tables 4 and 5 |
| 8 | `python figures.py`, `python figures_hull.py` | `results/fig1_shift_fdr.pdf`, `results/fig2_hull_fdr.pdf` | Figures 1 and 2 |

Step 2 takes about 5 minutes per potential. Step 3 takes under a minute. Every campaign uses a fixed seed from `zlib.crc32` of the model name, so reruns give the same numbers.

## Files

- `cdlib.py`: conformal selection with Benjamini-Hochberg, weighted p-values and weighted conformalized selection with pruning.
- `test_cdlib.py`: simulation check of false discovery rate control for each method.
- `results/`: campaign-aware scores for every potential and pool fraction, completed-hull distances for the 32,942 MP-stable candidates, per-campaign results of E1, E2 and E3, the appendix tables and the figures.

`labels_full.pkl` and `wbm.pkl` are rebuilt by steps 1 and setup, so the repository does not store them.
