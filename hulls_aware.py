#campaign-aware score: predicted distance to a hull built from mp dft phases plus the potential's own predictions for every wbm candidate
#negative score means the candidate would sit on that predicted hull, measured against all other phases
import re
import sys
import time
from collections import defaultdict
from itertools import combinations

import pandas as pd
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.core import Composition

MODEL = sys.argv[1] if len(sys.argv) > 1 else "mace"
FRAC = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
FILES = {"mace": "data/models_mace_2023-12-11-mace-wbm-IS2RE-FIRE.csv.gz",
         "chgnet": "data/models_chgnet_2023-12-21-chgnet-0.3.0-wbm-IS2RE.csv.gz",
         "sevennet": "data/models_sevennet_2024-07-11-sevennet-preds.csv.gz",
         "orb_mptrj": "data/models_orb_orbff-mptrj-only-v1-20240827.csv.gz",
         "orb_alex": "data/models_orb_orbff-v1-20240827.csv.gz",
         "mattersim": "data/models_mattersim_mattersim-wbm-IS2RE.csv.gz"}
EH = "e_above_hull_mp2020_corrected_ppd_mp"
els = lambda f: frozenset(re.findall("[A-Z][a-z]?", f))

w = pd.read_csv("data/data_wbm_2023-12-13-wbm-summary.csv.gz")
m = pd.read_csv("data/data_mp_2023-01-10-mp-energies.csv.gz")
p = pd.read_csv(FILES[MODEL])
col = [c for c in p.columns if c.startswith("e_form_per_atom")][0]
p = p.drop_duplicates("material_id").set_index("material_id")[col]
w["eform_pred"] = w.material_id.map(p)
w["ehull_pred_mp"] = w[EH] + (w.eform_pred - w.e_form_per_atom_mp2020_corrected)
#drop diverged relaxations (one sevennet prediction is -2.5e33 ev/atom)
w.loc[w.eform_pred.abs() > 10, "eform_pred"] = float("nan")
w["ehull_pred_mp"] = w[EH] + (w.eform_pred - w.e_form_per_atom_mp2020_corrected)
w = w.dropna(subset=["eform_pred", "ehull_pred_mp"])


def entry(mid, f, e, tag):
    c = Composition(f)
    return PDEntry(c, e * c.num_atoms, name=mid, attribute=tag)


phases = defaultdict(list)
for mid, f, e in zip(m.material_id, m.formula, m.formation_energy_per_atom):
    if isinstance(f, str) and pd.notna(e):
        phases[els(f)].append(entry(mid, f, e, "mp"))
#only candidates predicted at or below the mp hull can become vertices of the predicted hull
low = w[w.ehull_pred_mp <= 0]
#campaign-size ablation: keep a random share of wbm candidates as the pool whose predictions enter the hull
if FRAC < 1:
    keep = w.material_id.sample(frac=FRAC, random_state=0)
    low = low[low.material_id.isin(keep)]
for mid, f, e in zip(low.material_id, low.formula, low.eform_pred):
    phases[els(f)].append(entry(mid, f, e, "pred"))

step = w.material_id.str.split("-").str[1].astype(int)
tg = w[w.unique_prototype & (step >= 4)]
by_sys = defaultdict(list)
for mid, f, e in zip(tg.material_id, tg.formula, tg.eform_pred):
    by_sys[els(f)].append(entry(mid, f, e, "target"))
print(MODEL, len(tg), "targets in", len(by_sys), "systems", flush=True)

rows, t0 = [], time.time()
for k, (sysels, tents) in enumerate(by_sys.items()):
    el = sorted(sysels)
    sub = [q for r in range(1, len(el) + 1) for c in combinations(el, r)
           for q in phases.get(frozenset(c), [])]
    refs = [PDEntry(Composition(x), 0.0, name=x, attribute="ref") for x in el]
    pdg = PhaseDiagram(sub + refs)
    for t in tents:
        #drop the target's own predicted copy so the score is its distance to every other phase
        others = [q for q in sub if q.name != t.name]
        if len(others) != len(sub):
            pdo = PhaseDiagram(others + refs)
            s = pdo.get_e_above_hull(t, allow_negative=True)
        else:
            s = pdg.get_e_above_hull(t, allow_negative=True)
        rows.append((t.name, s))
    if k % 2000 == 0:
        print(k, round(time.time() - t0), "s", flush=True)

out = pd.DataFrame(rows, columns=["material_id", f"aware_{MODEL}"])
tag = "" if FRAC >= 1 else f"_f{FRAC:g}"
out.to_csv(f"results/aware_scores_{MODEL}{tag}.csv.gz", index=False)
print(out.describe())
