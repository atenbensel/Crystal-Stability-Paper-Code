#h4, fast version: completed-hull labels for mp-stable wbm candidates
import re
import time
from collections import defaultdict
from itertools import combinations

import pandas as pd
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.core import Composition

w = pd.read_csv("data/data_wbm_2023-12-13-wbm-summary.csv.gz")
m = pd.read_csv("data/data_mp_2023-01-10-mp-energies.csv.gz")
EH = "e_above_hull_mp2020_corrected_ppd_mp"
els = lambda f: frozenset(re.findall("[A-Z][a-z]?", f))


def entry(mid, f, e, tag):
    c = Composition(f)
    return PDEntry(c, e * c.num_atoms, name=mid, attribute=tag)


phases_by_sys = defaultdict(list)
for mid, f, e in zip(m.material_id, m.formula, m.formation_energy_per_atom):
    if isinstance(f, str) and pd.notna(e):
        phases_by_sys[els(f)].append(entry(mid, f, e, "mp"))
wst = w[(w[EH] <= 0) & w.e_form_per_atom_mp2020_corrected.notna()]
for mid, f, e in zip(wst.material_id, wst.formula, wst.e_form_per_atom_mp2020_corrected):
    phases_by_sys[els(f)].append(entry(mid, f, e, "wbm"))
all_els = set().union(*phases_by_sys)

targets = wst[wst.unique_prototype]
by_sys = defaultdict(list)
for mid, f, e in zip(targets.material_id, targets.formula, targets.e_form_per_atom_mp2020_corrected):
    by_sys[els(f)].append(entry(mid, f, e, "target"))
print(len(targets), "targets in", len(by_sys), "chemical systems", flush=True)

rows, t0 = [], time.time()
for k, (sysels, tents) in enumerate(by_sys.items()):
    el_list = sorted(sysels)
    sub = []
    for r in range(1, len(el_list) + 1):
        for combo in combinations(el_list, r):
            sub.extend(phases_by_sys.get(frozenset(combo), []))
    refs = [PDEntry(Composition(el), 0.0, name=el, attribute="ref") for el in sysels]
    mp_only = [p for p in sub if p.attribute == "mp"] + refs
    pd_mp = PhaseDiagram(mp_only)
    pd_full = PhaseDiagram(sub + refs)
    for t in tents:
        rows.append((t.name, pd_mp.get_e_above_hull(t, allow_negative=True),
                     pd_full.get_e_above_hull(t, allow_negative=True)))
    if k % 2000 == 0:
        print(k, round(time.time() - t0), "s", flush=True)

out = pd.DataFrame(rows, columns=["material_id", "ehull_mp_recomputed", "ehull_full"])
out.to_csv("results/hulls_completed.csv.gz", index=False)
print(out.describe())

#labels used by experiments.py --only e4
wb = pd.read_pickle("wbm.pkl")[["material_id", EH]]
lab = wb.merge(out, on="material_id", how="left")
lab["y_mp"] = lab[EH] <= 0
lab["y_full"] = lab.y_mp & (lab.ehull_full.fillna(1) <= 1e-6)
lab[["material_id", "y_mp", "y_full", "ehull_full"]].to_pickle("labels_full.pkl")
print("kept stable after completion:", round(lab.y_full.sum() / lab.y_mp.sum(), 3))
