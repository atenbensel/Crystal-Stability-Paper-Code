#download matbench discovery v1.3.1 files from github and build wbm.pkl
import re
import urllib.request
from pathlib import Path

import pandas as pd

BASE = "https://raw.githubusercontent.com/janosh/matbench-discovery/v1.3.1/"
FILES = {
    "wbm": "data/wbm/2023-12-13-wbm-summary.csv.gz",
    "mp": "data/mp/2023-01-10-mp-energies.csv.gz",
    "mace": "models/mace/2023-12-11-mace-wbm-IS2RE-FIRE.csv.gz",
    "chgnet": "models/chgnet/2023-12-21-chgnet-0.3.0-wbm-IS2RE.csv.gz",
    "orb_alex": "models/orb/orbff-v1-20240827.csv.gz",
    "orb_mptrj": "models/orb/orbff-mptrj-only-v1-20240827.csv.gz",
    "mattersim": "models/mattersim/mattersim-wbm-IS2RE.csv.gz",
    "sevennet": "models/sevennet/2024-07-11-sevennet-preds.csv.gz",
    "m3gnet": "models/m3gnet/2023-12-28-m3gnet-wbm-IS2RE.csv.gz",
    "megnet": "models/megnet/2022-11-18-megnet-wbm-IS2RE.csv.gz",
}
D = Path("data")
D.mkdir(exist_ok=True)


def get(key):
    p = D / FILES[key].replace("/", "_")
    if not p.exists():
        urllib.request.urlretrieve(BASE + FILES[key], p)
    return p


w = pd.read_csv(get("wbm"))
m = pd.read_csv(get("mp"))
w = w[w.unique_prototype].copy()
w["step"] = w.material_id.str.split("-").str[1].astype(int)
anon = lambda s: s.split(":")[0] if isinstance(s, str) else None
w["proto"] = w.wyckoff_spglib_initial_structure.map(anon)
w["proto_in_mp"] = w.proto.isin(set(m.wyckoff_spglib.dropna().map(anon)))
cs = lambda f: "-".join(sorted(set(re.findall("[A-Z][a-z]?", f)))) if isinstance(f, str) else None
w["chemsys"] = w.formula.map(cs)
w["cs_in_mp"] = w.chemsys.isin(set(m.formula.map(cs)))
y = w.e_above_hull_mp2020_corrected_ppd_mp
for key in FILES:
    if key in ("wbm", "mp"):
        continue
    d = pd.read_csv(get(key))
    col = [c for c in d.columns if c.startswith("e_form_per_atom")][0]
    d = d.drop_duplicates("material_id").set_index("material_id")[col]
    w["pred_" + key] = y + (w.material_id.map(d) - w.e_form_per_atom_mp2020_corrected)
w.to_pickle("wbm.pkl")
print(len(w), "candidates; MACE-MP-0 MAE",
      round((w.pred_mace - y).abs().mean(), 3), "eV/atom (leaderboard: 0.057)")
