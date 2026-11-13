"""Which cell lines have GE / MUT / METH / PROT?    python code/omics_coverage.py

-> prints a summary of every omics combination
-> writes results/omics_coverage.csv (one row per cell line: has_ge, has_mut, has_meth, has_prot, n_ic50)
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
D = "data"

# master list = Cell_list.csv (row order of Hybrid_Proteomics.npy)
cl = pd.read_csv(os.path.join(D, "Cell_list.csv"))
cells = cl["Name"].astype(str).str.strip()
name_col = cl.columns[1] if len(cl.columns) > 1 else None

# GE: header of the expression file (DATA.<cosmic id>)
with open(os.path.join(D, "Cell_line_RMA_proc_basalExp.txt")) as f:
    ge_ids = {c.replace("DATA.", "").strip() for c in f.readline().rstrip("\n").split("\t")[2:]}

# MUT
mut_ids = set(pd.read_csv(os.path.join(D, "PANCANCER_Genetic_feature.csv"),
                          usecols=["cosmic_sample_id"])["cosmic_sample_id"].astype(str).str.strip())

# METH (wide or long file)
wide, long_ = os.path.join(D, "METH_CELLLINES_BEMs_PANCAN.csv"), os.path.join(D, "METH_CELLLINES_BEMs_PANCAN2.csv")
if os.path.exists(wide):
    meth_ids = set(pd.read_csv(wide, usecols=[0]).iloc[:, 0].astype(str).str.strip())
else:
    meth_ids = set(pd.read_csv(long_, usecols=["V1"])["V1"].astype(str).str.strip())

# PROT: a row counts as available if it is not entirely NaN / zero
prot = np.load(os.path.join(D, "Hybrid_Proteomics.npy"))
assert prot.shape[0] == len(cells), f"protein rows {prot.shape[0]} != Cell_list rows {len(cells)}"
has_prot = ~(np.isnan(prot).all(1) | (np.nan_to_num(prot) == 0).all(1))

# number of IC50 drug-cell pairs per cell
ic = pd.read_csv(os.path.join(D, "PANCANCER_IC.csv"), usecols=["Cosmic sample Id"])
n_ic50 = ic["Cosmic sample Id"].astype(str).str.strip().value_counts()

df = pd.DataFrame({
    "cosmic_id": cells,
    "cell_name": cl[name_col].astype(str).values if name_col else "",
    "has_ge": cells.isin(ge_ids).values,
    "has_mut": cells.isin(mut_ids).values,
    "has_meth": cells.isin(meth_ids).values,
    "has_prot": has_prot,
})
df["n_ic50"] = df["cosmic_id"].map(n_ic50).fillna(0).astype(int)
df["omics"] = df.apply(lambda r: "+".join(o.upper() for o in ("ge", "mut", "meth", "prot") if r["has_" + o]) or "none", axis=1)

print(f"Cell_list: {len(df)} cell lines\n")
print("Per omic:")
for o in ("ge", "mut", "meth", "prot"):
    print(f"  {o.upper():5s} {int(df['has_' + o].sum()):5d} cells")

print("\nCombinations (cells | IC50 pairs):")
combo = df.groupby("omics").agg(cells=("cosmic_id", "size"), ic50_pairs=("n_ic50", "sum")).sort_values("cells", ascending=False)
print(combo.to_string())

full = df.has_ge & df.has_mut & df.has_meth & df.has_prot
print(f"\nmode 'drop' (GE+MUT+METH+PROT): {int(full.sum())} cells, {int(df.loc[full, 'n_ic50'].sum())} IC50 pairs")
print(f"mode 'zero' (GE+PROT)         : {int((df.has_ge & df.has_prot).sum())} cells, "
      f"{int(df.loc[df.has_ge & df.has_prot, 'n_ic50'].sum())} IC50 pairs")
print("(IC50 pairs counted before dropping drugs without SMILES / fragments)")

os.makedirs("results", exist_ok=True)
out = os.path.join("results", "omics_coverage.csv")
df.to_csv(out, index=False)
print(f"\nPer-cell table -> {out}")

