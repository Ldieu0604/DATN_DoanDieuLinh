"""Check environment + data before launching long runs:   python code/check_env.py"""
import os
import sys
import importlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
ok = True

print("Python", sys.version.split()[0])
for mod in ["numpy", "pandas", "scipy", "matplotlib", "networkx", "tqdm", "rdkit", "torch", "torch_geometric"]:
    try:
        m = importlib.import_module(mod)
        print(f"  [ok] {mod} {getattr(m, '__version__', '')}")
    except Exception as e:
        ok = False
        print(f"  [MISSING] {mod}: {e}")

try:
    import torch
    print(f"  CUDA available: {torch.cuda.is_available()}",
          [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
except Exception:
    pass

need = ["Cell_line_RMA_proc_basalExp.txt", "Cell_list.csv", "drug_smiles.csv", "PANCANCER_IC.csv",
        "PANCANCER_Genetic_feature.csv", "Hybrid_Proteomics.npy"]
print("Data files (data/):")
for f in need:
    p = os.path.join("data", f)
    exists = os.path.exists(p)
    ok &= exists
    print(f"  [{'ok' if exists else 'MISSING'}] {f}" + (f"  ({os.path.getsize(p)/1e6:.1f} MB)" if exists else ""))
meth = [f for f in ("METH_CELLLINES_BEMs_PANCAN.csv", "METH_CELLLINES_BEMs_PANCAN2.csv") if os.path.exists(os.path.join("data", f))]
print(f"  [{'ok' if meth else 'MISSING'}] methylation: {meth or 'METH_CELLLINES_BEMs_PANCAN(2).csv'}")
ok &= bool(meth)

if os.path.exists(os.path.join("data", "Hybrid_Proteomics.npy")):
    import numpy as np, pandas as pd
    prot = np.load(os.path.join("data", "Hybrid_Proteomics.npy"), mmap_mode="r")
    n_cells = len(pd.read_csv(os.path.join("data", "Cell_list.csv")))
    match = prot.shape[0] == n_cells
    ok &= match
    print(f"  Hybrid_Proteomics shape {prot.shape} vs Cell_list rows {n_cells}: {'ok' if match else 'MISMATCH'}")

try:
    sys.path.insert(0, os.path.join(ROOT, "code"))
    from mol_bpe import Tokenizer
    import utils as _u, molecule as _m
    print(f"  utils    -> {_u.__file__}\n  molecule -> {_m.__file__}")
    tok = Tokenizer(os.path.join(ROOT, "code", "vocab.txt"))
    tree = tok("CC(=O)Oc1ccccc1C(=O)O")
    print(f"  [ok] fragment tokenizer (aspirin -> {len(tree.nodes)} fragments)")
except Exception as e:
    import traceback
    ok = False
    print(f"  [FAIL] fragment tokenizer: {e!r}")
    traceback.print_exc()
    print("  PYTHONPATH =", os.environ.get("PYTHONPATH", "(not set)"))
    print("  sys.path   =", sys.path[:6])

print("\nREADY" if ok else "\nNOT READY - fix the items above")
sys.exit(0 if ok else 1)
