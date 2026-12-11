"""Run experiment scenarios sequentially (safe for nohup).

Examples (run from the project root):
    python code/run_scenarios.py --missing drop --scenarios G1,G2 --gpu 0
    python code/run_scenarios.py --missing drop --group A --gpu 1
    python code/run_scenarios.py --missing drop --group C --best gate --seeds 42,0,1
    python code/run_scenarios.py --missing zero --scenarios G4 --gpu 0
    python code/run_scenarios.py --list

Each run -> results/<missing>/<split>/<scenario>/seed<seed>/  (train.log, result.csv, best_model.pt, ...)
Finished runs (file DONE present) are skipped, so the same command can be relaunched to resume.
"""
import os
import sys
import json
import time
import shlex
import argparse
import subprocess

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE_DIR)
os.chdir(ROOT)

# name -> training.py arguments (without seed). {best} is replaced by --best
SCENARIOS = {
    # ---- G. GraOmicDRP baseline: flat late fusion (concat_raw) ----
    "G1_graomic_3omics_nofrag": "--omics ge,mut,meth --cell_fusion concat_raw --no_frag",
    "G2_graomic_3omics":        "--omics ge,mut,meth --cell_fusion concat_raw",
    "G3_graomic_4omics":        "--omics ge,mut,meth,prot --cell_fusion concat_raw",
    "G4_ge_prot_raw":           "--omics ge,prot --cell_fusion concat_raw",
    # ---- A. Cell-branch fusion comparison (4 omics) ----
    "A1_concat":                "--omics ge,mut,meth,prot --cell_fusion concat",
    "A2_gate":                  "--omics ge,mut,meth,prot --cell_fusion gate",
    "A3_gated_residual":        "--omics ge,mut,meth,prot --cell_fusion gated_residual",
    "A4_attenti"
    "on":             "--omics ge,mut,meth,prot --cell_fusion attention",
    "A5_hierarchical":          "--omics ge,mut,meth,prot --cell_fusion hierarchical",
    # ---- B. Omics baselines (same cells / split) ----
    "B1_ge_only":               "--omics ge",
    "B2_ge_prot":               "--omics ge,prot --cell_fusion concat",
    "B3_ge_mut_meth":           "--omics ge,mut,meth --cell_fusion concat",
    # ---- C. Leave-one-out with the best fusion ----
    "C1_no_ge":                 "--omics mut,meth,prot --cell_fusion {best}",
    "C2_no_mut":                "--omics ge,meth,prot --cell_fusion {best}",
    "C3_no_meth":               "--omics ge,mut,prot --cell_fusion {best}",
    "C4_no_prot":               "--omics ge,mut,meth --cell_fusion {best}",
    # ---- E. GE + PROT with different cell fusions (compare with B2 concat / G4 concat_raw) ----
    "E1_ge_prot_gate":          "--omics ge,prot --cell_fusion gate",
    "E2_ge_prot_gated_res":     "--omics ge,prot --cell_fusion gated_residual",
    "E3_ge_prot_attention":     "--omics ge,prot --cell_fusion attention",
    "E4_ge_prot_hierarchical":  "--omics ge,prot --cell_fusion hierarchical",
    # ---- F. Best fusions + CellGraphGCN (MoGCN-inspired cell-cell graph) ----
    "F1_4omics_gate_gcn":        "--omics ge,mut,meth,prot --cell_fusion gate --cell_gcn",
    "F2_4omics_attention_gcn":   "--omics ge,mut,meth,prot --cell_fusion attention --cell_gcn",
    "F3_4omics_concat_gcn":      "--omics ge,mut,meth,prot --cell_fusion concat --cell_gcn",
    "F4_ge_prot_gate_gcn":       "--omics ge,prot --cell_fusion gate --cell_gcn",
    "F5_3omics_gate_gcn":        "--omics ge,mut,meth --cell_fusion gate --cell_gcn",
    "F6_3omics_attention_gcn":   "--omics ge,mut,meth --cell_fusion attention --cell_gcn",

    # ---- M. Full MoGCN cell branch (AE + SNF + GCN) — y hệt bài báo gốc ----
    # mogcn_ae  : chỉ AE stage (MMAE encoder + weighted-sum latent), không GCN
    # mogcn     : đầy đủ 2 stage: MMAE encoder + CellGraphGCN trên SNF graph
    "M1_4omics_mogcn_ae":        "--omics ge,mut,meth,prot --cell_fusion mogcn_ae",
    "M2_4omics_mogcn":           "--omics ge,mut,meth,prot --cell_fusion mogcn --cell_gcn",
    "M3_ge_prot_mogcn_ae":       "--omics ge,prot --cell_fusion mogcn_ae",
    "M4_ge_prot_mogcn":          "--omics ge,prot --cell_fusion mogcn --cell_gcn",
    "M5_3omics_mogcn_ae":        "--omics ge,mut,meth --cell_fusion mogcn_ae",
    "M6_3omics_mogcn":           "--omics ge,mut,meth --cell_fusion mogcn --cell_gcn",
}
PREPROCESS_CHOICE = {"mix": 0, "blind": 2, "cell_blind": 3}
SPLIT_SUFFIX = {"mix": "_mix", "blind": "_blind", "cell_blind": "_cell_blind"}


def log(msg):
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg, flush=True)


def scenario_args(name, best):
    """Fill {best}. 'hierarchical' needs protein: for C4 (no protein) fall back to 'concat' (then C4 == B3)."""
    args = SCENARIOS[name].format(best=best)
    omics = shlex.split(args)[shlex.split(args).index("--omics") + 1].split(",")
    if "--cell_fusion hierarchical" in args and "prot" not in omics:
        log(f"NOTE: {name} has no protein -> 'hierarchical' is impossible, using 'concat' instead (same as B3)")
        args = args.replace("--cell_fusion hierarchical", "--cell_fusion concat")
    return args


def resolve(names, group):
    if group:
        if group == "all":
            return list(SCENARIOS)
        return [n for n in SCENARIOS if n.split("_")[0].startswith(group.upper())]
    out = []
    for n in names.split(","):
        n = n.strip()
        if not n:
            continue
        hits = [k for k in SCENARIOS if k == n or k.split("_")[0] == n]   # allow short ids like "A2"
        if not hits:
            sys.exit(f"Unknown scenario '{n}'. Use --list to see all scenarios.")
        out += hits
    return out


def ensure_preprocessed(missing, split, seed_split):
    """Run preprocess.py once per (missing, split). Uses a lock so parallel runners do not collide."""
    proc_dir = os.path.join("data", "processed")
    os.makedirs(proc_dir, exist_ok=True)
    done = os.path.join(proc_dir, f"PREPROCESS_{missing}_{split}_DONE")
    lock = os.path.join(proc_dir, f".preprocess_{missing}_{split}.lock")
    files = [os.path.join(proc_dir, f"GDSC4omics_{missing}{s}{SPLIT_SUFFIX[split]}.pt") for s in ("_train", "_val", "_test")]
    info_path = os.path.join(proc_dir, f"aux_{missing}", f"split_info{SPLIT_SUFFIX[split]}.json")
    if os.path.exists(done) and all(os.path.exists(f) for f in files):
        if os.path.exists(info_path):
            have = json.load(open(info_path)).get("split_seed")
            if have != seed_split:
                sys.exit(f"Preprocessed '{missing}/{split}' data was built with split_seed={have}, but "
                         f"--split_seed {seed_split} was requested.\nUse --split_seed {have}, or delete "
                         f"{done} and data/processed/GDSC4omics_{missing}_*{SPLIT_SUFFIX[split]}.pt to rebuild.")
        return
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
    except FileExistsError:
        log(f"Another process is preprocessing ({lock}); waiting ...")
        while not os.path.exists(done):
            if not os.path.exists(lock):
                return ensure_preprocessed(missing, split, seed_split)
            time.sleep(60)
        return
    try:
        os.makedirs("logs", exist_ok=True)
        plog = os.path.join("logs", f"preprocess_{missing}_{split}.log")
        cmd = [sys.executable, "-u", os.path.join("code", "preprocess.py"), "--choice", str(PREPROCESS_CHOICE[split]),
               "--seed", str(seed_split), "--missing", missing]
        log(f"Preprocessing: {' '.join(cmd)}  (log: {plog})")
        with open(plog, "w") as f:
            rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
        if rc != 0 or not all(os.path.exists(x) for x in files):
            sys.exit(f"Preprocess failed (rc={rc}). See {plog}")
        open(done, "w").write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
        log("Preprocess done.")
    finally:
        if os.path.exists(lock):
            os.remove(lock)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--missing", default="drop", choices=["drop", "zero"])
    p.add_argument("--split", default="mix", choices=list(PREPROCESS_CHOICE))
    p.add_argument("--scenarios", default="", help="comma-separated names or ids, e.g. G1,G2,A2")
    p.add_argument("--group", default="", help="run a whole group: G | A | B | C | E | F | M | all")
    p.add_argument("--best", default="gate", help="fusion used for {best} in group C")
    p.add_argument("--seeds", default="42", help="training seeds, e.g. 42,0,1 (group D = best config with several seeds)")
    p.add_argument("--split_seed", type=int, default=42, help="seed of the train/val/test split (keep 42)")
    p.add_argument("--gpu", default="0", help="GPU index -> cuda:<gpu>")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--extra", default="", help="extra args appended to every training command")
    p.add_argument("--force", action="store_true", help="re-run even if DONE exists")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()

    if a.list:
        for k, v in SCENARIOS.items():
            print(f"{k:28s} {v}")
        return
    names = resolve(a.scenarios, a.group)
    if not names:
        sys.exit("Nothing to run: give --scenarios or --group (see --list).")
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]

    if not a.dry_run:
        ensure_preprocessed(a.missing, a.split, a.split_seed)

    status_file = os.path.join("results", a.missing, a.split, "runs_status.csv")
    if not a.dry_run:
        os.makedirs(os.path.dirname(status_file), exist_ok=True)
        if not os.path.exists(status_file):
            open(status_file, "w").write("time,scenario,seed,status,minutes,out_dir\n")

    jobs = [(n, s) for n in names for s in seeds]
    log(f"{len(jobs)} run(s): " + ", ".join(f"{n}@{s}" for n, s in jobs))
    for i, (name, seed) in enumerate(jobs, 1):
        out_dir = os.path.join("results", a.missing, a.split, name, f"seed{seed}")
        if os.path.exists(os.path.join(out_dir, "DONE")) and not a.force:
            log(f"[{i}/{len(jobs)}] skip {name} seed {seed} (DONE)")
            continue
        args = scenario_args(name, a.best)
        cmd = [sys.executable, "-u", os.path.join("code", "training.py")] + shlex.split(args) + [
            "--missing", a.missing, "--split", a.split, "--seed", str(seed), "--num_epoch", str(a.epochs),
            "--train_batch", str(a.batch), "--val_batch", str(a.batch), "--test_batch", str(a.batch),
            "--lr", str(a.lr), "--num_workers", str(a.num_workers), "--cuda_name", f"cuda:{a.gpu}",
            "--scenario", name, "--out_dir", out_dir] + shlex.split(a.extra)
        log(f"[{i}/{len(jobs)}] {name} seed {seed}\n    {' '.join(shlex.quote(c) for c in cmd)}")
        if a.dry_run:
            continue
        os.makedirs(out_dir, exist_ok=True)
        t0 = time.time()
        with open(os.path.join(out_dir, "train.log"), "w") as f:
            rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
        minutes = (time.time() - t0) / 60
        status = "ok" if rc == 0 and os.path.exists(os.path.join(out_dir, "DONE")) else f"failed(rc={rc})"
        with open(status_file, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{name},{seed},{status},{minutes:.1f},{out_dir}\n")
        log(f"    -> {status} in {minutes:.1f} min (log: {out_dir}/train.log)")
    log("All runs finished. Summarise with: python code/collect_results.py")


if __name__ == "__main__":
    main()
