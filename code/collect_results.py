"""Collect every results/**/result.csv into summary tables.

    python code/collect_results.py
-> results/summary_all_runs.csv   (one row per run)
-> results/summary_mean_std.csv   (mean ± std over seeds per missing/split/scenario)
"""
import os
import glob
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

files = glob.glob(os.path.join("results", "**", "result.csv"), recursive=True)
if not files:
    raise SystemExit("No result.csv found under results/")
df = pd.concat([pd.read_csv(f).assign(out_dir=os.path.dirname(f)) for f in files], ignore_index=True)
df = df.sort_values(["missing", "split", "scenario", "seed"])
df.to_csv(os.path.join("results", "summary_all_runs.csv"), index=False)

keys = [k for k in ["missing", "split", "split_seed", "scenario", "omics", "cell_fusion", "no_frag"] if k in df.columns]
agg = df.groupby(keys)[["rmse", "mse", "pearson", "spearman"]].agg(["mean", "std", "count"])
agg.columns = ["_".join(c) for c in agg.columns]
agg = agg.reset_index().sort_values(["missing", "split", "rmse_mean"])
agg.to_csv(os.path.join("results", "summary_mean_std.csv"), index=False)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
print(df[["missing", "split", "scenario", "seed", "best_epoch", "rmse", "pearson", "spearman"]].round(4).to_string(index=False))
print("\n=== mean ± std over seeds ===")
print(agg[["missing", "split", "scenario", "rmse_mean", "rmse_std", "pearson_mean", "pearson_std", "pearson_count"]]
      .round(4).to_string(index=False))
print("\nSaved results/summary_all_runs.csv and results/summary_mean_std.csv")
