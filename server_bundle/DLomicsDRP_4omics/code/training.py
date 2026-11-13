"""Train the 4-omics (GE / MUT / METH / PROT) cell-fusion DRP model.

Every run writes ALL of its outputs into --out_dir:
    config.json, train.log (written by run_scenarios.py), history.csv,
    best_model.pt, result.csv, loss.png, pearson.png, modality_weights.json, DONE
"""
import os
import sys
import json
import time
import random
import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Always run relative to the project root (folder that contains code/ and data/)
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE_DIR)
sys.path.insert(0, CODE_DIR)
os.chdir(ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models.ginconv import GINConvNet, OMICS_ORDER
from utils_drp import TestbedDataset, combine_mol_frag_collate, rmse, mse, pearson, spearman

SPLIT_SUFFIX = {"mix": "_mix", "blind": "_blind", "cell_blind": "_cell_blind"}


def set_seed(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_epoch(model, device, loader, optimizer, epoch, log_interval):
    model.train()
    loss_fn = nn.MSELoss()
    losses = []
    for batch_idx, data in enumerate(loader):
        data = data.to(device)
        optimizer.zero_grad()
        output, _ = model(data)
        loss = loss_fn(output, data.y.view(-1, 1).float())
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if batch_idx % log_interval == 0:
            print("Train epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}".format(
                epoch, batch_idx * loader.batch_size, len(loader.dataset),
                100.0 * batch_idx / len(loader), loss.item()), flush=True)
    return float(np.mean(losses))


@torch.no_grad()
def predict(model, device, loader):
    model.eval()
    preds, labels = [], []
    for data in loader:
        data = data.to(device)
        output, _ = model(data)
        preds.append(output.cpu())
        labels.append(data.y.view(-1, 1).cpu())
    return torch.cat(labels).numpy().flatten(), torch.cat(preds).numpy().flatten()


@torch.no_grad()
def modality_importance(model, device, loader):
    """Mean softmax weight per omic (only for --cell_fusion gate)."""
    model.eval()
    acc, n = None, 0
    for data in loader:
        model(data.to(device))
        w = model.last_modality_weights
        if w is None:
            return None
        acc = w.sum(0) if acc is None else acc + w.sum(0)
        n += w.size(0)
    return dict(zip(model.omics, (acc / n).cpu().numpy().round(4).tolist()))


def metrics(G, P):
    return [rmse(G, P), mse(G, P), pearson(G, P), spearman(G, P)]


def save_plots(history, out_dir, title):
    ep = [h["epoch"] for h in history]
    plt.figure()
    plt.plot(ep, [h["train_loss"] for h in history], label="train loss")
    plt.plot(ep, [h["val_mse"] for h in history], label="val mse")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title(title); plt.legend()
    plt.savefig(os.path.join(out_dir, "loss.png")); plt.close()
    plt.figure()
    plt.plot(ep, [h["val_pearson"] for h in history], label="val pearson")
    plt.plot(ep, [h["test_pearson"] for h in history], label="test pearson")
    plt.xlabel("Epoch"); plt.ylabel("Pearson"); plt.title(title); plt.legend()
    plt.savefig(os.path.join(out_dir, "pearson.png")); plt.close()


def main(args):
    set_seed(args.seed)
    omics = [o.strip() for o in args.omics.split(",") if o.strip()]
    bad = [o for o in omics if o not in OMICS_ORDER]
    assert not bad, f"invalid omics {bad}, choose from {OMICS_ORDER}"
    omics = [o for o in OMICS_ORDER if o in omics]
    fusion = args.cell_fusion if len(omics) > 1 else "none"

    dataset = f"GDSC4omics_{args.missing}"
    cell_features_path = os.path.join("data", f"cell_features_4omics_{args.missing}.pt")
    suffix = SPLIT_SUFFIX[args.split]
    files = [os.path.join("data", "processed", dataset + s + suffix + ".pt") for s in ("_train", "_val", "_test")]
    missing_files = [f for f in files + [cell_features_path] if not os.path.isfile(f)]
    if missing_files:
        sys.exit("Missing preprocessed files (run code/preprocess.py --missing {} first):\n  {}".format(
            args.missing, "\n  ".join(missing_files)))

    run_tag = "-".join(omics) + "_" + fusion + "".join(
        "_" + o + "MLP" for o in ("ge", "mut", "meth") if o in omics and getattr(args, o + "_encoder") == "mlp"
    ) + ("_nofrag" if args.no_frag else "")
    out_dir = args.out_dir or os.path.join("results", args.missing, args.split, run_tag, f"seed{args.seed}")
    os.makedirs(out_dir, exist_ok=True)

    # which split seed produced the preprocessed files (written by preprocess.py)
    split_info_path = os.path.join("data", "processed", f"aux_{args.missing}", f"split_info{suffix}.json")
    split_info = json.load(open(split_info_path)) if os.path.isfile(split_info_path) else {}
    split_seed = split_info.get("split_seed", "unknown")
    if split_info.get("missing", args.missing) != args.missing:
        sys.exit(f"{split_info_path} says missing={split_info['missing']} but --missing {args.missing}")
    print(f"Data: {dataset}{suffix} | missing={args.missing} | split_seed={split_seed} | train_seed={args.seed}", flush=True)

    config = dict(vars(args), omics_resolved=omics, fusion_resolved=fusion, run_tag=run_tag, split_seed=split_seed,
                  dataset=dataset, cell_features_path=cell_features_path, out_dir=out_dir,
                  started=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    print("Config:", json.dumps(config, indent=2), flush=True)

    train_data = TestbedDataset(root="data", dataset=dataset + "_train" + suffix)
    val_data = TestbedDataset(root="data", dataset=dataset + "_val" + suffix)
    test_data = TestbedDataset(root="data", dataset=dataset + "_test" + suffix)
    loader_kw = dict(collate_fn=combine_mol_frag_collate, num_workers=args.num_workers)
    train_loader = DataLoader(train_data, batch_size=args.train_batch, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_data, batch_size=args.val_batch, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_data, batch_size=args.test_batch, shuffle=False, **loader_kw)
    print(f"Samples train/val/test: {len(train_data)}/{len(val_data)}/{len(test_data)}", flush=True)

    device = torch.device(args.cuda_name if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)
    model = GINConvNet(cell_features_path=cell_features_path, omics=tuple(omics), cell_fusion=args.cell_fusion,
                       ge_encoder=args.ge_encoder, mut_encoder=args.mut_encoder, meth_encoder=args.meth_encoder,
                       use_frag=not args.no_frag).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {n_params:,}", flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    model_path = os.path.join(out_dir, "best_model.pt")
    best = dict(epoch=-1, val_mse=float("inf"), val_pearson=float("nan"), test=None)
    history = []
    hist_path = os.path.join(out_dir, "history.csv")
    with open(hist_path, "w") as f:
        f.write("epoch,train_loss,val_rmse,val_mse,val_pearson,val_spearman,"
                "test_rmse,test_mse,test_pearson,test_spearman,seconds\n")

    for epoch in range(1, args.num_epoch + 1):
        t0 = time.time()
        train_loss = train_epoch(model, device, train_loader, optimizer, epoch, args.log_interval)
        val = metrics(*predict(model, device, val_loader))
        test = metrics(*predict(model, device, test_loader))
        secs = time.time() - t0
        history.append(dict(epoch=epoch, train_loss=train_loss, val_mse=val[1], val_pearson=val[2], test_pearson=test[2]))
        with open(hist_path, "a") as f:
            f.write(",".join(map(str, [epoch, train_loss] + val + test + [round(secs, 1)])) + "\n")

        if val[1] < best["val_mse"]:
            best.update(epoch=epoch, val_mse=val[1], val_pearson=val[2], test=test)
            torch.save(model.state_dict(), model_path)
            print(f" val mse improved at epoch {epoch}: {val[1]:.6f} | [VAL] pearson {val[2]:.4f} | "
                  f"[TEST] rmse {test[0]:.4f} mse {test[1]:.6f} pearson {test[2]:.4f} spearman {test[3]:.4f} "
                  f"({secs:.0f}s)", flush=True)
        else:
            print(f" no improvement since epoch {best['epoch']} (best val mse {best['val_mse']:.6f}) ({secs:.0f}s)", flush=True)

    t = best["test"]
    with open(os.path.join(out_dir, "result.csv"), "w") as f:
        f.write("scenario,missing,split,split_seed,omics,cell_fusion,no_frag,seed,best_epoch,val_mse,val_pearson,"
                "rmse,mse,pearson,spearman,n_params\n")
        f.write(",".join(map(str, [args.scenario or run_tag, args.missing, args.split, split_seed, "+".join(omics), fusion,
                                   args.no_frag, args.seed, best["epoch"], best["val_mse"], best["val_pearson"]]
                                  + list(t) + [n_params])) + "\n")
    print("\n===== FINAL {} (seed {}) best epoch {} | [VAL] pearson {:.4f} | [TEST] rmse {:.4f} mse {:.6f} "
          "pearson {:.4f} spearman {:.4f}".format(run_tag, args.seed, best["epoch"], best["val_pearson"], *t), flush=True)

    model.load_state_dict(torch.load(model_path, map_location=device))
    imp = modality_importance(model, device, test_loader)
    if imp is not None:
        print("===== Modality weights (test, mean):", imp, flush=True)
        with open(os.path.join(out_dir, "modality_weights.json"), "w") as f:
            json.dump(imp, f, indent=2)

    save_plots(history, out_dir, f"{args.scenario or run_tag} seed{args.seed}")
    with open(os.path.join(out_dir, "DONE"), "w") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="train 4-omics (GE/MUT/METH/PROT) cell-fusion DRP model")
    p.add_argument("--missing", default="drop", choices=["drop", "zero"], help="which preprocessed dataset to use")
    p.add_argument("--split", default="mix", choices=list(SPLIT_SUFFIX), help="mix | blind (drug) | cell_blind")
    p.add_argument("--out_dir", default="", help="output folder (default results/<missing>/<split>/<run_tag>/seed<seed>)")
    p.add_argument("--scenario", default="", help="scenario name, written to result.csv")
    p.add_argument("--train_batch", type=int, default=128)
    p.add_argument("--val_batch", type=int, default=128)
    p.add_argument("--test_batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num_epoch", type=int, default=200)
    p.add_argument("--log_interval", type=int, default=200)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--cuda_name", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--omics", default="ge,mut,meth,prot", help='e.g. "ge,prot" or "ge,mut,meth,prot"')
    p.add_argument("--cell_fusion", default="concat",
                   choices=["concat_raw", "concat", "gate", "gated_residual", "attention", "hierarchical"])
    p.add_argument("--ge_encoder", default="cnn", choices=["cnn", "mlp"])
    p.add_argument("--mut_encoder", default="cnn", choices=["cnn", "mlp"])
    p.add_argument("--meth_encoder", default="cnn", choices=["cnn", "mlp"])
    p.add_argument("--no_frag", action="store_true", help="AtomGNN only (as GraphDRP / GraOmicDRP)")
    main(p.parse_args())
