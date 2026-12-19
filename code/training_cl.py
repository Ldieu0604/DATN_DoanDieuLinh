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
import math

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

from models.ginconv_cl import RankNContrastLoss, GINConvNet, OMICS_ORDER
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


def get_lambda_cl(epoch, max_lambda_cl=0.002, schedule='cosine', decay_epochs=50):
    if max_lambda_cl < 0:
        return 0

    if schedule == 'constant':
        return max_lambda_cl

    t = epoch - 1
    if decay_epochs <= 0 or t >= decay_epochs:
        return 0

    return 0.5 * max_lambda_cl * (1 + math.cos(math.pi * t / decay_epochs))


def train_epoch(model, device, loader, optimizer, cl_loss_fn, epoch, log_interval, lambda_ae=0.1, lambda_cl=0.015):
    model.train()
    model.clear_eval_cache()
    loss_fn = nn.MSELoss()

    # ---- Phase 1: Cache raw (pre-GCN) embeddings cho non-batch cells ----
    # Mỗi batch sẽ tính lại encoder/fusion CÓ GRADIENT cho các cell trong batch,
    # ghép vào cache này rồi chạy CellGraphGCN CÓ GRADIENT trên toàn đồ thị.
    if model.cell_gcn_enabled:
        model.refresh_raw_cell_cache()

    losses = []
    for batch_idx, data in enumerate(loader):
        data = data.to(device)
        optimizer.zero_grad()
        output, drug_emb, z_cl = model(data)
        y = data.y.view(-1, 1).float()

        drp_loss = loss_fn(output, y)
        recon_loss = model.get_reconstruction_loss(data.target.view(-1).long())
        cl_loss = cl_loss_fn(z_cl, y, weights_ref=drug_emb) if lambda_cl > 0 else torch.tensor(0.0, device=device)
        loss = drp_loss + lambda_ae * recon_loss + lambda_cl * cl_loss
        loss.backward()
        optimizer.step()
        losses.append(drp_loss.item())
        if batch_idx % log_interval == 0:
            print("Train epoch: {} [{}/{} ({:.0f}%)]\tDRP_Loss: {:.6f}  Recon: {:.6f} Contrastive: {:.6f} (lambda_cl={:.6f})".format(
                epoch, batch_idx * loader.batch_size, len(loader.dataset),
                100.0 * batch_idx / len(loader), drp_loss.item(), recon_loss.item(), cl_loss.item(), lambda_cl), flush=True)

    if model.cell_gcn_enabled:
        model._raw_cell_cache = None
    model._last_batch_mogcn = None

    return float(np.mean(losses))


@torch.no_grad()
def predict(model, device, loader, return_meta=False):
    model.eval()
    model.refresh_eval_cache()
    try:
        preds, labels, cells, drugs = [], [], [], []
        for data in loader:
            data = data.to(device)
            output, _, _ = model(data)
            preds.append(output.cpu())
            labels.append(data.y.view(-1, 1).cpu())
            if return_meta:
                cells.append(data.target.view(-1).cpu())
                if hasattr(data, "drug_id"):
                    drugs.extend(data.drug_id if isinstance(data.drug_id, (list, tuple)) else data.drug_id.cpu().tolist())
                elif hasattr(data, "smiles"):
                    drugs.extend(data.smiles)
        y_true = torch.cat(labels).numpy().flatten()
        y_pred = torch.cat(preds).numpy().flatten()
        if not return_meta:
            return y_true, y_pred
        cell_arr = torch.cat(cells).numpy().flatten()
        drug_arr = np.array(drugs) if len(drugs) == len(y_true) else np.arange(len(y_true))
        return y_true, y_pred, cell_arr, drug_arr
    finally:
        model.clear_eval_cache()


@torch.no_grad()
def modality_importance(model, device, loader):
    """Mean softmax weight per omic (for --cell_fusion gate / mogcn)."""
    model.eval()
    model.refresh_eval_cache()
    try:
        acc, n = None, 0
        for data in loader:
            model(data.to(device))
            w = model.last_modality_weights
            if w is None:
                return None
            acc = w.sum(0) if acc is None else acc + w.sum(0)
            n += w.size(0)
        return dict(zip(model.omics, (acc / n).cpu().numpy().round(4).tolist()))
    finally:
        model.clear_eval_cache()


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
    use_cell_gcn = (args.cell_gcn or fusion == "mogcn") and (fusion != "mogcn_ae")

    dataset = f"GDSC4omics_{args.missing}"
    cell_features_path = os.path.join("data", f"cell_features_4omics_{args.missing}.pt")
    suffix = SPLIT_SUFFIX[args.split]
    proc_dir = os.path.join("data", "processed", f"fold{args.fold}") if args.fold >= 0 else os.path.join("data", "processed")
    files = [os.path.join(proc_dir, dataset + s + suffix + ".pt") for s in ("_train", "_val", "_test")]
    missing_files = [f for f in files + [cell_features_path] if not os.path.isfile(f)]
    if missing_files:
        sys.exit("Missing preprocessed files (run code/preprocess.py --missing {} first):\n  {}".format(
            args.missing, "\n  ".join(missing_files)))

    cl_tag = ""
    if args.lambda_cl > 0:
        cl_tag = "_cl_cos" if args.cl_schedule == "cosine" else "_cl"
    run_tag = "-".join(omics) + "_" + fusion + "".join(
        "_" + o + "MLP" for o in ("ge", "mut", "meth") if o in omics and getattr(args, o + "_encoder") == "mlp"
    ) + ("_nofrag" if args.no_frag else "") + ("_cellgcn" if use_cell_gcn else "") + cl_tag
    fold_sub = f"fold{args.fold}" if args.fold >= 0 else ""
    out_dir = args.out_dir or os.path.join("results", args.missing, args.split, run_tag, f"seed{args.seed}", fold_sub)
    os.makedirs(out_dir, exist_ok=True)

    print(f"Data: {dataset}{suffix} | missing={args.missing} | train_seed={args.seed}", flush=True)

    config = dict(vars(args), omics_resolved=omics, fusion_resolved=fusion, cell_gcn_resolved=use_cell_gcn,
                  run_tag=run_tag,
                  dataset=dataset, cell_features_path=cell_features_path, out_dir=out_dir,
                  started=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    print("Config:", json.dumps(config, indent=2), flush=True)

    ds_prefix = f"fold{args.fold}/{dataset}" if args.fold >= 0 else dataset
    train_data = TestbedDataset(root="data", dataset=ds_prefix + "_train" + suffix)
    val_data = TestbedDataset(root="data", dataset=ds_prefix + "_val" + suffix)
    test_data = TestbedDataset(root="data", dataset=ds_prefix + "_test" + suffix)
    loader_kw = dict(collate_fn=combine_mol_frag_collate, num_workers=args.num_workers)
    train_loader = DataLoader(train_data, batch_size=args.train_batch, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_data, batch_size=args.val_batch, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_data, batch_size=args.test_batch, shuffle=False, **loader_kw)
    print(f"Samples train/val/test: {len(train_data)}/{len(val_data)}/{len(test_data)}", flush=True)

    device = torch.device(args.cuda_name if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)
    cell_adj_path = os.path.join("data", f"cell_snf_adj_{args.missing}.pt")
    model = GINConvNet(cell_features_path=cell_features_path, omics=tuple(omics), cell_fusion=args.cell_fusion,
                       ge_encoder=args.ge_encoder, mut_encoder=args.mut_encoder, meth_encoder=args.meth_encoder,
                       use_frag=not args.no_frag,
                       cell_gcn=use_cell_gcn, cell_adj_path=cell_adj_path).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {n_params:,}", flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    cl_loss_fn = RankNContrastLoss(
        temperature=args.cl_temp,
        sim_type=args.cl_sim,
        drug_weight_alpha=args.cl_drug_weight,
    )

    model_path = os.path.join(out_dir, "best_model.pt")
    best = dict(epoch=-1, val_mse=float("inf"), val_pearson=float("nan"), test=None)
    history = []
    hist_path = os.path.join(out_dir, "history.csv")
    with open(hist_path, "w") as f:
        f.write("epoch,train_loss,val_rmse,val_mse,val_pearson,val_spearman,"
                "test_rmse,test_mse,test_pearson,test_spearman,seconds\n")

    for epoch in range(1, args.num_epoch + 1):
        t0 = time.time()
        cur_lambda_cl = get_lambda_cl(epoch, max_lambda_cl=args.lambda_cl, schedule=args.cl_schedule, decay_epochs=args.cl_decay_epochs)
        train_loss = train_epoch(model, device, train_loader, optimizer, cl_loss_fn, epoch, args.log_interval, lambda_ae=args.lambda_ae, lambda_cl=cur_lambda_cl)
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
        f.write("scenario,missing,split,fold,omics,cell_fusion,cell_gcn,no_frag,cl_schedule,lambda_cl,seed,best_epoch,val_mse,val_pearson,"
                "rmse,mse,pearson,spearman,n_params\n")
        f.write(",".join(map(str, [args.scenario or run_tag, args.missing, args.split, args.fold, "+".join(omics), fusion,
                                use_cell_gcn, args.no_frag, args.cl_schedule, args.lambda_cl, args.seed, best["epoch"], best["val_mse"], best["val_pearson"]]
                                + list(t) + [n_params])) + "\n")
    print("\n===== FINAL {} (seed {}) best epoch {} | [VAL] pearson {:.4f} | [TEST] rmse {:.4f} mse {:.6f} "
          "pearson {:.4f} spearman {:.4f}".format(run_tag, args.seed, best["epoch"], best["val_pearson"], *t), flush=True)

    model.load_state_dict(torch.load(model_path, map_location=device))
    imp = modality_importance(model, device, test_loader)
    if imp is not None:
        print("===== Modality weights (test, mean):", imp, flush=True)
        with open(os.path.join(out_dir, "modality_weights.json"), "w") as f:
            json.dump(imp, f, indent=2)

    for split_name, loader in [("val", val_loader), ("test", test_loader)]:
        y_t, y_p, c_idx, d_id = predict(model, device, loader, return_meta=True)
        pred_path = os.path.join(out_dir, f"predictions_{split_name}.csv")
        with open(pred_path, "w") as f:
            f.write("sample_idx,cell_idx,drug_id,y_true,y_pred\n")
            for idx_s, (c, d, yt, yp) in enumerate(zip(c_idx, d_id, y_t, y_p)):
                f.write(f"{idx_s},{int(c)},{d},{yt:.6f},{yp:.6f}\n")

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
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--omics", default="ge,mut,meth,prot", help='e.g. "ge,prot" or "ge,mut,meth,prot"')
    p.add_argument("--cell_fusion", default="concat",
                   choices=["concat_raw", "concat", "gate", "gated_residual", "attention", "hierarchical",
                            "mogcn_ae", "mogcn"])
    p.add_argument("--ge_encoder", default="cnn", choices=["cnn", "mlp"])
    p.add_argument("--mut_encoder", default="cnn", choices=["cnn", "mlp"])
    p.add_argument("--meth_encoder", default="cnn", choices=["cnn", "mlp"])
    p.add_argument("--no_frag", action="store_true", help="AtomGNN only (as GraphDRP / GraOmicDRP)")
    p.add_argument("--cell_gcn", action="store_true",
                   help="Add CellGraphGCN post-fusion (MoGCN-inspired). Needs cell_snf_adj_<missing>.pt")
    p.add_argument("--lambda_ae", type=float, default=0.1,
                   help="Weight of MMAE reconstruction loss for mogcn/mogcn_ae (default 0.1). 0 = no recon loss.")
    p.add_argument("--cl_schedule", default="cosine", choices=["cosine", "constant"])
    p.add_argument("--cl_decay_epochs", type=int, default=50)
    p.add_argument("--cl_temp", type=float, default=0.2)
    p.add_argument("--lambda_cl", type=float, default=0.002)
    p.add_argument("--cl_sim", default="l2", choices=["l2", "cosine"],
                   help="Similarity metric in RankNContrastLoss: negative L2 distance or cosine")
    p.add_argument("--cl_drug_weight", type=float, default=3.0,
                   help="Alpha weight for drug-similarity weighting in RankNContrastLoss (0 = uniform)")
    main(p.parse_args())
