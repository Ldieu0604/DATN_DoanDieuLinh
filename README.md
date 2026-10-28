# DLomicsDRP

Graph neural network models for **drug response prediction (DRP)** from multi-omics cell-line data.

Each drug is converted from its SMILES string into a molecular graph (RDKit) and encoded with a GNN (GIN, GAT, GCN, GAT-GCN). Each cell line is encoded from one or more omics profiles with 1D-CNNs:

| Omic | Abbrev. | Source file | Feature size |
|---|---|---|---|
| Gene expression | GE | `Cell_line_RMA_proc_basalExp.txt` | 17,737 genes |
| Mutation / CNA | MUT | `PANCANCER_Genetic_feature.csv` | 735 features |
| Methylation | METH | `METH_CELLLINES_BEMs_PANCAN.csv` | 370 regions |

The drug and cell-line embeddings are concatenated and passed through fully connected layers to predict the IC50 (regression) or a sensitive/resistant label (classification).

---

## Repository structure

```
DLomicsDRP/
├── regerssion_model/                      # Regression: predict normalized IC50 (GDSC)
│   ├── GraOmicDRP_single_model/           # One omic per model
│   │   ├── preprocess_ge.py               #   GE   -> .pt
│   │   ├── preprocess_mut.py              #   MUT  -> .pt
│   │   ├── preprocess_meth.py             #   METH -> .pt
│   │   ├── training.py
│   │   ├── test_model.py
│   │   ├── utils.py                       #   TestbedDataset + metrics + plots
│   │   └── models/                        #   ginconv, ginconv_mlp, gat, gat_gcn, gcn
│   └── GraOmicDRP_multiple_model/         # Several omics fused in one model (GINConvNet)
│       ├── DraOmicDRP_ge_mut/             #   GE + MUT
│       ├── GraOmicDRP_ge_meth/            #   GE + METH
│       ├── DraOmicDRP_mut_meth/           #   MUT + METH (create_data.py only)
│       └── DraOmicDRP_ge_mut_meth/        #   GE + MUT + METH
│
├── cls_model/                             # Classification (comparison with MOLI)
│   ├── gen_met/  gen_mut/  gen_mut_meth/  mut_met/
│   │   ├── create_data.py                 #   build .pt datasets
│   │   ├── *.ipynb                        #   end-to-end training notebook
│   │   └── model_GINConvNet_GDSC.model    #   pretrained regression weights
│   ├── utils.py
│   └── saliancy_map.py
│
└── README.md
```

---

## Data

Download the GDSC / TCGA / PDX data from:
https://drive.google.com/drive/folders/1CKswGNVdlRupZIAUw3yKyqkSn0NNhdyr?usp=sharing

All scripts read input from a **relative** `data/` folder and write the processed datasets to `data/processed/`. Put (or symlink) a `data/` folder **inside the model folder you run from**, e.g.:

```
regerssion_model/GraOmicDRP_single_model/data/
├── PANCANCER_IC.csv                    # drug–cell IC50 (regression)
├── drug_smiles.csv                     # drug name -> SMILES
├── Cell_line_RMA_proc_basalExp.txt     # GE
├── PANCANCER_Genetic_feature.csv       # MUT
└── METH_CELLLINES_BEMs_PANCAN.csv      # METH (wide format: one row per cell line)
```

The classification scripts additionally need `pan_ic_final.csv` and a `splitdata/<Drug>/test_index.txt` folder.

> `data/`, `*.csv`, `*.pt` and `*.pkl` are ignored by git (see `.gitignore`).

---

## Installation

Python ≥ 3.8 with:

```bash
pip install torch torch-geometric rdkit networkx numpy pandas scipy matplotlib h5py pubchempy
```

Both old and new RDKit versions are supported (the `GetValence(Chem.ValenceType.IMPLICIT)` deprecation warning is handled).

---

## Regression model

### 1. Create the datasets

Run from inside the model folder:

```bash
cd regerssion_model/GraOmicDRP_single_model
python preprocess_ge.py --choice 0 --seed 42        # or preprocess_mut.py / preprocess_meth.py

cd regerssion_model/GraOmicDRP_multiple_model/DraOmicDRP_ge_mut_meth
python preprocess.py --choice 0 --seed 42
```

| Argument | Meaning |
|---|---|
| `--choice 0` | Mixed split (random 80 / 10 / 10) → `GDSC_{train,val,test}_mix.pt` |
| `--choice 1` | Saliency-map dataset (single drug) |
| `--choice 2` | Drug-blind split → `GDSC_*_blind.pt` |
| `--choice 3` | Cell-blind split → `GDSC_*_cell_blind.pt` |
| `--seed` | Seed for the train/val/test split (default `42`) |

> Use the **same `--seed`** for every pipeline you want to compare, so they are evaluated on identical splits.

### 2. Train

```bash
python training.py --model 0 --train_batch 128 --val_batch 128 --test_batch 128 \
                   --lr 0.0001 --num_epoch 300 --log_interval 20 --cuda_name "cuda:0" --seed 42
```

| `--model` | Architecture | Available in |
|---|---|---|
| `0` | GINConvNet | all folders |
| `1` | GATNet | single_model |
| `2` | GAT_GCN | single_model |
| `3` | GCNNet | single_model |
| `4` | GINConvNet_MLP (ablation: GE encoded by MLP) | single_model |

`--seed` fixes Python / NumPy / PyTorch / CUDA randomness (with deterministic cuDNN).

The checkpoint with the lowest **validation MSE** is kept. Outputs:

- `model_<Model>_GDSC_seed<seed>.model` – best weights
- `result_<Model>_GDSC_seed<seed>.csv` – test `rmse,mse,pearson,spearman` at the best epoch
- `model_<Model>_GDSC_loss.png`, `model_<Model>_GDSC_pearson.png` – training curves

A final summary line is printed at the end of training:
```
===== FINAL (seed 42) best epoch ... | [VAL] pearson ... | [TEST] rmse ... mse ... pearson ... spearman ...
```

> **Tip:** GE features have 17,737 dimensions. On a 16 GB GPU (e.g. Kaggle T4/P100) use a batch size of 128–256 instead of the default 1024 to avoid CUDA OOM.

---

## Classification model (comparison with MOLI)

1. Train the corresponding **regression** model first – its weights are used as the feature extractor.
2. Create the dataset:
   ```bash
   cd cls_model/gen_mut_meth
   python create_data.py --seed 42
   ```
3. Open the notebook in the same folder (e.g. `gen_mut_meth_cls.ipynb`), update the data / weight paths, and run it end to end.

---

## Known issues

- `preprocess_mut.py --choice 0`: the train/val/test split and `.pt` saving are currently commented out in `save_mix_drug_cell_matrix()`, so no mixed dataset is written.
- The methylation loaders expect `METH_CELLLINES_BEMs_PANCAN.csv` in **wide** format (cell id + one column per region). The long-format file `METH_CELLLINES_BEMs_PANCAN2.csv` (`cell, region, value`) must be pivoted first.
- In `GraOmicDRP_multiple_model`, only `models/ginconv.py` is provided, so use `--model 0`.
- Running a script from a folder other than its own will fail with `ModuleNotFoundError: models` or missing `data/` files – always `cd` into the model folder first.

---

## Dependencies

[PyTorch](https://pytorch.org/) ·
[PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric) ·
[RDKit](https://www.rdkit.org/) ·
[NetworkX](https://networkx.org/) ·
[NumPy](https://numpy.org/) ·
[Pandas](https://pandas.pydata.org/) ·
[SciPy](https://scipy.org/) ·
[Matplotlib](https://matplotlib.org/)
