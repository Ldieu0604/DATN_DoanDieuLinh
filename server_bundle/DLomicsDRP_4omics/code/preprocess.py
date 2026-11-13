import os
import csv
try:
    from pubchempy import *          # only needed for the (unused) CID download helpers
except ImportError:
    pass
import numpy as np
import numbers
try:
    import h5py
except ImportError:
    h5py = None
import math
import pandas as pd
import json, pickle
from collections import OrderedDict
from rdkit import Chem
from rdkit.Chem import MolFromSmiles
import networkx as nx
import sys
# ---- run relative to the project root (folder containing code/ and data/) ----
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE_DIR)
sys.path.insert(0, CODE_DIR)
os.chdir(ROOT)
from utils_drp import *
import random
import pickle
import sys
import matplotlib.pyplot as plt
import argparse
import gc
import torch

from mol_bpe import Tokenizer
tokenizer = Tokenizer(os.path.join(CODE_DIR, "vocab.txt"))
vocab_dict = {smiles: i for i, smiles in enumerate(tokenizer.vocab_dict.keys())}
organic_major_ish = {'[C]', '[O]', '[N]', '[F]', '[Cl]', '[Br]', '[I]', '[S]', '[P]', '[B]', '[H]'}

def is_not_float(string_list):
    try:
        for string in string_list:
            float(string)
        return False
    except:
        return True

folder = "data/"

# Seed chia train/val/test. PHẢI giống single model để so sánh công bằng.
SPLIT_SEED = 42

# ===== 4 omics (GE + MUT + METH + PROT) =====
DATASET_NAME = 'GDSC4omics_drop'            # = 'GDSC4omics_' + OMICS_MISSING (đặt lại trong __main__)
CELL_FEATURE_FILE = 'cell_features_4omics_drop.pt'
AUX_DIR = os.path.join('data', 'processed', 'aux_drop')   # pickles: drug_dict, test drug/cell lists
OMICS_MISSING = 'drop'                      # 'drop' | 'zero' (ghi đè bằng --missing)

def load_drug_list():
    filename = folder + "Druglist.csv"
    csvfile = open(filename, "rb")
    reader = csv.reader(csvfile)
    next(reader, None)
    drugs = []
    for line in reader:
        drugs.append(line[0])
    drugs = list(set(drugs))
    return drugs

def write_drug_cid():
    drugs = load_drug_list()
    drug_id = []
    datas = []
    outputfile = open(folder + 'pychem_cid.csv', 'wb')
    wr = csv.writer(outputfile)
    unknow_drug = []
    for drug in drugs:
        c = get_compounds(drug, 'name')
        if drug.isdigit():
            cid = int(drug)
        elif len(c) == 0:
            unknow_drug.append(drug)
            continue
        else:
            cid = c[0].cid
        print(drug, cid)
        drug_id.append(cid)
        row = [drug, str(cid)]
        wr.writerow(row)
    outputfile.close()
    outputfile = open(folder + "unknow_drug_by_pychem.csv", 'wb')
    wr = csv.writer(outputfile)
    wr.writerow(unknow_drug)

def cid_from_other_source():
    f = open(folder + "small_molecule.csv", 'r')
    reader = csv.reader(f)
    next(reader)
    cid_dict = {}
    for item in reader:
        name = item[1]
        cid = item[4]
        if not name in cid_dict: 
            cid_dict[name] = str(cid)

    unknow_drug = open(folder + "unknow_drug_by_pychem.csv").readline().split(",")
    drug_cid_dict = {k:v for k,v in cid_dict.iteritems() if k in unknow_drug and not is_not_float([v])}
    return drug_cid_dict

def load_cid_dict():
    reader = csv.reader(open(folder + "pychem_cid.csv"))
    pychem_dict = {}
    for item in reader:
        pychem_dict[item[0]] = item[1]
    pychem_dict.update(cid_from_other_source())
    return pychem_dict

def download_smiles():
    cids_dict = load_cid_dict()
    cids = [v for k,v in cids_dict.iteritems()]
    inv_cids_dict = {v:k for k,v in cids_dict.iteritems()}
    download('CSV', folder + 'drug_smiles.csv', cids, operation='property/CanonicalSMILES,IsomericSMILES', overwrite=True)
    f = open(folder + 'drug_smiles.csv')
    reader = csv.reader(f)
    header = ['name'] + reader.next()
    content = []
    for line in reader:
        content.append([inv_cids_dict[line[0]]] + line)
    f.close()
    f = open(folder + "drug_smiles.csv", "w")
    writer = csv.writer(f)
    writer.writerow(header)
    for item in content:
        writer.writerow(item)
    f.close()

# =================================================================
# 1. GIAI ĐOẠN TIỀN XỬ LÝ (PRE-PROCESSING) ONLINE
# =================================================================
def atom_features(atom):
    return np.array(one_of_k_encoding_unk(atom.GetSymbol(),['C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na','Ca', 'Fe', 'As', 'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb','Sb', 'Sn', 'Ag', 'Pd', 'Co', 'Se', 'Ti', 'Zn', 'H','Li', 'Ge', 'Cu', 'Au', 'Ni', 'Cd', 'In', 'Mn', 'Zr','Cr', 'Pt', 'Hg', 'Pb', 'Unknown']) +
                    one_of_k_encoding(atom.GetDegree(), [0, 1, 2, 3, 4, 5, 6,7,8,9,10]) +
                    one_of_k_encoding_unk(atom.GetTotalNumHs(), [0, 1, 2, 3, 4, 5, 6,7,8,9,10]) +
                    one_of_k_encoding_unk(atom.GetValence(Chem.ValenceType.IMPLICIT), [0, 1, 2, 3, 4, 5, 6,7,8,9,10]) +
                    [atom.GetIsAromatic()])

def one_of_k_encoding(x, allowable_set):
    if x not in allowable_set:
        raise Exception("input {0} not in allowable set{1}:".format(x, allowable_set))
    return list(map(lambda s: x == s, allowable_set))

def one_of_k_encoding_unk(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return list(map(lambda s: x == s, allowable_set))

def smile_to_graph(smile):
    """Khởi tạo cấu trúc Đồ thị Nguyên tử (G_a)"""
    mol = Chem.MolFromSmiles(smile)
    c_size = mol.GetNumAtoms()
    features = []
    for atom in mol.GetAtoms():
        feature = atom_features(atom)
        features.append( feature / sum(feature) )

    edges = []
    for bond in mol.GetBonds():
        edges.append([bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()])
    g = nx.Graph(edges).to_directed()
    edge_index = []
    for e1, e2 in g.edges:
        edge_index.append([e1, e2])
    features = np.asarray(features, dtype=np.float32)
    edge_index = np.asarray(edge_index, dtype=np.int64)
    return c_size, features, edge_index

def smile_to_fragment_graph(smile):
    """Hàm MolDecompose: Thiết lập Đồ thị Mảnh (G_f) tra cứu vào bộ từ vựng S"""
    try:
        tree = tokenizer(smile)
    except:
        return None
        
    frag = [[0] for _ in range(len(tree.nodes))]
    frag_edge_index = [] 
    UNK_ID = len(vocab_dict) 

    for node_i in tree.nodes:
        node = tree.get_node(node_i)
        node_smile = node.smiles
        if node_smile in organic_major_ish:
            node_smile = node_smile[1:-1]
        frag_id = vocab_dict.get(node_smile, UNK_ID)
        frag[node_i][0] = frag_id
        
    for src, dst in tree.edges:
        frag_edge_index.append([src, dst])
        frag_edge_index.append([dst, src])
        
    return len(tree.nodes), frag, frag_edge_index

def load_drug_smile():
    reader = csv.reader(open(folder + "drug_smiles.csv"))
    next(reader, None)
    drug_dict = {}
    drug_smile = []
    for item in reader:
        name = item[0]
        smile = item[2]
        if name in drug_dict:
            pos = drug_dict[name]
        else:
            pos = len(drug_dict)
            drug_dict[name] = pos
        drug_smile.append(smile)
    
    smile_graph = {}
    smile_frag_graph = {}
    for smile in drug_smile:
        smile_graph[smile] = smile_to_graph(smile)
        smile_frag_graph[smile] = smile_to_fragment_graph(smile)
    return drug_dict, drug_smile, smile_graph, smile_frag_graph

def _load_mut():
    """MUT/CNA nhị phân (735 đặc trưng) từ PANCANCER_Genetic_feature.csv -> DataFrame [cell x feature]."""
    path = folder + "PANCANCER_Genetic_feature.csv"
    print(f"Đang đọc dữ liệu MUT từ {path}...")
    df = pd.read_csv(path, usecols=['cosmic_sample_id', 'genetic_feature', 'is_mutated'])
    df['cosmic_sample_id'] = df['cosmic_sample_id'].astype(str).str.strip()
    piv = df.pivot_table(index='cosmic_sample_id', columns='genetic_feature', values='is_mutated',
                         aggfunc='max', fill_value=0)
    return piv.astype(np.float32)


def _load_meth():
    """METH nhị phân. Hỗ trợ cả file wide (METH_CELLLINES_BEMs_PANCAN.csv: 1 hàng / cell)
    lẫn file long (METH_CELLLINES_BEMs_PANCAN2.csv: cột V1=cell, V2=region, V3=0/1)."""
    wide, long_ = folder + "METH_CELLLINES_BEMs_PANCAN.csv", folder + "METH_CELLLINES_BEMs_PANCAN2.csv"
    if os.path.exists(wide):
        print(f"Đang đọc dữ liệu METH (wide) từ {wide}...")
        df = pd.read_csv(wide, index_col=0)
    elif os.path.exists(long_):
        print(f"Đang đọc dữ liệu METH (long -> pivot) từ {long_}...")
        d = pd.read_csv(long_)
        d['V1'] = d['V1'].astype(str).str.strip()
        df = d.pivot_table(index='V1', columns='V2', values='V3', aggfunc='max', fill_value=0)
    else:
        raise FileNotFoundError(f"Không thấy {wide} hoặc {long_}")
    df.index = df.index.astype(str).str.strip()
    return df.astype(np.float32)


def save_cell_ge_matrix():
    """Tạo bảng tra cứu tế bào 4 omics: [GE | MUT | METH | PROT] + mask có/thiếu omics.
    OMICS_MISSING = 'drop' : chỉ giữ cell có ĐỦ GE+MUT+METH+PROT (mặc định, so sánh công bằng nhất)
                    'zero' : giữ mọi cell có GE+PROT, omics thiếu điền 0 và đánh dấu trong mask."""
    # 1. ID cell line chuẩn (thứ tự hàng của Hybrid_Proteomics.npy theo file này)
    cell_list_df = pd.read_csv(folder + "Cell_list.csv")
    master_ids = cell_list_df['Name'].astype(str).str.strip().values

    # 2. GE (17,737 gene) - chuẩn hoá min-max toàn cục giống single model
    ge_file = folder + "Cell_line_RMA_proc_basalExp.txt"
    print(f"Đang đọc dữ liệu GE từ {ge_file}...")
    ge_df = pd.read_csv(ge_file, sep="\t")
    data_cols = [c for c in ge_df.columns if c.startswith('DATA.')]
    vals = ge_df[data_cols].values.astype(np.float32)
    min_val, max_val = vals.min(), vals.max()
    print(f"=> GE Min: {min_val:.4f}, Max: {max_val:.4f}")
    norm_vals = (vals.T - min_val) / (max_val - min_val)
    cell_names = [c.replace('DATA.', '').strip() for c in data_cols]
    ge_pivot = pd.DataFrame(norm_vals, index=cell_names, dtype=np.float32)
    ge_pivot = ge_pivot[~ge_pivot.index.duplicated(keep='first')]
    del ge_df, vals, norm_vals
    gc.collect()

    # 3. Protein (hàng theo thứ tự Cell_list.csv)
    prot_path = folder + 'Hybrid_Proteomics.npy'
    print(f"Đang nạp đặc trưng protein từ {prot_path}...")
    prot = np.load(prot_path).astype(np.float32)
    assert prot.shape[0] == len(master_ids), \
        f"Protein có {prot.shape[0]} hàng nhưng Cell_list có {len(master_ids)} cell -> không căn chỉnh được!"

    # 4. MUT + METH
    mut_df, meth_df = _load_mut(), _load_meth()

    # 5. Chọn cell theo chính sách thiếu dữ liệu
    has_ge = np.isin(master_ids, ge_pivot.index.values)
    has_mut = np.isin(master_ids, mut_df.index.values)
    has_meth = np.isin(master_ids, meth_df.index.values)
    print(f"=> Cell_list {len(master_ids)} | có GE {has_ge.sum()} | MUT {has_mut.sum()} | METH {has_meth.sum()} "
          f"| đủ 4 omics {(has_ge & has_mut & has_meth).sum()}")
    valid = has_ge & has_mut & has_meth if OMICS_MISSING == 'drop' else has_ge
    print(f"=> OMICS_MISSING='{OMICS_MISSING}': giữ {int(valid.sum())} cell, loại {int((~valid).sum())} cell")
    master_ids, prot = master_ids[valid], prot[valid]
    has_mut, has_meth = has_mut[valid], has_meth[valid]
    cell_dict = {str(cid): idx for idx, cid in enumerate(master_ids)}

    ge_aligned = ge_pivot.reindex(master_ids).values.astype(np.float32)
    mut_aligned = mut_df.reindex(master_ids).fillna(0).values.astype(np.float32)
    meth_aligned = meth_df.reindex(master_ids).fillna(0).values.astype(np.float32)
    assert not np.isnan(ge_aligned).any(), "GE vẫn còn NaN sau khi lọc!"
    del ge_pivot, mut_df, meth_df
    gc.collect()

    # 6. Protein: z-score theo từng protein
    mu, sd = np.nanmean(prot, axis=0), np.nanstd(prot, axis=0)
    sd[sd < 1e-8] = 1.0
    prot = np.nan_to_num((prot - mu) / sd, nan=0.0).astype(np.float32)

    # 7. Ghép [GE | MUT | METH | PROT] + mask (cột theo thứ tự ge, mut, meth, prot)
    dims = {'ge': ge_aligned.shape[1], 'mut': mut_aligned.shape[1],
            'meth': meth_aligned.shape[1], 'prot': prot.shape[1]}
    cell_feature = np.concatenate((ge_aligned, mut_aligned, meth_aligned, prot), axis=1).astype(np.float32)
    ones = np.ones(len(master_ids), dtype=bool)
    mask = np.stack([ones, has_mut, has_meth, ones], axis=1)
    print(f"=> dims {dims} | Cell Feature {cell_feature.shape}")

    cell_feat_file = folder + CELL_FEATURE_FILE
    torch.save({'features': torch.from_numpy(cell_feature), 'dims': dims,
                'mask': torch.from_numpy(mask), 'cell_ids': [str(c) for c in master_ids],
                'missing_policy': OMICS_MISSING}, cell_feat_file)
    print(f"=> Lưu {cell_feat_file} thành công!")
    return cell_dict, cell_feature

save_cell_mut_matrix = save_cell_ge_matrix


def save_mix_drug_cell_matrix():
    f = open(folder + "PANCANCER_IC.csv")
    reader = csv.reader(f)
    next(reader)

    cell_dict, cell_feature = save_cell_ge_matrix()
    drug_dict, drug_smile, smile_graph, smile_frag_graph = load_drug_smile()

    temp_data = []
    for item in reader:
        drug = item[0]
        cell = item[3]
        ic50 = item[8]
        ic50 = 1 / (1 + pow(math.exp(float(ic50)), -0.1))
        temp_data.append((drug, cell, ic50))

    xd, xc, y = [], [], []
    lst_drug, lst_cell = [], []
    random.seed(SPLIT_SEED)
    random.shuffle(temp_data)
    for data in temp_data:
        drug, cell, ic50 = data
        if drug in drug_dict and cell in cell_dict:
            if smile_frag_graph[drug_smile[drug_dict[drug]]] is not None:
                xd.append(drug_smile[drug_dict[drug]])
                # TỐI ƯU BỘ NHỚ: Chỉ lưu cell_idx (số nguyên) thay vì toàn bộ vector 17k chiều!
                xc.append(cell_dict[cell])
                y.append(ic50)
                lst_drug.append(drug)
                lst_cell.append(cell)
        
    with open(os.path.join(AUX_DIR, 'drug_dict'), 'wb') as fp:
        pickle.dump(drug_dict, fp)

    xd, xc, y = np.asarray(xd), np.asarray(xc, dtype=np.int64), np.asarray(y)
    size = int(xd.shape[0] * 0.8)
    size1 = int(xd.shape[0] * 0.9)

    with open(os.path.join(AUX_DIR, 'list_drug_mix_test'), 'wb') as fp:
        pickle.dump(lst_drug[size1:], fp)
    with open(os.path.join(AUX_DIR, 'list_cell_mix_test'), 'wb') as fp:
        pickle.dump(lst_cell[size1:], fp)

    if 'temp_data' in locals():
        del temp_data
    gc.collect()

    dataset = DATASET_NAME
    print('Preparing ' + dataset + ' datasets in dual-graph format with lightweight cell index...')

    # Xóa file processed cũ nếu có để tránh conflict
    for split in ['_train_mix', '_val_mix', '_test_mix']:
        old_f = 'data/processed/' + dataset + split + '.pt'
        if os.path.exists(old_f):
            try:
                os.remove(old_f)
            except:
                pass

    train_data = TestbedDataset(root='data', dataset=dataset+'_train_mix', xd=xd[:size], xt=xc[:size], y=y[:size], smile_graph=smile_graph, smile_frag_graph=smile_frag_graph)
    val_data = TestbedDataset(root='data', dataset=dataset+'_val_mix', xd=xd[size:size1], xt=xc[size:size1], y=y[size:size1], smile_graph=smile_graph, smile_frag_graph=smile_frag_graph)
    test_data = TestbedDataset(root='data', dataset=dataset+'_test_mix', xd=xd[size1:], xt=xc[size1:], y=y[size1:], smile_graph=smile_graph, smile_frag_graph=smile_frag_graph)
    print('Total interactions:', len(y), '| train/val/test:', size, size1 - size, len(y) - size1)
    print("Build dataset completed successfully without OOM!")

def save_blind_drug_matrix():
    f = open(folder + "PANCANCER_IC.csv")
    reader = csv.reader(f)
    next(reader)

    cell_dict, cell_feature = save_cell_ge_matrix()
    drug_dict, drug_smile, smile_graph, smile_frag_graph = load_drug_smile()

    temp_data = []
    for item in reader:
        drug = item[0]
        cell = item[3]
        ic50 = item[8]
        ic50 = 1 / (1 + pow(math.exp(float(ic50)), -0.1))
        temp_data.append((drug, cell, ic50))

    random.seed(SPLIT_SEED)
    random.shuffle(temp_data)
    dict_drug_cell = {}
    for data in temp_data:
        drug, cell, ic50 = data
        if drug in drug_dict and cell in cell_dict:
            if smile_frag_graph[drug_smile[drug_dict[drug]]] is not None:
                if drug in dict_drug_cell:
                    dict_drug_cell[drug].append((cell, ic50))
                else:
                    dict_drug_cell[drug] = [(cell, ic50)]

    xd_train, xc_train, y_train = [], [], []
    xd_val, xc_val, y_val = [], [], []
    xd_test, xc_test, y_test = [], [], []
    lstDrugTest = []

    size = int(len(dict_drug_cell) * 0.8)
    size1 = int(len(dict_drug_cell) * 0.9)
    pos = 0
    for drug, values in dict_drug_cell.items():
        pos += 1
        for v in values:
            cell, ic50 = v
            smi = drug_smile[drug_dict[drug]]
            c_idx = cell_dict[cell]
            if pos < size:
                xd_train.append(smi)
                xc_train.append(c_idx)
                y_train.append(ic50)
            elif pos < size1:
                xd_val.append(smi)
                xc_val.append(c_idx)
                y_val.append(ic50)
            else:
                xd_test.append(smi)
                xc_test.append(c_idx)
                y_test.append(ic50)
                lstDrugTest.append(drug)

    with open(os.path.join(AUX_DIR, 'drug_bind_test'), 'wb') as fp:
        pickle.dump(lstDrugTest, fp)
        
    if 'temp_data' in locals():
        del temp_data
    gc.collect()

    dataset = DATASET_NAME
    for split in ['_train_blind', '_val_blind', '_test_blind']:
        old_f = 'data/processed/' + dataset + split + '.pt'
        if os.path.exists(old_f):
            try:
                os.remove(old_f)
            except:
                pass

    train_data = TestbedDataset(root='data', dataset=dataset+'_train_blind', xd=xd_train, xt=np.asarray(xc_train, dtype=np.int64), y=y_train, smile_graph=smile_graph, smile_frag_graph=smile_frag_graph)
    val_data = TestbedDataset(root='data', dataset=dataset+'_val_blind', xd=xd_val, xt=np.asarray(xc_val, dtype=np.int64), y=y_val, smile_graph=smile_graph, smile_frag_graph=smile_frag_graph)
    test_data = TestbedDataset(root='data', dataset=dataset+'_test_blind', xd=xd_test, xt=np.asarray(xc_test, dtype=np.int64), y=y_test, smile_graph=smile_graph, smile_frag_graph=smile_frag_graph)

def save_blind_cell_matrix():
    f = open(folder + "PANCANCER_IC.csv")
    reader = csv.reader(f)
    next(reader)

    cell_dict, cell_feature = save_cell_ge_matrix()
    drug_dict, drug_smile, smile_graph, smile_frag_graph = load_drug_smile()

    temp_data = []
    for item in reader:
        drug = item[0]
        cell = item[3]
        ic50 = item[8]
        ic50 = 1 / (1 + pow(math.exp(float(ic50)), -0.1))
        temp_data.append((drug, cell, ic50))

    random.seed(SPLIT_SEED)
    random.shuffle(temp_data)
    dict_drug_cell = {}
    for data in temp_data:
        drug, cell, ic50 = data
        if drug in drug_dict and cell in cell_dict:
            if smile_frag_graph[drug_smile[drug_dict[drug]]] is not None:
                if cell in dict_drug_cell:
                    dict_drug_cell[cell].append((drug, ic50))
                else:
                    dict_drug_cell[cell] = [(drug, ic50)]

    xd_train, xc_train, y_train = [], [], []
    xd_val, xc_val, y_val = [], [], []
    xd_test, xc_test, y_test = [], [], []
    lstCellTest = []

    size = int(len(dict_drug_cell) * 0.8)
    size1 = int(len(dict_drug_cell) * 0.9)
    pos = 0
    for cell, values in dict_drug_cell.items():
        pos += 1
        for v in values:
            drug, ic50 = v
            smi = drug_smile[drug_dict[drug]]
            c_idx = cell_dict[cell]
            if pos < size:
                xd_train.append(smi)
                xc_train.append(c_idx)
                y_train.append(ic50)
            elif pos < size1:
                xd_val.append(smi)
                xc_val.append(c_idx)
                y_val.append(ic50)
            else:
                xd_test.append(smi)
                xc_test.append(c_idx)
                y_test.append(ic50)
                lstCellTest.append(cell)

    with open(os.path.join(AUX_DIR, 'cell_bind_test'), 'wb') as fp:
        pickle.dump(lstCellTest, fp)
        
    if 'temp_data' in locals():
        del temp_data
    gc.collect()

    dataset = DATASET_NAME
    for split in ['_train_cell_blind', '_val_cell_blind', '_test_cell_blind']:
        old_f = 'data/processed/' + dataset + split + '.pt'
        if os.path.exists(old_f):
            try:
                os.remove(old_f)
            except:
                pass

    train_data = TestbedDataset(root='data', dataset=dataset+'_train_cell_blind', xd=xd_train, xt=np.asarray(xc_train, dtype=np.int64), y=y_train, smile_graph=smile_graph, smile_frag_graph=smile_frag_graph)
    val_data = TestbedDataset(root='data', dataset=dataset+'_val_cell_blind', xd=xd_val, xt=np.asarray(xc_val, dtype=np.int64), y=y_val, smile_graph=smile_graph, smile_frag_graph=smile_frag_graph)
    test_data = TestbedDataset(root='data', dataset=dataset+'_test_cell_blind', xd=xd_test, xt=np.asarray(xc_test, dtype=np.int64), y=y_test, smile_graph=smile_graph, smile_frag_graph=smile_frag_graph)

def save_best_individual_drug_cell_matrix():
    f = open(folder + "PANCANCER_IC.csv")
    reader = csv.reader(f)
    next(reader)

    cell_dict, cell_feature = save_cell_ge_matrix()
    drug_dict, drug_smile, smile_graph, smile_frag_graph = load_drug_smile()

    temp_data = []
    for item in reader:
        drug = item[0]
        cell = item[3]
        ic50 = item[8]
        ic50 = 1 / (1 + pow(math.exp(float(ic50)), -0.1))
        if drug == "Bortezomib":
            temp_data.append((drug, cell, ic50))
            
    random.seed(SPLIT_SEED)
    random.shuffle(temp_data)
    dict_drug_cell = {}
    for data in temp_data:
        drug, cell, ic50 = data
        if drug in drug_dict and cell in cell_dict:
            if smile_frag_graph[drug_smile[drug_dict[drug]]] is not None:
                if drug in dict_drug_cell:
                    dict_drug_cell[drug].append((cell, ic50))
                else:
                    dict_drug_cell[drug] = [(cell, ic50)]
    cells = []
    xd_train, xc_train, y_train = [], [], []
    for drug, values in dict_drug_cell.items():
        for v in values:
            cell, ic50 = v
            xd_train.append(drug_smile[drug_dict[drug]])
            xc_train.append(cell_dict[cell])
            y_train.append(ic50)
            cells.append(cell)

    with open(os.path.join(AUX_DIR, 'cell_blind_sal'), 'wb') as fp:
        pickle.dump(cells, fp)
        
    if 'temp_data' in locals():
        del temp_data
    gc.collect()
        
    dataset = DATASET_NAME
    old_f = 'data/processed/' + dataset + '_bortezomib.pt'
    if os.path.exists(old_f):
        try:
            os.remove(old_f)
        except:
            pass

    train_data = TestbedDataset(root='data', dataset=dataset+'_bortezomib', xd=xd_train, xt=np.asarray(xc_train, dtype=np.int64), y=y_train, smile_graph=smile_graph, smile_frag_graph=smile_frag_graph, saliency_map=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='prepare dataset to train model')
    parser.add_argument('--choice', type=int, required=False, default=0, help='0.mix test, 1.saliency value, 2.drug blind, 3.cell blind')
    parser.add_argument('--seed', type=int, required=False, default=42, help='Seed for train/val/test split')
    parser.add_argument('--missing', type=str, default='drop', choices=['drop', 'zero'],
                        help="drop: chỉ giữ cell đủ 4 omics | zero: giữ cell có GE+PROT, omics thiếu = 0 + mask")
    args = parser.parse_args()
    SPLIT_SEED = args.seed
    OMICS_MISSING = args.missing
    DATASET_NAME = 'GDSC4omics_' + OMICS_MISSING            # file riêng cho drop / zero
    CELL_FEATURE_FILE = 'cell_features_4omics_' + OMICS_MISSING + '.pt'
    AUX_DIR = os.path.join('data', 'processed', 'aux_' + OMICS_MISSING)
    os.makedirs(AUX_DIR, exist_ok=True)
    print('Dataset name:', DATASET_NAME, '| cell features:', folder + CELL_FEATURE_FILE)
    print('Missing-omics policy:', OMICS_MISSING)
    print('Split seed:', SPLIT_SEED)
    choice = args.choice
    if choice == 0:
        save_mix_drug_cell_matrix()
    elif choice == 1:
        save_best_individual_drug_cell_matrix()
    elif choice == 2:
        save_blind_drug_matrix()
    elif choice == 3:
        save_blind_cell_matrix()
    else:
        print("Invalid option, choose 0 -> 3")
    import json as _json, time as _time
    _suffix = {0: '_mix', 1: '_bortezomib', 2: '_blind', 3: '_cell_blind'}.get(choice)
    if _suffix is not None:
        with open(os.path.join(AUX_DIR, 'split_info' + _suffix + '.json'), 'w') as _f:
            _json.dump({'split_seed': SPLIT_SEED, 'missing': OMICS_MISSING, 'choice': choice,
                        'dataset': DATASET_NAME, 'created': _time.strftime('%Y-%m-%d %H:%M:%S')}, _f, indent=2)
        print('Saved split info ->', os.path.join(AUX_DIR, 'split_info' + _suffix + '.json'))
