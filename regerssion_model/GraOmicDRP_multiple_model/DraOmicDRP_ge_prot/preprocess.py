import os
import csv
from pubchempy import *
import numpy as np
import math
import pandas as pd
from rdkit import Chem
import networkx as nx
from utils_drp import *
import random
import pickle
import argparse
import gc
import torch
from sklearn.model_selection import KFold, train_test_split

from mol_bpe import Tokenizer
tokenizer = Tokenizer("vocab.txt")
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

def save_mix_cell_matrix():
    # 1. Đọc danh sách ID Cell line chuẩn (thứ tự hàng của Hybrid_Proteomics.npy theo file này)
    cell_list_df = pd.read_csv(folder + "Cell_list.csv")
    master_ids = cell_list_df['Name'].astype(str).str.strip().values

    # 2. Đọc GE (17,737 gene) - chuẩn hoá min-max toàn cục giống single model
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
    del ge_df, vals, norm_vals
    gc.collect()

    # 3. Protein (hàng theo thứ tự Cell_list.csv)
    prot_path = folder + 'Hybrid_Proteomics.npy'
    print(f"Đang nạp đặc trưng protein từ {prot_path}...")
    prot_features = np.load(prot_path).astype(np.float32)
    assert prot_features.shape[0] == len(master_ids), \
        f"Protein có {prot_features.shape[0]} hàng nhưng Cell_list có {len(master_ids)} cell -> không căn chỉnh được!"

    # 4. FIX: LOẠI cell không có GE (trước đây fillna(0) -> 89 cell có GE toàn 0)
    valid_mask = np.isin(master_ids, np.array(cell_names))
    print(f"=> Loại {int((~valid_mask).sum())} cell không có GE, giữ {int(valid_mask.sum())} cell")
    master_ids = master_ids[valid_mask]
    prot_features = prot_features[valid_mask]
    cell_dict = {str(cid): idx for idx, cid in enumerate(master_ids)}

    ge_aligned = ge_pivot.reindex(master_ids).values.astype(np.float32)
    assert not np.isnan(ge_aligned).any(), "GE vẫn còn NaN sau khi lọc!"
    del ge_pivot
    gc.collect()

    # 5. FIX: chuẩn hoá protein (z-score theo từng protein) - trước đây dùng giá trị thô
    n_nan = int(np.isnan(prot_features).sum())
    print(f"=> Protein raw: min {np.nanmin(prot_features):.4f}, max {np.nanmax(prot_features):.4f}, NaN: {n_nan}")
    mu = np.nanmean(prot_features, axis=0)
    sd = np.nanstd(prot_features, axis=0)
    sd[sd < 1e-8] = 1.0
    prot_features = np.nan_to_num((prot_features - mu) / sd, nan=0.0).astype(np.float32)
    print(f"=> Kích thước GE: {ge_aligned.shape} | Protein: {prot_features.shape}")

    # 6. Ghép GE + Protein
    cell_feature = np.concatenate((ge_aligned, prot_features), axis=1).astype(np.float32)
    print(f"=> Kích thước Cell Feature hoàn chỉnh: {cell_feature.shape}")

    cell_feat_file = folder + 'cell_features.pt'
    print(f"Đang lưu bảng tra cứu tế bào vào {cell_feat_file}...")
    torch.save(torch.from_numpy(cell_feature), cell_feat_file)
    print("=> Lưu cell_features.pt thành công!")

    return cell_dict, cell_feature

def save_mix_drug_cell_matrix():
    f = open(folder + "PANCANCER_IC.csv")
    reader = csv.reader(f)
    next(reader)

    cell_dict, cell_feature = save_mix_cell_matrix()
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
        
    with open('drug_dict', 'wb') as fp:
        pickle.dump(drug_dict, fp)

    xd, xc, y = np.asarray(xd), np.asarray(xc, dtype=np.int64), np.asarray(y)
    lst_drug, lst_cell = np.array(lst_drug), np.array(lst_cell)

    if 'temp_data' in locals():
        del temp_data
    gc.collect()

    dataset = 'GDSC'
    print('Preparing ' + dataset + ' datasets in dual-graph format with lightweight cell index...')

    kf = KFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED)

    for fold, (train_val_idx, test_idx) in enumerate(kf.split(xd), 1):
        print(f"--- Đang xử lý fold {fold} ---")

        fold_dir = f'data/fold_{fold}'
        os.makedirs(fold_dir, exist_ok=True)

        train_idx, val_idx = train_test_split(train_val_idx, test_size=0.1, random_state=SPLIT_SEED)

        xd_train, xc_train, y_train = xd[train_idx], xc[train_idx], y[train_idx]
        xd_val, xc_val, y_val = xd[val_idx], xc[val_idx], y[val_idx]
        xd_test, xc_test, y_test = xd[test_idx], xc[test_idx], y[test_idx]

        with open(f'list_drug_mix_test_fold{fold}', 'wb') as fp:
            pickle.dump(lst_drug[test_idx].tolist(), fp)
        with open(f'list_cell_mix_test_fold{fold}', 'wb') as fp:
            pickle.dump(lst_cell[test_idx].tolist(), fp)

        for split in ['_train_mix', '_val_mix', '_test_mix']:
            old_f = f'data/processed/{dataset}_fold{fold}{split}.pt'
            if os.path.exists(old_f):
                try: 
                    os.remove(old_f)
                except: 
                    pass

        train_data = TestbedDataset(root=fold_dir, dataset=f'{dataset}_train_mix', xd=xd_train.tolist(), xt=xc_train, y=y_train.tolist(), smile_graph=smile_graph, smile_frag_graph=smile_frag_graph)
        val_data = TestbedDataset(root=fold_dir, dataset=f'{dataset}_val_mix', xd=xd_val.tolist(), xt=xc_val, y=y_val.tolist(), smile_graph=smile_graph, smile_frag_graph=smile_frag_graph)
        test_data = TestbedDataset(root=fold_dir, dataset=f'{dataset}_test_mix', xd=xd_test.tolist(), xt=xc_test, y=y_test.tolist(), smile_graph=smile_graph, smile_frag_graph=smile_frag_graph)

    print("Build dataset completed successfully without OOM!")

def save_blind_drug_matrix():
    f = open(folder + "PANCANCER_IC.csv")
    reader = csv.reader(f)
    next(reader)

    cell_dict, cell_feature = save_mix_cell_matrix()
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

    with open('drug_bind_test', 'wb') as fp:
        pickle.dump(lstDrugTest, fp)
        
    if 'temp_data' in locals():
        del temp_data
    gc.collect()

    dataset = 'GDSC'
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

    cell_dict, cell_feature = save_mix_cell_matrix()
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

    with open('cell_bind_test', 'wb') as fp:
        pickle.dump(lstCellTest, fp)
        
    if 'temp_data' in locals():
        del temp_data
    gc.collect()

    dataset = 'GDSC'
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

    cell_dict, cell_feature = save_mix_cell_matrix()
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

    with open('cell_blind_sal', 'wb') as fp:
        pickle.dump(cells, fp)
        
    if 'temp_data' in locals():
        del temp_data
    gc.collect()
        
    dataset = 'GDSC'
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
    args = parser.parse_args()
    SPLIT_SEED = args.seed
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
