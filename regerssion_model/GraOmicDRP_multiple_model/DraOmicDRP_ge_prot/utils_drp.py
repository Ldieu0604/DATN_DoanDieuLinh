import os
import numpy as np
from math import sqrt
from scipy import stats
from torch_geometric.data import InMemoryDataset, DataLoader
from torch_geometric import data as DATA
import torch
import matplotlib.pyplot as plt

class TestbedDataset(InMemoryDataset):
    def __init__(self, root='/tmp', dataset='davis', 
                 xd=None, xt=None, y=None, transform=None,
                 pre_transform=None, smile_graph=None, smile_frag_graph=None, saliency_map=False):
                 
        self.smile_frag_graph = smile_frag_graph # Nhận thêm bộ từ vựng Mảnh
        self.saliency_map = saliency_map
        self.dataset = dataset
        
        super(TestbedDataset, self).__init__(root, transform, pre_transform)
        
        if os.path.isfile(self.processed_paths[0]):
            print('Pre-processed data found: {}, loading ...'.format(self.processed_paths[0]))
            self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)
        else:
            print('Pre-processed data {} not found, doing pre-processing...'.format(self.processed_paths[0]))
            self.process(xd, xt, y, smile_graph)
            self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self):
        return []
        
    @property
    def processed_file_names(self):
        return [self.dataset + '.pt']
        
    def download(self):
        pass
        
    def _download(self):
        pass
        
    def _process(self):
        if not os.path.exists(self.processed_dir):
            os.makedirs(self.processed_dir)

    def process(self, xd, xt, y, smile_graph):
        assert (len(xd) == len(xt) and len(xt) == len(y)), "Lists must be same length!"
        data_list = []
        data_len = len(xd)
        for i in range(data_len):
            if i % 1000 == 0:
                print('Converting SMILES to dual-graph: {}/{}'.format(i+1, data_len))
                
            smiles = xd[i]
            target = xt[i]
            labels = y[i]
            
            # 1. Lấy dữ liệu Đồ thị Nguyên tử (Ga)
            c_size, features, edge_index = smile_graph[smiles]
            if len(edge_index) > 0:
                edge_index_tensor = torch.LongTensor(edge_index).transpose(1, 0)
            else:
                edge_index_tensor = torch.empty((2, 0), dtype=torch.long)
                
            # 2. Lấy dữ liệu Đồ thị Mảnh (Gf) trực tiếp
            if self.smile_frag_graph is not None and self.smile_frag_graph[smiles] is not None:
                f_size, f_features, f_edge_index = self.smile_frag_graph[smiles]
                if len(f_edge_index) > 0:
                    f_edge_index_tensor = torch.LongTensor(f_edge_index).transpose(1, 0)
                else:
                    f_edge_index_tensor = torch.empty((2, 0), dtype=torch.long)
                f_features_tensor = torch.LongTensor(f_features)
            else:
                # Bẫy lỗi nếu phân tử không thể phân rã
                f_edge_index_tensor = torch.empty((2, 0), dtype=torch.long)
                f_features_tensor = torch.empty((0, 1), dtype=torch.long)
            
            # DUNG HỢP VÀO 1 ĐỐI TƯỢNG DATA DUY NHẤT (Tiết kiệm 50% RAM)
            GCNData = DATA.Data(
                x=torch.Tensor(features),
                edge_index=edge_index_tensor,
                frag=f_features_tensor,
                frag_edge_index=f_edge_index_tensor,
                y=torch.FloatTensor([labels])
            )
            
            if self.saliency_map == True:
                GCNData.target = torch.tensor([target], dtype=torch.float, requires_grad=True)
            else:
                GCNData.target = torch.FloatTensor([target])

            GCNData.__setitem__('c_size', torch.LongTensor([c_size]))
            data_list.append(GCNData)

        print('Graph construction done. Saving to file...')
        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])

    def getXD(self):
        return self.xd

# =================================================================
# Các hàm trợ giúp đánh giá đo lường hạ nguồn
# =================================================================
def rmse(y, f): 
    return sqrt(((y - f)**2).mean(axis=0))

def mse(y, f): 
    return ((y - f)**2).mean(axis=0)

def pearson(y, f): 
    return np.corrcoef(y, f)[0, 1]

def spearman(y, f): 
    return stats.spearmanr(y, f)[0]

def ci(y, f):
    ind = np.argsort(y)
    y, f = y[ind], f[ind]
    i = len(y) - 1
    j = i - 1
    z = S = 0.0
    while i > 0:
        while j >= 0:
            if y[i] > y[j]:
                z += 1
                u = f[i] - f[j]
                if u > 0: S += 1
                elif u == 0: S += 0.5
            j -= 1
        i -= 1
        j = i - 1
    return S / z if z > 0 else 0

def draw_loss(train_losses, test_losses, title):
    plt.figure()
    plt.plot(train_losses, label='train loss')
    plt.plot(test_losses, label='test loss')
    plt.title(title)
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend()
    plt.savefig(title + ".png")

def draw_pearson(pearsons, title):
    plt.figure()
    plt.plot(pearsons, label='test pearson')
    plt.title(title)
    plt.xlabel('Epoch'); plt.ylabel('Pearson'); plt.legend()
    plt.savefig(title + ".png")

# =================================================================
# Custom Collate Function (Điều phối Batch song song cho GINConvNet)
# =================================================================
def combine_mol_frag_collate(data_list):
    batch = DATA.Data()
    node_sum_keys = ["edge_index"]
    frag_sum_keys = ["frag_edge_index"]
    no_sum_keys = ["x", "frag", "target"]

    for key in node_sum_keys + frag_sum_keys + no_sum_keys:
        batch[key] = []
    batch.y, batch.node_batch, batch.frag_batch = [], [], []

    cumsum_node = cumsum_frag = i_node = i_frag = 0
    
    for data in data_list:
        num_nodes = data.x.shape[0]
        num_frags = data.frag.shape[0]
        
        batch.node_batch.append(torch.full((num_nodes, ), i_node, dtype=torch.long))
        batch.frag_batch.append(torch.full((num_frags, ), i_frag, dtype=torch.long))
        batch.y.append(data.y)

        for key in node_sum_keys: batch[key].append(data[key] + cumsum_node)
        for key in frag_sum_keys: batch[key].append(data[key] + cumsum_frag)
        for key in no_sum_keys: batch[key].append(data[key])

        cumsum_node += num_nodes
        i_node += 1
        cumsum_frag += num_frags
        i_frag += 1

    batch.x = torch.cat(batch.x, dim=0)
    batch.edge_index = torch.cat(batch.edge_index, dim=-1).long()
    batch.frag = torch.cat(batch.frag, dim=0).long() 
    batch.frag_edge_index = torch.cat(batch.frag_edge_index, dim=-1).long() 
    
    batch.node_batch = torch.cat(batch.node_batch, dim=-1)
    batch.frag_batch = torch.cat(batch.frag_batch, dim=-1)
    batch.y = torch.stack(batch.y)
    
    targets = [t.squeeze() for t in batch.target]
    batch.target = torch.stack(targets).float()
    return batch.contiguous()