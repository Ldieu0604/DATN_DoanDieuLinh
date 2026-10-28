import os
import gc
import numpy as np
from math import sqrt
from scipy import stats
try:
    from torch_geometric.loader import DataLoader
except ImportError:
    from torch_geometric.data import DataLoader
from torch_geometric.data import InMemoryDataset
from torch_geometric import data as DATA
import torch
import matplotlib.pyplot as plt

def _torch_load(filepath):
    try:
        return torch.load(filepath, weights_only=False)
    except TypeError:
        return torch.load(filepath)

class TestbedDataset(InMemoryDataset):
    def __init__(self, root='/tmp', dataset='davis', 
                 xd=None, xt=None, y=None, transform=None,
                 pre_transform=None,smile_graph=None,saliency_map=False):

        #root is required for save preprocessed data, default is '/tmp'
        super(TestbedDataset, self).__init__(root, transform, pre_transform)
        # benchmark dataset, default = 'davis'
        self.dataset = dataset
        self.saliency_map = saliency_map
        if os.path.isfile(self.processed_paths[0]):
            print('Pre-processed data found: {}, loading ...'.format(self.processed_paths[0]))
            self.data, self.slices = _torch_load(self.processed_paths[0])
        else:
            print('Pre-processed data {} not found, doing pre-processing...'.format(self.processed_paths[0]))
            self.process(xd, xt, y,smile_graph)
            if xd is None:
                self.data, self.slices = _torch_load(self.processed_paths[0])
            else:
                self.data, self.slices = None, None

    def _load_data(self):
        if (self.data is None or self.slices is None) and os.path.isfile(self.processed_paths[0]):
            self.data, self.slices = _torch_load(self.processed_paths[0])

    def __len__(self):
        if self.slices is None:
            self._load_data()
        return super(TestbedDataset, self).__len__()

    def get(self, idx):
        if self.data is None:
            self._load_data()
        return super(TestbedDataset, self).get(idx)

    @property
    def raw_file_names(self):
        pass
        #return ['some_file_1', 'some_file_2', ...]

    @property
    def processed_file_names(self):
        return [self.dataset + '.pt']

    def download(self):
        # Download to `self.raw_dir`.
        pass

    def _download(self):
        pass

    def _process(self):
        if not os.path.exists(self.processed_dir):
            os.makedirs(self.processed_dir)

    # Customize the process method to fit the task of drug-target affinity prediction
    # Inputs:
    # XD - list of SMILES, XT: list of encoded target (categorical or one-hot),
    # Y: list of labels (i.e. affinity)
    # Return: PyTorch-Geometric format processed data
    def process(self, xd, xt, y, smile_graph):
        assert (len(xd) == len(xt) and len(xt) == len(y)), "The three lists must be the same length!"
        data_len = len(xd)
        
        # 1. Pre-convert graphs for unique SMILES once to avoid repeated conversions
        # and eliminate the "Creating a tensor from a list of numpy.ndarrays is extremely slow" warning.
        cache_graph = {}
        unique_smiles = set(xd)
        print('Pre-converting {} unique drug molecules to graphs...'.format(len(unique_smiles)))
        for s in unique_smiles:
            if s in smile_graph:
                c_size, feats, edge_idx = smile_graph[s]
                f_arr = np.asarray(feats, dtype=np.float32)
                e_arr = np.asarray(edge_idx, dtype=np.int64)
                if e_arr.ndim == 2 and e_arr.shape[1] == 2:
                    e_arr = e_arr.T
                cache_graph[s] = (
                    torch.from_numpy(f_arr),
                    torch.from_numpy(e_arr).contiguous(),
                    torch.LongTensor([c_size])
                )

        data_list = []
        for i in range(data_len):
            smiles = xd[i]
            labels = y[i]
            
            x, edge_index, c_size = cache_graph[smiles]
            # Construct graph data WITHOUT holding large 17k-dimensional target in every individual Data object
            # This drastically reduces RAM usage and prevents Kaggle/GPU out-of-memory crash.
            GCNData = DATA.Data(
                x=x,
                edge_index=edge_index,
                y=torch.FloatTensor([labels]),
                c_size=c_size
            )
            data_list.append(GCNData)
            
            if (i + 1) % 25000 == 0 or i == data_len - 1:
                print('Processing sample: {}/{} ({:.1f}%)'.format(i + 1, data_len, 100.0 * (i + 1) / data_len))

        if self.pre_filter is not None:
            data_list = [data for data in data_list if self.pre_filter(data)]

        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]

        print('Graph construction done. Collating data...')
        data, slices = self.collate(data_list)
        del data_list
        gc.collect()

        # 2. Attach target features efficiently in a single operation
        print('Attaching target cell features (size: {})...'.format(len(xt)))
        if isinstance(xt, np.ndarray) and xt.dtype == np.float32:
            target_tensor = torch.from_numpy(xt)
        else:
            target_tensor = torch.as_tensor(np.asarray(xt, dtype=np.float32), dtype=torch.float32)

        if self.saliency_map:
            target_tensor.requires_grad = True

        data.target = target_tensor
        slices['target'] = torch.arange(data_len + 1, dtype=torch.long)

        # 3. Save preprocessed data
        if not os.path.exists(self.processed_dir):
            os.makedirs(self.processed_dir)
        torch.save((data, slices), self.processed_paths[0])
        print('Successfully saved to:', self.processed_paths[0])

    def getXD(self):
        return self.xd

def rmse(y,f):
    rmse = sqrt(((y - f)**2).mean(axis=0))
    return rmse
def mse(y,f):
    mse = ((y - f)**2).mean(axis=0)
    return mse
def pearson(y,f):
    rp = np.corrcoef(y, f)[0,1]
    return rp
def spearman(y,f):
    rs = stats.spearmanr(y, f)[0]
    return rs
def ci(y,f):
    ind = np.argsort(y)
    y = y[ind]
    f = f[ind]
    i = len(y)-1
    j = i-1
    z = 0.0
    S = 0.0
    while i > 0:
        while j >= 0:
            if y[i] > y[j]:
                z = z+1
                u = f[i] - f[j]
                if u > 0:
                    S = S + 1
                elif u == 0:
                    S = S + 0.5
            j = j - 1
        i = i - 1
        j = i-1
    ci = S/z
    return ci

def draw_loss(train_losses, test_losses, title):
    plt.figure()
    plt.plot(train_losses, label='train loss')
    plt.plot(test_losses, label='test loss')

    plt.title(title)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    # save image
    plt.savefig(title+".png")  # should before show method

def draw_pearson(pearsons, title):
    plt.figure()
    plt.plot(pearsons, label='test pearson')

    plt.title(title)
    plt.xlabel('Epoch')
    plt.ylabel('Pearson')
    plt.legend()
    # save image
    plt.savefig(title+".png")  # should before show method