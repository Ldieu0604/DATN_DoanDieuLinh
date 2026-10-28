import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Sequential, Linear, ReLU
from torch_geometric.nn import GINConv, global_add_pool


# GINConv + MLP cell encoder (Ablation B: GE-MLP)
# Giống hệt GINConvNet trong ginconv.py, CHỈ thay nhánh CNN 1D của cell line bằng MLP.
# MLP dùng đúng cấu trúc ge_encoder + cell_compressor của mô hình GE + Protein
# (17737 -> 1024 -> 512 -> 128) để cô lập tác động của việc bỏ CNN.
class GINConvNet_MLP(torch.nn.Module):
    def __init__(self, n_output=1, num_features_xd=78, num_features_xt=17737,
                 output_dim=128, dropout=0.2):

        super(GINConvNet_MLP, self).__init__()

        dim = 32
        self.n_output = n_output

        # ---------------- Drug branch (giữ nguyên như GINConvNet) ----------------
        nn1 = Sequential(Linear(num_features_xd, dim), ReLU(), Linear(dim, dim))
        self.conv1 = GINConv(nn1)
        self.bn1 = torch.nn.BatchNorm1d(dim)

        nn2 = Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim))
        self.conv2 = GINConv(nn2)
        self.bn2 = torch.nn.BatchNorm1d(dim)

        nn3 = Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim))
        self.conv3 = GINConv(nn3)
        self.bn3 = torch.nn.BatchNorm1d(dim)

        nn4 = Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim))
        self.conv4 = GINConv(nn4)
        self.bn4 = torch.nn.BatchNorm1d(dim)

        nn5 = Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim))
        self.conv5 = GINConv(nn5)
        self.bn5 = torch.nn.BatchNorm1d(dim)

        self.fc1_xd = Linear(dim, output_dim)

        # ---------------- Cell line branch: MLP thay cho CNN 1D ----------------
        self.ge_encoder = Sequential(
            nn.Linear(num_features_xt, 1024),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.cell_compressor = Sequential(
            nn.Linear(512, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # ---------------- Combined layers (giữ nguyên như GINConvNet) ----------------
        self.fc1 = nn.Linear(2 * output_dim, 1024)
        self.fc2 = nn.Linear(1024, 128)
        self.out = nn.Linear(128, n_output)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        x = F.relu(self.conv1(x, edge_index))
        x = self.bn1(x)
        x = F.relu(self.conv2(x, edge_index))
        x = self.bn2(x)
        x = F.relu(self.conv3(x, edge_index))
        x = self.bn3(x)
        x = F.relu(self.conv4(x, edge_index))
        x = self.bn4(x)
        x = F.relu(self.conv5(x, edge_index))
        x = self.bn5(x)
        x = global_add_pool(x, batch)
        x = F.relu(self.fc1_xd(x))
        x = F.dropout(x, p=0.2, training=self.training)

        # cell line: (batch, 17737) -> MLP -> (batch, 128)
        xt = self.cell_compressor(self.ge_encoder(data.target))

        xc = torch.cat((x, xt), 1)
        xc = self.fc1(xc)
        xc = self.relu(xc)
        xc = self.dropout(xc)
        xc = self.fc2(xc)
        xc = self.relu(xc)
        xc = self.dropout(xc)
        out = self.out(xc)
        out = nn.Sigmoid()(out)
        return out, x
