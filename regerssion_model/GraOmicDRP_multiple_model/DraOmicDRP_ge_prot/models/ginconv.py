import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Sequential, Linear, ReLU, Dropout
from torch_geometric.nn import GINConv, global_add_pool


def get_conv_xt_size(length, n_layers=3, kernel=8, pool=3, last_channels=128):
    """Kích thước sau 3 khối Conv1d(k=8) + MaxPool1d(3) - giống GraphDRP/GraOmicDRP gốc."""
    for _ in range(n_layers):
        length = (length - kernel + 1) // pool
    return length * last_channels


# =====================================================================
# 1. ENCODER CHO TỪNG OMICS
# =====================================================================
class GECNNEncoder(nn.Module):
    """CNN 1D trên vector GE - GIỮ NGUYÊN kiến trúc GraphDRP / GraOmicDRP gốc."""
    def __init__(self, num_features, n_filters=32, output_dim=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, n_filters, kernel_size=8), nn.ReLU(), nn.MaxPool1d(3),
            nn.Conv1d(n_filters, n_filters * 2, kernel_size=8), nn.ReLU(), nn.MaxPool1d(3),
            nn.Conv1d(n_filters * 2, n_filters * 4, kernel_size=8), nn.ReLU(), nn.MaxPool1d(3),
        )
        self.fc = nn.Linear(get_conv_xt_size(num_features, last_channels=n_filters * 4), output_dim)

    def forward(self, x):                       # x: (B, n_genes)
        x = self.conv(x.unsqueeze(1))           # (B, 128, L)
        return self.fc(x.flatten(1))            # (B, output_dim)


class GEMLPEncoder(nn.Module):
    """MLP trên GE (dùng cho ablation so với CNN)."""
    def __init__(self, num_features, output_dim=128, dropout=0.2):
        super().__init__()
        self.net = Sequential(
            Linear(num_features, 1024), ReLU(), Dropout(dropout),
            Linear(1024, 512), ReLU(), Dropout(dropout),
            Linear(512, output_dim), ReLU(), Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class ProteinEncoder(nn.Module):
    """MLP nhỏ cho protein (~214 chiều). Không dùng CNN vì thứ tự protein không có cấu trúc cục bộ."""
    def __init__(self, num_features, output_dim=128, hidden=256, dropout=0.2):
        super().__init__()
        self.net = Sequential(
            Linear(num_features, hidden), nn.BatchNorm1d(hidden), ReLU(), Dropout(dropout),
            Linear(hidden, output_dim),
        )

    def forward(self, x):
        return self.net(x)


# =====================================================================
# 2. CÁC CHIẾN LƯỢC FUSION GE + PROTEIN
# =====================================================================
class GatedResidualFusion(nn.Module):
    """cell = LN(ge + g * prot), g = sigmoid(W[ge; prot]).
    GE là tín hiệu chính, protein chỉ CỘNG THÊM phần bổ sung (không bắt GE nhường chỗ
    như gate lồi g*ge + (1-g)*prot). Bias âm => lúc đầu g ~ 0.12, mô hình bắt đầu gần như GE-only."""
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Linear(2 * dim, dim)
        nn.init.constant_(self.gate.bias, -2.0)
        self.norm = nn.LayerNorm(dim)

    def forward(self, ge, prot):
        g = torch.sigmoid(self.gate(torch.cat([ge, prot], dim=1)))
        return self.norm(ge + g * prot)


class TokenAttentionFusion(nn.Module):
    """Coi [drug, GE, protein] là 3 token -> Transformer encoder (self-attention giữa các modality),
    tương tự ý tưởng fusion bằng attention trong DeepTTA / DRPreter."""
    def __init__(self, dim, n_tokens, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.modality_emb = nn.Parameter(torch.zeros(1, n_tokens, dim))
        nn.init.normal_(self.modality_emb, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=n_heads, dim_feedforward=dim * 4,
                                           dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)

    def forward(self, tokens):                  # list of (B, dim)
        x = torch.stack(tokens, dim=1) + self.modality_emb
        return self.encoder(x).flatten(1)       # (B, n_tokens * dim)


# =====================================================================
# 3. MÔ HÌNH CHÍNH
# =====================================================================
class GINConvNet(torch.nn.Module):
    """
    ge_encoder : 'cnn' (như bài báo gốc) | 'mlp'
    use_protein: có dùng protein hay không
    fusion     : 'concat'    - late fusion [drug, ge, prot] (GraOmicDRP / DeepCDR / MOLI)
                 'gated'     - gated residual: ge + g*prot
                 'attention' - transformer trên 3 token [drug, ge, prot]
    use_frag   : True = AtomGNN + FragGNN ; False = chỉ AtomGNN (giống GraphDRP gốc)
    """
    def __init__(self, n_output=1, num_features_xd=78, num_features_xf=32, num_features_ge=17737,
                 cell_features_path="data/cell_features.pt", output_dim=128, dropout=0.2,
                 ge_encoder='cnn', fusion='concat', use_protein=True, use_frag=True):
        super(GINConvNet, self).__init__()
        assert ge_encoder in ('cnn', 'mlp'), ge_encoder
        assert fusion in ('concat', 'gated', 'attention'), fusion
        self.num_features_ge = num_features_ge
        self.ge_encoder_type, self.fusion, self.use_protein, self.use_frag = ge_encoder, fusion, use_protein, use_frag
        dim = 32

        # ---------------- Bảng tra cứu đặc trưng tế bào (GE + Protein) ----------------
        if not os.path.exists(cell_features_path):
            raise FileNotFoundError(f"Không thấy {cell_features_path} - hãy chạy preprocess.py trước!")
        cell_feats = torch.load(cell_features_path, map_location='cpu')
        cell_feats = cell_feats.float() if isinstance(cell_feats, torch.Tensor) else torch.tensor(cell_feats, dtype=torch.float32)
        self.register_buffer('all_cell_features', cell_feats)
        self.num_features_prot = cell_feats.shape[1] - num_features_ge
        if use_protein and self.num_features_prot <= 0:
            raise ValueError("cell_features.pt không chứa cột protein!")
        print(f"=> cell features {tuple(cell_feats.shape)} | GE {num_features_ge} | Protein {self.num_features_prot}")
        print(f"=> Config: ge_encoder={ge_encoder}, use_protein={use_protein}, fusion={fusion}, use_frag={use_frag}")

        # ---------------- Nhánh thuốc: AtomGNN (+ FragGNN) ----------------
        nn1 = Sequential(Linear(num_features_xd, dim), ReLU(), Linear(dim, dim)); self.conv1 = GINConv(nn1); self.bn1 = torch.nn.BatchNorm1d(dim)
        nn2 = Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim)); self.conv2 = GINConv(nn2); self.bn2 = torch.nn.BatchNorm1d(dim)
        nn3 = Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim)); self.conv3 = GINConv(nn3); self.bn3 = torch.nn.BatchNorm1d(dim)
        nn4 = Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim)); self.conv4 = GINConv(nn4); self.bn4 = torch.nn.BatchNorm1d(dim)
        nn5 = Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim)); self.conv5 = GINConv(nn5); self.bn5 = torch.nn.BatchNorm1d(dim)
        self.fc1_xd = Linear(dim, output_dim)

        if use_frag:
            self.frag_embedding = nn.Embedding(num_embeddings=3205, embedding_dim=num_features_xf)
            nn_f1 = Sequential(Linear(num_features_xf, dim), ReLU(), Linear(dim, dim)); self.frag_conv1 = GINConv(nn_f1); self.frag_bn1 = torch.nn.BatchNorm1d(dim)
            nn_f2 = Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim)); self.frag_conv2 = GINConv(nn_f2); self.frag_bn2 = torch.nn.BatchNorm1d(dim)
            nn_f3 = Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim)); self.frag_conv3 = GINConv(nn_f3); self.frag_bn3 = torch.nn.BatchNorm1d(dim)
            nn_f4 = Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim)); self.frag_conv4 = GINConv(nn_f4); self.frag_bn4 = torch.nn.BatchNorm1d(dim)
            nn_f5 = Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim)); self.frag_conv5 = GINConv(nn_f5); self.frag_bn5 = torch.nn.BatchNorm1d(dim)
            self.fc1_xf = Linear(dim, output_dim)
            self.alpha = nn.Parameter(torch.tensor(0.5))

        # ---------------- Nhánh tế bào ----------------
        if ge_encoder == 'cnn':
            self.ge_enc = GECNNEncoder(num_features_ge, output_dim=output_dim)
        else:
            self.ge_enc = GEMLPEncoder(num_features_ge, output_dim=output_dim, dropout=dropout)

        n_tokens = 2
        if use_protein:
            self.prot_enc = ProteinEncoder(self.num_features_prot, output_dim=output_dim, dropout=dropout)
            if fusion == 'gated':
                self.fuse = GatedResidualFusion(output_dim)
            elif fusion == 'attention':
                self.fuse = TokenAttentionFusion(output_dim, n_tokens=3)
            n_tokens = 2 if fusion == 'gated' else 3
        head_in = output_dim * n_tokens

        # ---------------- Prediction head (giống GraphDRP gốc) ----------------
        self.fc1 = nn.Linear(head_in, 1024)
        self.fc2 = nn.Linear(1024, 128)
        self.out = nn.Linear(128, n_output)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def encode_drug(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.node_batch
        x = F.relu(self.conv1(x, edge_index)); x = self.bn1(x)
        x = F.relu(self.conv2(x, edge_index)); x = self.bn2(x)
        x = F.relu(self.conv3(x, edge_index)); x = self.bn3(x)
        x = F.relu(self.conv4(x, edge_index)); x = self.bn4(x)
        x = F.relu(self.conv5(x, edge_index)); x = self.bn5(x)
        z_a = F.relu(self.fc1_xd(global_add_pool(x, batch)))
        if not self.use_frag:
            return z_a

        f_x, f_edge_index, f_batch = data.frag, data.frag_edge_index, data.frag_batch
        f_x = self.frag_embedding(f_x.squeeze(-1))
        f_x = F.relu(self.frag_conv1(f_x, f_edge_index)); f_x = self.frag_bn1(f_x)
        f_x = F.relu(self.frag_conv2(f_x, f_edge_index)); f_x = self.frag_bn2(f_x)
        f_x = F.relu(self.frag_conv3(f_x, f_edge_index)); f_x = self.frag_bn3(f_x)
        f_x = F.relu(self.frag_conv4(f_x, f_edge_index)); f_x = self.frag_bn4(f_x)
        f_x = F.relu(self.frag_conv5(f_x, f_edge_index)); f_x = self.frag_bn5(f_x)
        z_f = F.relu(self.fc1_xf(global_add_pool(f_x, f_batch)))
        a = torch.sigmoid(self.alpha)
        return a * z_a + (1.0 - a) * z_f

    def forward(self, data):
        drug = F.dropout(self.encode_drug(data), p=0.2, training=self.training)

        cell = self.all_cell_features[data.target.view(-1).long()]
        ge = self.ge_enc(cell[:, :self.num_features_ge])

        if not self.use_protein:
            h = torch.cat([drug, ge], dim=1)
        else:
            prot = self.prot_enc(cell[:, self.num_features_ge:])
            if self.fusion == 'concat':
                h = torch.cat([drug, ge, prot], dim=1)
            elif self.fusion == 'gated':
                h = torch.cat([drug, self.fuse(ge, prot)], dim=1)
            else:
                h = self.fuse([drug, ge, prot])

        h = self.dropout(self.relu(self.fc1(h)))
        h = self.dropout(self.relu(self.fc2(h)))
        out = torch.sigmoid(self.out(h))
        return out, drug
