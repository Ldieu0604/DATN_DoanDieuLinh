import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Sequential, Linear, ReLU, Dropout
from torch_geometric.nn import GINConv, global_add_pool

OMICS_ORDER = ('ge', 'mut', 'meth', 'prot')


def get_conv_xt_size(length, n_layers=3, kernel=8, pool=3, last_channels=128):
    """Kích thước sau 3 khối Conv1d(k=8) + MaxPool1d(3) - giống GraphDRP/GraOmicDRP gốc."""
    for _ in range(n_layers):
        length = (length - kernel + 1) // pool
    return length * last_channels


# =====================================================================
# 1. ENCODER CHO TỪNG OMICS  (mỗi omics -> vector D chiều)
# =====================================================================
class OmicCNNEncoder(nn.Module):
    """CNN 1D như GraphDRP / GraOmicDRP gốc (dùng cho GE, MUT, METH)."""
    def __init__(self, num_features, n_filters=32, output_dim=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, n_filters, kernel_size=8), nn.ReLU(), nn.MaxPool1d(3),
            nn.Conv1d(n_filters, n_filters * 2, kernel_size=8), nn.ReLU(), nn.MaxPool1d(3),
            nn.Conv1d(n_filters * 2, n_filters * 4, kernel_size=8), nn.ReLU(), nn.MaxPool1d(3),
        )
        self.fc = nn.Linear(get_conv_xt_size(num_features, last_channels=n_filters * 4), output_dim)

    def forward(self, x):                       # (B, F)
        return self.fc(self.conv(x.unsqueeze(1)).flatten(1))


GECNNEncoder = OmicCNNEncoder                    # giữ tên cũ


class OmicMLPEncoder(nn.Module):
    """MLP (dùng cho protein; hoặc GE/MUT/METH khi chọn --*_encoder mlp)."""
    def __init__(self, num_features, output_dim=128, dropout=0.2, deep=False):
        super().__init__()
        if deep:   # cho vector lớn như GE 17k
            self.net = Sequential(Linear(num_features, 1024), ReLU(), Dropout(dropout),
                                  Linear(1024, 512), ReLU(), Dropout(dropout),
                                  Linear(512, output_dim))
        else:
            hidden = 256
            self.net = Sequential(Linear(num_features, hidden), nn.BatchNorm1d(hidden), ReLU(), Dropout(dropout),
                                  Linear(hidden, output_dim))

    def forward(self, x):
        return self.net(x)


# =====================================================================
# 2. CÁC CHIẾN LƯỢC FUSION CELL BRANCH (K omics -> 1 vector D chiều)
#    Mọi fusion đều trả về đúng D chiều => prediction head GIỐNG HỆT nhau,
#    khác biệt kết quả chỉ đến từ cách fusion.
#    mask: (B, K) bool, False = cell thiếu omics đó (chỉ xảy ra khi --missing zero)
# =====================================================================
class ConcatFusion(nn.Module):
    """[e_1; ...; e_K] -> MLP -> D. Baseline kiểu GraOmicDRP/MOLI (concat) nhưng chiếu về D."""
    def __init__(self, dim, k, dropout=0.2):
        super().__init__()
        self.proj = Sequential(Linear(k * dim, dim), ReLU(), Dropout(dropout))

    def forward(self, embs, mask):
        return self.proj(torch.cat(embs, dim=1))


class ModalityGateFusion(nn.Module):
    """Attention pooling trên các omics: a_k = softmax_k(w^T tanh(W e_k)); cell = sum a_k e_k.
    Trọng số a_k cho biết mỗi cell dựa vào omics nào nhiều nhất (diễn giải được)."""
    def __init__(self, dim, k, hidden=64):
        super().__init__()
        self.score = Sequential(Linear(dim, hidden), nn.Tanh(), Linear(hidden, 1, bias=False))
        self.last_weights = None

    def forward(self, embs, mask):
        x = torch.stack(embs, dim=1)                         # (B, K, D)
        logits = self.score(x).squeeze(-1)                   # (B, K)
        logits = logits.masked_fill(~mask, float('-inf'))
        a = torch.nan_to_num(torch.softmax(logits, dim=1))   # hàng thiếu hết omics -> 0
        self.last_weights = a.detach()
        return (a.unsqueeze(-1) * x).sum(1)


class GatedResidualFusion(nn.Module):
    """cell = LN(anchor + sum_k g_k * e_k), g_k = sigmoid(W_k[anchor; e_k]).
    Anchor = GE (tín hiệu mạnh nhất). Bias âm => ban đầu g ~ 0.12, mô hình bắt đầu gần như GE-only,
    các omics khác chỉ CỘNG THÊM phần bổ sung."""
    def __init__(self, dim, k):
        super().__init__()
        self.gates = nn.ModuleList([nn.Linear(2 * dim, dim) for _ in range(k - 1)])
        for g in self.gates:
            nn.init.constant_(g.bias, -2.0)
        self.norm = nn.LayerNorm(dim)

    def forward(self, embs, mask):
        anchor, h = embs[0], embs[0]
        for i, (gate, e) in enumerate(zip(self.gates, embs[1:]), start=1):
            g = torch.sigmoid(gate(torch.cat([anchor, e], dim=1)))
            h = h + g * e * mask[:, i:i + 1].float()
        return self.norm(h)


class TokenAttentionFusion(nn.Module):
    """Mỗi omics là 1 token (+ modality embedding) + 1 token [CELL]; Transformer encoder
    học tương tác giữa các omics; lấy output token [CELL] làm biểu diễn tế bào."""
    def __init__(self, dim, k, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.modality_emb = nn.Parameter(torch.zeros(1, k, dim))
        nn.init.normal_(self.cls, std=0.02)
        nn.init.normal_(self.modality_emb, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=n_heads, dim_feedforward=dim * 4,
                                           dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, embs, mask):
        x = torch.stack(embs, dim=1) + self.modality_emb      # (B, K, D)
        x = torch.cat([self.cls.expand(x.size(0), -1, -1), x], dim=1)
        pad = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], dim=1)   # True = bỏ qua
        return self.norm(self.encoder(x, src_key_padding_mask=pad)[:, 0])


class HierarchicalFusion(nn.Module):
    """Hai tầng: (1) concat các omics 'truyền thống' (GE/MUT/METH) -> D;
    (2) protein được gated-residual cộng vào: cell = LN(h_omics + g * prot).
    Trả lời trực tiếp câu hỏi: protein bổ sung gì cho 3-omics?"""
    def __init__(self, dim, k, dropout=0.2):
        super().__init__()
        self.omics = ConcatFusion(dim, k - 1, dropout)
        self.gate = nn.Linear(2 * dim, dim)
        nn.init.constant_(self.gate.bias, -2.0)
        self.norm = nn.LayerNorm(dim)

    def forward(self, embs, mask):                      # protein luôn là token cuối
        h = self.omics(embs[:-1], mask[:, :-1])
        prot = embs[-1] * mask[:, -1:].float()
        g = torch.sigmoid(self.gate(torch.cat([h, prot], dim=1)))
        return self.norm(h + g * prot)


# 'concat_raw' KHÔNG có module fusion: cell = [e_1; ...; e_K] (K*D chiều) nối thẳng với drug
# => late fusion phẳng y hệt GraOmicDRP gốc (FC1 nhận 256/384/512... chiều). Xử lý trong GINConvNet.
CELL_FUSIONS = {
    'concat_raw': None,
    'concat': ConcatFusion,
    'gate': ModalityGateFusion,
    'gated_residual': GatedResidualFusion,
    'attention': TokenAttentionFusion,
    'hierarchical': HierarchicalFusion,
}


# =====================================================================
# 3. MÔ HÌNH CHÍNH
# =====================================================================
class GINConvNet(torch.nn.Module):
    """
    omics       : tập con của ('ge','mut','meth','prot'), thứ tự luôn theo OMICS_ORDER
    cell_fusion : 'concat_raw' (late fusion phẳng như GraOmicDRP: [drug; e_1; ...; e_K] -> FC1)
                  'concat' | 'gate' | 'gated_residual' | 'attention' | 'hierarchical'
                  (các kiểu này fusion K omics -> D chiều trong cell branch trước)
    *_encoder   : 'cnn' | 'mlp' cho GE / MUT / METH (protein luôn MLP)
    use_frag    : True = AtomGNN + FragGNN ; False = chỉ AtomGNN (giống GraphDRP gốc)
    Cell branch (fusion K omics -> D) được tính XONG rồi mới ghép với drug branch: [drug; cell] -> head.
    """
    def __init__(self, n_output=1, num_features_xd=78, num_features_xf=32,
                 cell_features_path="data/cell_features_4omics.pt", output_dim=128, dropout=0.2,
                 omics=OMICS_ORDER, cell_fusion='concat',
                 ge_encoder='cnn', mut_encoder='cnn', meth_encoder='cnn', use_frag=True):
        super(GINConvNet, self).__init__()
        omics = tuple(o for o in OMICS_ORDER if o in omics)
        assert len(omics) >= 1, "Cần ít nhất 1 omics"
        assert cell_fusion in CELL_FUSIONS, cell_fusion
        if cell_fusion == 'hierarchical':
            assert omics[-1] == 'prot' and len(omics) >= 2, "hierarchical cần 'prot' + ít nhất 1 omics khác"
        if len(omics) == 1:
            cell_fusion = 'none'
        self.omics, self.cell_fusion, self.use_frag = omics, cell_fusion, use_frag
        dim = 32

        # ---------------- Bảng tra cứu đặc trưng tế bào ----------------
        if not os.path.exists(cell_features_path):
            raise FileNotFoundError(f"Không thấy {cell_features_path} - hãy chạy preprocess.py trước!")
        blob = torch.load(cell_features_path, map_location='cpu', weights_only=False)
        feats, dims = blob['features'].float(), blob['dims']
        self.register_buffer('all_cell_features', feats)
        self.register_buffer('all_cell_mask', blob['mask'].bool())       # (N_cell, 4)
        offsets, start = {}, 0
        for o in OMICS_ORDER:
            offsets[o] = (start, start + dims[o]); start += dims[o]
        assert start == feats.shape[1], f"dims {dims} không khớp features {tuple(feats.shape)}"
        self.slices = {o: offsets[o] for o in omics}
        self.mask_cols = [OMICS_ORDER.index(o) for o in omics]
        print(f"=> cell features {tuple(feats.shape)} | dims {dims}")
        print(f"=> Config: omics={omics}, cell_fusion={cell_fusion}, encoders(ge/mut/meth)="
              f"{ge_encoder}/{mut_encoder}/{meth_encoder}, use_frag={use_frag}")

        # ---------------- Nhánh thuốc: AtomGNN (+ FragGNN) - GIỮ NGUYÊN ----------------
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

        # ---------------- Nhánh tế bào: encoder từng omics ----------------
        enc_type = {'ge': ge_encoder, 'mut': mut_encoder, 'meth': meth_encoder, 'prot': 'mlp'}
        self.encoders = nn.ModuleDict()
        for o in omics:
            n = dims[o]
            if enc_type[o] == 'cnn':
                self.encoders[o] = OmicCNNEncoder(n, output_dim=output_dim)
            else:
                self.encoders[o] = OmicMLPEncoder(n, output_dim=output_dim, dropout=dropout, deep=(n > 5000))
        self.fuse = CELL_FUSIONS[cell_fusion](output_dim, len(omics)) if cell_fusion not in ('none', 'concat_raw') else None
        cell_dim = output_dim * len(omics) if cell_fusion == 'concat_raw' else output_dim

        # ---------------- Prediction head: [drug; cell] -> IC50 (giống GraphDRP gốc) ----------------
        self.fc1 = nn.Linear(output_dim + cell_dim, 1024)
        self.fc2 = nn.Linear(1024, 128)
        self.out = nn.Linear(128, n_output)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    @property
    def last_modality_weights(self):
        return getattr(self.fuse, 'last_weights', None)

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

    def encode_cell(self, idx):
        cell = self.all_cell_features[idx]
        mask = self.all_cell_mask[idx][:, self.mask_cols]                    # (B, K)
        embs = []
        for k, o in enumerate(self.omics):
            s, e = self.slices[o]
            embs.append(self.encoders[o](cell[:, s:e]) * mask[:, k:k + 1].float())
        if self.cell_fusion == 'concat_raw':
            return torch.cat(embs, dim=1)                                    # (B, K*D) - không nén
        if self.fuse is None:
            return embs[0]
        return self.fuse(embs, mask)

    def forward(self, data):
        drug = F.dropout(self.encode_drug(data), p=0.2, training=self.training)
        cell = self.encode_cell(data.target.view(-1).long())                 # cell branch fusion XONG trước
        h = torch.cat([drug, cell], dim=1)                                   # rồi mới ghép với drug
        h = self.dropout(self.relu(self.fc1(h)))
        h = self.dropout(self.relu(self.fc2(h)))
        out = torch.sigmoid(self.out(h))
        return out, drug