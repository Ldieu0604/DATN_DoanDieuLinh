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
    # MoGCN-style (handled specially in GINConvNet, not via this dict):
    'mogcn_ae': None,     # MMAE encoder + weighted-sum latent, NO GCN
    'mogcn': None,        # MMAE encoder + weighted-sum latent + CellGraphGCN
}




# =====================================================================
# 3b. MoGCN CELL BRANCH — giống hệt bài báo gốc Li et al. 2022
#
#  Giai đoạn AE:
#    - Mỗi omics: Linear(F_i, latent_dim) -> BatchNorm1d -> Sigmoid  [encoder_i]
#    - Latent: z = softmax(w) · [z_1, z_2, ..., z_K]  (weighted sum, weights learned)
#    - Decoder: Linear(latent_dim, F_i)                              [decoder_i]
#    - Reconstruction loss: Σ_i w_i · MSE(decoder_i(z), x_i)
#      (trả về qua get_reconstruction_loss(), tích hợp vào training)
#
#  Giai đoạn GCN (tùy chọn, khi cell_fusion='mogcn'):
#    - Dùng CellGraphGCN phía trên trên latent vectors toàn bộ cells
#    - Adj matrix từ SNF (precomputed, giống Phương án B)
#
#  Điểm khác biệt so với CNN/MLP encoder cũ:
#    - Encoder 1 layer (không sâu) — đủ để học shared latent space
#    - Weighted sum thay vì concat/gate/attention — y hệt MoGCN
#    - Có decoder → có reconstruction loss để ổn định latent space
# =====================================================================
class MoGCNCellBranch(nn.Module):
    """Multi-Modal AE cell branch theo kiến trúc MoGCN gốc.

    Parameters
    ----------
    dims_per_omics : dict  omics_name -> feature_dim   (e.g. {'ge': 17737, 'prot': 426})
    latent_dim     : int   kích thước latent chung (default 128)
    omics_order    : list  thứ tự omics (giữ nhất quán với mask)
    dropout        : float dropout trong encoder
    """
    def __init__(self, dims_per_omics: dict, latent_dim: int = 128,
                 omics_order: list = None, dropout: float = 0.1):
        super().__init__()
        self.omics_order = omics_order or list(dims_per_omics.keys())
        self.latent_dim  = latent_dim
        K = len(self.omics_order)

        # Encoder mỗi omics: Linear -> BN -> Sigmoid  (giống MMAE gốc)
        self.encoders = nn.ModuleDict()
        self.decoders = nn.ModuleDict()
        for o in self.omics_order:
            F = dims_per_omics[o]
            self.encoders[o] = nn.Sequential(
                nn.Linear(F, latent_dim),
                nn.BatchNorm1d(latent_dim),
                nn.Sigmoid()
            )
            self.decoders[o] = nn.Linear(latent_dim, F)

        # Trọng số học được cho weighted sum (giống a,b,c trong MoGCN nhưng học tự động)
        # Dùng softmax để đảm bảo tổng = 1 và dương
        self.raw_weights = nn.Parameter(torch.zeros(K))   # softmax(0,...,0) = uniform ban đầu

        # Khởi tạo weights theo MoGCN gốc (đây chỉ là raw params trước softmax)
        nn.init.uniform_(self.raw_weights, -0.1, 0.1)

        self._last_latents = None     # cache: list of (B, latent_dim) per omics

    @property
    def omics_weights(self):
        """Softmax-normalised weights cho từng omics — sum to 1."""
        return torch.softmax(self.raw_weights, dim=0)

    def forward(self, omics_tensors: list, mask: torch.Tensor):
        """
        Parameters
        ----------
        omics_tensors : list of (B, F_i)   — raw omics features, zero-filled khi thiếu
        mask          : (B, K) bool tensor — True = cell có omics này

        Returns
        -------
        z : (B, latent_dim)   — fused latent vector
        """
        w = self.omics_weights                                  # (K,)
        latents = []
        for i, (o, x) in enumerate(zip(self.omics_order, omics_tensors)):
            z_i = self.encoders[o](x)                           # (B, latent_dim)
            # Zero-out latent cho cells thiếu omics này
            z_i = z_i * mask[:, i:i+1].float()
            latents.append(z_i)

        self._last_latents = latents                            # lưu để decode

        # Weighted sum: z = Σ_i w_i * z_i
        # Khi cell thiếu omics i: z_i = 0, trọng số vẫn w_i nhưng đóng góp = 0
        # → renormalise theo mask để tránh thiên lệch
        z_stack = torch.stack(latents, dim=1)                   # (B, K, latent_dim)
        m = mask.float().unsqueeze(-1)                          # (B, K, 1)
        w_exp = w.view(1, -1, 1) * m                           # (B, K, 1) zeros where missing
        w_norm = w_exp / (w_exp.sum(dim=1, keepdim=True) + 1e-8)  # renormalise per cell
        z = (w_norm * z_stack).sum(dim=1)                       # (B, latent_dim)
        return z

    def get_reconstruction_loss(self, omics_tensors: list, mask: torch.Tensor,
                                 z: torch.Tensor) -> torch.Tensor:
        """Reconstruction loss: Σ_i w_i · MSE(decoder_i(z), x_i) — only on cells that HAVE omics_i.

        Call AFTER forward() so self._last_latents is populated.
        z is the fused latent (B, latent_dim).
        """
        w = self.omics_weights
        loss_fn = nn.MSELoss(reduction='none')
        total_loss = torch.tensor(0.0, device=z.device)
        for i, (o, x) in enumerate(zip(self.omics_order, omics_tensors)):
            has_omic = mask[:, i]                               # (B,) bool
            if not has_omic.any():
                continue
            x_hat = self.decoders[o](z[has_omic])              # (B_i, F_i)
            x_gt  = x[has_omic]                                # (B_i, F_i)
            recon = loss_fn(x_hat, x_gt).mean()                 # scalar MSE
            total_loss = total_loss + w[i] * recon
        return total_loss

# =====================================================================
# 4. CELL-CELL GRAPH GCN (MoGCN-inspired post-fusion refinement)
#    Input : cell embeddings (N_cells, D) + adj (N_cells, N_cells) sparse
#    Output: refined cell embeddings (N_cells, D) — same shape
#    Usage : OPTIONAL module; enabled via --cell_gcn in training.py
# =====================================================================
class CellGraphConv(nn.Module):
    """Single GCN layer: H_out = σ(A_norm @ H @ W + b).
    A_norm is D^{-1} A (row-normalized, stored as sparse COO tensor).
    """
    def __init__(self, in_dim: int, out_dim: int, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_dim, out_dim))
        self.bias = nn.Parameter(torch.FloatTensor(out_dim)) if bias else None
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: (N, in_dim), adj: sparse (N, N)
        if adj.device != x.device:
            adj = adj.to(x.device)
        support = x @ self.weight          # (N, out_dim)
        out = torch.sparse.mm(adj, support)  # (N, out_dim) — differentiable wrt support & x
        if self.bias is not None:
            out = out + self.bias
        return out


class CellGraphGCN(nn.Module):
    """2-layer GCN that refines a cell embedding matrix using a precomputed cell-cell adjacency.

    Call signature:
        gcn(cell_embs, adj)  ->  refined_embs
    where
        cell_embs : (N_cells, D) float tensor  — full cell lookup table
        adj       : (N_cells, N_cells) sparse float COO tensor (D^{-1}·A, row-normalised)

    Returns the same shape (N_cells, D) so the downstream lookup (by cell index) is unchanged.

    Parameters
    ----------
    dim       : feature dimension (input and output)
    hidden    : hidden-layer width (default = dim)
    dropout   : dropout on hidden layer
    """
    def __init__(self, dim: int, hidden: int = 0, dropout: float = 0.1):
        super().__init__()
        h = hidden if hidden > 0 else dim
        self.gc1 = CellGraphConv(dim, h)
        self.gc2 = CellGraphConv(h, dim)
        self.dp  = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, cell_embs: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        x = F.elu(self.gc1(cell_embs, adj))
        x = self.dp(x)
        x = self.gc2(x, adj)
        return self.norm(cell_embs + x)   # residual connection


# =====================================================================
# 4. CONTRASTIVE LOSS
# =====================================================================
class RankNContrastLoss(nn.Module):
    def __init__(self, temperature=0.2, drug_weight_alpha=3.0):
        super().__init__()
        self.temperature = temperature
        self.drug_weight_alpha = drug_weight_alpha

    def forward(self, features, labels, weights_ref=None):
        B = features.size(0)
        if B <= 1:
            return torch.tensor(0.0, device=features.device)

        labels = labels.view(-1, 1)
        features = F.normalize(features, dim=1)
        sim_matrix = -torch.cdist(features, features, p=2) / self.temperature
        label_diff = torch.abs(labels - labels.T)

        mask = ~torch.eye(B, dtype=torch.bool, device=features.device)
        sim_matrix = sim_matrix[mask].view(B, B - 1)
        label_diff = label_diff[mask].view(B, B - 1)

        is_further = (label_diff.unsqueeze(1) >= label_diff.unsqueeze(2))
        logits = sim_matrix.unsqueeze(1).expand(-1, B - 1, -1)
        logits = logits.masked_fill(~is_further, float('-inf'))

        log_denom = torch.logsumexp(logits, dim=2)
        loss = -(sim_matrix - log_denom)

        if weights_ref is not None and self.drug_weight_alpha > 0:
            ref_norm = F.normalize(weights_ref.detach(), dim=1)
            ref_sim = torch.matmul(ref_norm, ref_norm.T)[mask].view(B, B - 1)
            pair_w = 1.0 + self.drug_weight_alpha * ref_sim.clamp(min=0.0)
            pair_w = pair_w / (pair_w.mean() + 1e-8)
            loss = loss * pair_w

        return loss.mean()


# =====================================================================
# 5. MÔ HÌNH CHÍNH
# =====================================================================
class GINConvNet(torch.nn.Module):
    """
    omics       : tập con của ('ge','mut','meth','prot'), thứ tự luôn theo OMICS_ORDER
    cell_fusion : 'concat_raw' (late fusion phẳng như GraOmicDRP: [drug; e_1; ...; e_K] -> FC1)
                  'concat' | 'gate' | 'gated_residual' | 'attention' | 'hierarchical'
                  (các kiểu này fusion K omics -> D chiều trong cell branch trước)
    *_encoder   : 'cnn' | 'mlp' cho GE / MUT / METH (protein luôn MLP)
    use_frag    : True = AtomGNN + FragGNN ; False = chỉ AtomGNN (giống GraphDRP gốc)
    cell_gcn    : True = thêm CellGraphGCN post-fusion (MoGCN-inspired); cần cell_adj_path
    cell_adj_path: đường dẫn tới SNF adjacency matrix (.pt) được tính bởi preprocess.py
    Cell branch (fusion K omics -> D) được tính XONG rồi mới ghép với drug branch: [drug; cell] -> head.
    """
    def __init__(self, n_output=1, num_features_xd=78, num_features_xf=32,
                 cell_features_path="data/cell_features_4omics.pt", output_dim=128, dropout=0.2,
                 omics=OMICS_ORDER, cell_fusion='concat',
                 ge_encoder='cnn', mut_encoder='cnn', meth_encoder='cnn', use_frag=True,
                 cell_gcn=False, cell_adj_path=""):
        super(GINConvNet, self).__init__()
        omics = tuple(o for o in OMICS_ORDER if o in omics)
        assert len(omics) >= 1, "Cần ít nhất 1 omics"
        assert cell_fusion in CELL_FUSIONS, cell_fusion
        if cell_fusion in ('mogcn_ae', 'mogcn'):
            assert len(omics) >= 2, "MoGCN cell branch cần ít nhất 2 omics"
        if cell_fusion == 'mogcn':
            cell_gcn = True
        elif cell_fusion == 'mogcn_ae':
            cell_gcn = False
        if cell_fusion == 'hierarchical':
            assert omics[-1] == 'prot' and len(omics) >= 2, "hierarchical cần 'prot' + ít nhất 1 omics khác"
        if len(omics) == 1:
            cell_fusion = 'none'
        self.omics, self.cell_fusion, self.use_frag = omics, cell_fusion, use_frag
        self.cell_gcn_enabled = cell_gcn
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
        self.mogcn_mode = cell_fusion in ('mogcn_ae', 'mogcn')
        if self.mogcn_mode:
            # === MoGCN cell branch: Linear AE encoder, weighted-sum latent ===
            dims_per_omics = {o: dims[o] for o in omics}
            self.mogcn_branch = MoGCNCellBranch(
                dims_per_omics=dims_per_omics,
                latent_dim=output_dim,
                omics_order=list(omics),
                dropout=dropout
            )
            self.encoders = None   # không dùng CNN/MLP encoder cũ
            self.fuse = None
            cell_dim = output_dim
            print(f"=> MoGCN cell branch: latent_dim={output_dim}, omics={omics}")
        else:
            # === Standard CNN/MLP encoder + fusion strategy ===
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
            self.mogcn_branch = None

        # ---------------- CellGraphGCN (MoGCN-inspired, optional) ----------------
        self.cell_gcn_enabled = cell_gcn
        self._raw_cell_cache = None      # (N_cells, cell_dim) detached cache cho non-batch cells khi train
        self._eval_cell_cache = None     # (N_cells, cell_dim) cache sau GCN khi eval/test
        self._eval_weights_cache = None  # (N_cells, K) gate weights cache khi eval/test
        self._last_batch_weights = None  # (B, K) weights cho batch hiện tại
        self._last_batch_mogcn = None    # tuple (u_idx, z_u) để get_reconstruction_loss không encode lại 2 lần
        if cell_gcn:
            if not cell_adj_path or not os.path.exists(cell_adj_path):
                raise FileNotFoundError(
                    f"--cell_gcn requires cell adjacency matrix at '{cell_adj_path}'. "
                    "Run preprocess.py with --build_snf first."
                )
            adj_data = torch.load(cell_adj_path, map_location='cpu', weights_only=False)
            if 'cell_ids' in blob and 'cell_ids' in adj_data:
                assert blob['cell_ids'] == adj_data['cell_ids'], \
                    "cell_ids trong cell_features và cell_snf_adj không khớp (kiểm tra lại --missing drop/zero)!"
            adj_sparse = adj_data['adj'].coalesce()   # sparse COO float (N_cells, N_cells)
            self.register_buffer('cell_adj', adj_sparse)
            self.cell_graph_gcn = CellGraphGCN(dim=cell_dim, dropout=0.1)
            print(f"=> CellGraphGCN enabled | adj {tuple(adj_sparse.shape)} | "
                  f"nnz={adj_sparse._nnz()}")
        else:
            self.cell_graph_gcn = None
            self.register_buffer('cell_adj', None)

        # ---------------- Prediction head: [drug; cell] -> IC50 (giống GraphDRP gốc) ----------------
        self.fc1 = nn.Linear(output_dim + cell_dim, 1024)
        self.proj_cl = nn.Sequential(
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )
        self.fc2 = nn.Linear(1024, 128)
        self.out = nn.Linear(128, n_output)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    @property
    def last_modality_weights(self):
        if self._last_batch_weights is not None:
            return self._last_batch_weights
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

    @torch.no_grad()
    def _compute_all_raw_chunked(self, chunk_size=128):
        """Tính pre-GCN embedding cho toàn bộ N cell theo từng chunk nhỏ (no_grad + eval) để giữ nhẹ VRAM."""
        was_training = self.training
        self.eval()
        try:
            device = self.all_cell_features.device
            N = self.all_cell_features.shape[0]
            chunks, w_chunks = [], []
            for start in range(0, N, chunk_size):
                c_idx = torch.arange(start, min(start + chunk_size, N), device=device)
                chunks.append(self._encode_raw(c_idx))
                if self.mogcn_mode:
                    w_chunks.append(self.mogcn_branch.omics_weights.detach().unsqueeze(0).expand(len(c_idx), -1))
                elif getattr(self.fuse, 'last_weights', None) is not None:
                    w_chunks.append(self.fuse.last_weights.detach())
            raw_all = torch.cat(chunks, dim=0)
            w_all = torch.cat(w_chunks, dim=0) if len(w_chunks) == len(chunks) else None
            return raw_all, w_all
        finally:
            self.train(was_training)

    @torch.no_grad()
    def refresh_raw_cell_cache(self, chunk_size=128):
        """Khởi tạo/cập nhật bảng cache raw embedding (trước GCN) cho toàn bộ N cell trước mỗi epoch train."""
        if not self.cell_gcn_enabled:
            return
        raw_all, _ = self._compute_all_raw_chunked(chunk_size=chunk_size)
        self._raw_cell_cache = raw_all.detach()

    # Giữ alias cũ phòng script ngoài gọi
    refresh_cell_cache = refresh_raw_cell_cache

    @torch.no_grad()
    def refresh_eval_cache(self, chunk_size=128):
        """Cache toàn bộ cell embedding (và modality weights nếu có) 1 lần trước val/test loader."""
        if not self.cell_gcn_enabled and not self.mogcn_mode:
            return
        was_training = self.training
        self.eval()
        try:
            raw_all, w_all = self._compute_all_raw_chunked(chunk_size=chunk_size)
            if self.cell_gcn_enabled:
                adj = self.cell_adj.to(raw_all.device)
                self._eval_cell_cache = self.cell_graph_gcn(raw_all, adj).detach()
            else:
                self._eval_cell_cache = raw_all.detach()
            self._eval_weights_cache = w_all.detach() if w_all is not None else None
        finally:
            self.train(was_training)

    def clear_eval_cache(self):
        self._eval_cell_cache = None
        self._eval_weights_cache = None
        self._last_batch_weights = None

    def _encode_raw(self, idx: torch.Tensor) -> torch.Tensor:
        """Encode omics features -> fused embedding WITHOUT GCN for idx."""
        cell = self.all_cell_features[idx]
        mask = self.all_cell_mask[idx][:, self.mask_cols]              # (B, K)

        # Tránh crash BatchNorm1d khi edge-case batch chỉ có 1 unique cell lúc train
        bn_eval_restores = []
        if self.training and idx.numel() == 1:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm1d) and m.training:
                    m.eval()
                    bn_eval_restores.append(m)
        try:
            if self.mogcn_mode:
                omics_tensors = []
                for o in self.omics:
                    s, e = self.slices[o]
                    omics_tensors.append(cell[:, s:e])
                return self.mogcn_branch(omics_tensors, mask)
            embs = []
            for k, o in enumerate(self.omics):
                s, e = self.slices[o]
                embs.append(self.encoders[o](cell[:, s:e]) * mask[:, k:k + 1].float())
            if self.cell_fusion == 'concat_raw':
                return torch.cat(embs, dim=1)
            if self.fuse is None:
                return embs[0]
            return self.fuse(embs, mask)
        finally:
            for m in bn_eval_restores:
                m.train(True)

    def encode_cell(self, idx):
        """Return cell embedding cho một batch cell indices.

        - Standard (không GCN, không MoGCN): _encode_raw(idx) như cũ.
        - MoGCN AE (không GCN): deduplicate unique cell indices để không chạy encoder lặp.
        - CellGraphGCN (F1-F4, M2, M4):
            * Khi train: chạy encoder/fusion CÓ GRADIENT chỉ trên u_idx (<= batch_size),
              ghép vào _raw_cell_cache (của các cell ngoài batch) bằng index_copy (out-of-place),
              rồi chạy CellGraphGCN CÓ GRADIENT trên toàn đồ thị (N x D rất nhẹ, <5 MB VRAM).
              Cả encoder/fusion lẫn CellGraphGCN đều nhận đầy đủ gradient từ DRP loss.
            * Khi eval: dùng _eval_cell_cache đã tính sẵn 1 lần để tốc độ val/test nhanh.
        """
        if not self.cell_gcn_enabled:
            if not self.mogcn_mode:
                self._last_batch_weights = None
                return self._encode_raw(idx)
            u_idx, inv = torch.unique(idx, return_inverse=True)
            if not self.training and self._eval_cell_cache is not None:
                self._last_batch_weights = (
                    self._eval_weights_cache[idx] if self._eval_weights_cache is not None else None
                )
                return self._eval_cell_cache[idx]
            z_u = self._encode_raw(u_idx)
            if self.training:
                self._last_batch_mogcn = (u_idx, z_u)
            self._last_batch_weights = (
                self.mogcn_branch.omics_weights.detach().unsqueeze(0).expand(idx.size(0), -1)
            )
            return z_u[inv]

        # --- GCN path (Group F và M2/M4) ---
        if not self.training:
            if self._eval_cell_cache is None:
                self.refresh_eval_cache()
            self._last_batch_weights = (
                self._eval_weights_cache[idx] if self._eval_weights_cache is not None else None
            )
            return self._eval_cell_cache[idx]

        # Training: hybrid full-gradient forward
        if self._raw_cell_cache is None or self._raw_cell_cache.device != self.all_cell_features.device:
            self.refresh_raw_cell_cache()

        u_idx, inv = torch.unique(idx, return_inverse=True)
        batch_raw = self._encode_raw(u_idx)                 # (U, cell_dim) — CÓ GRADIENT
        if self.mogcn_mode:
            self._last_batch_mogcn = (u_idx, batch_raw)
            self._last_batch_weights = (
                self.mogcn_branch.omics_weights.detach().unsqueeze(0).expand(idx.size(0), -1)
            )
        elif getattr(self.fuse, 'last_weights', None) is not None:
            self._last_batch_weights = self.fuse.last_weights.detach()[inv]
        else:
            self._last_batch_weights = None

        # Ghép differentiable batch_raw vào bảng raw embeddings toàn đồ thị
        raw_all = self._raw_cell_cache.detach().index_copy(0, u_idx, batch_raw)
        # Cập nhật cache out-of-place để các batch sau có embedding mới nhất của các cell vừa đi qua
        self._raw_cell_cache = raw_all.detach()

        adj = self.cell_adj.to(raw_all.device)
        refined = self.cell_graph_gcn(raw_all, adj)         # (N, cell_dim) — CÓ GRADIENT
        return refined[idx]

    def get_reconstruction_loss(self, idx: torch.Tensor) -> torch.Tensor:
        """Tính reconstruction loss của MMAE trên unique cells trong batch.
        Chỉ có ý nghĩa khi mogcn_mode=True. Trả về 0 nếu không phải mogcn mode.
        Nếu encode_cell() vừa tính z_u trong batch thì tái sử dụng luôn (không chạy encoder 2 lần).
        """
        if not self.mogcn_mode:
            return torch.tensor(0.0, device=self.all_cell_features.device)
        cached = self._last_batch_mogcn
        self._last_batch_mogcn = None
        if cached is not None:
            u_idx, z_u = cached
        else:
            u_idx = torch.unique(idx.long())
            z_u = self._encode_raw(u_idx)
        cell = self.all_cell_features[u_idx]
        mask = self.all_cell_mask[u_idx][:, self.mask_cols]
        omics_tensors = [cell[:, self.slices[o][0]:self.slices[o][1]] for o in self.omics]
        return self.mogcn_branch.get_reconstruction_loss(omics_tensors, mask, z_u)

    def forward(self, data):
        drug_clean = self.encode_drug(data)
        cell = self.encode_cell(data.target.view(-1).long())                 # cell branch fusion XONG trước

        drug = F.dropout(drug_clean, p=0.2, training=self.training)
        h_feat = self.relu(self.fc1(torch.cat([drug, cell], dim=1)))         # rồi mới ghép với drug
        h = self.dropout(h_feat)
        h = self.dropout(self.relu(self.fc2(h)))
        out = torch.sigmoid(self.out(h))

        h_cl = self.relu(self.fc1(torch.cat([drug_clean, cell], dim=1)))
        z_cl = self.proj_cl(h_cl)
        return out, drug_clean, z_cl
