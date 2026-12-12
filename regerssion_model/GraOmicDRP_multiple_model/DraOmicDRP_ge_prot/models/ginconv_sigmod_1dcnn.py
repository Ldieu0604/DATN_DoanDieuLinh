import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Sequential, Linear, ReLU, Dropout
from torch_geometric.nn import GINConv, global_add_pool

# =================================================================
# LỚP CROSS-ATTENTION ĐỘC LẬP
# =================================================================
class GlobalFusionAttention(nn.Module):
    def __init__(self, drug_dim, cell_dim, hidden_dim):
        super(GlobalFusionAttention, self).__init__()
        # Định nghĩa các phép chiếu tuyến tính cho Query, Key, Value
        self.W_Q = nn.Linear(drug_dim, hidden_dim)  # Cho Drug (O_drug)
        self.W_K = nn.Linear(cell_dim, hidden_dim)  # Cho Cell Line (h_c)
        self.W_V = nn.Linear(cell_dim, hidden_dim)  # Cho Cell Line (h_c)
        
        self.scale = torch.sqrt(torch.FloatTensor([hidden_dim]))

    def forward(self, O_drug, h_c):
        # 1. Tạo Query từ đặc trưng thuốc
        query = self.W_Q(O_drug) # (batch, hidden_dim)
        
        # 2. Tạo Key và Value từ đặc trưng tế bào
        key = self.W_K(h_c)     # (batch, hidden_dim)
        value = self.W_V(h_c)   # (batch, hidden_dim)

        # 3. Tính toán trọng số tập trung (Attention Weights)
        # Sử dụng Sigmoid thay cho Softmax để tạo cơ chế Cổng (Gating Mechanism)
        attention_scores = torch.sum(query * key, dim=-1, keepdim=True) / self.scale.to(query.device)
        attention_weights = torch.sigmoid(attention_scores) 

        # 4. Dung hợp thông tin
        h_final = attention_weights * value
        
        return h_final

# =================================================================
# MÔ HÌNH CHÍNH
# =================================================================
class GINConvNet(torch.nn.Module):
    def __init__(self, n_output=1, num_features_xd=78, num_features_xf=32, output_dim=128, dropout=0.2):
        super(GINConvNet, self).__init__()

        self.n_output = n_output
        dim = 32
        self.relu = nn.ReLU()
        
        # -----------------------------------------------------------------
        # 2.1 MẠNG ATOMGNN & FRAGGNN
        # -----------------------------------------------------------------
        # Nhánh 1: AtomGNN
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

        # Nhánh 2: FragGNN
        self.frag_embedding = nn.Embedding(num_embeddings=3205, embedding_dim=num_features_xf)
        
        nn_f1 = Sequential(Linear(num_features_xf, dim), ReLU(), Linear(dim, dim))
        self.frag_conv1 = GINConv(nn_f1)
        self.frag_bn1 = torch.nn.BatchNorm1d(dim)

        nn_f2 = Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim))
        self.frag_conv2 = GINConv(nn_f2)
        self.frag_bn2 = torch.nn.BatchNorm1d(dim)

        nn_f3 = Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim))
        self.frag_conv3 = GINConv(nn_f3)
        self.frag_bn3 = torch.nn.BatchNorm1d(dim)

        nn_f4 = Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim))
        self.frag_conv4 = GINConv(nn_f4)
        self.frag_bn4 = torch.nn.BatchNorm1d(dim)

        nn_f5 = Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim))
        self.frag_conv5 = GINConv(nn_f5)
        self.frag_bn5 = torch.nn.BatchNorm1d(dim)

        self.fc1_xf = Linear(dim, output_dim)

        # Trọng số học alpha cho DrugFusion
        self.alpha = nn.Parameter(torch.tensor(0.5))

        # -----------------------------------------------------------------
        # 2.2 NHÁNH TẾ BÀO: 1D CNN CẤU TRÚC CHUẨN
        # -----------------------------------------------------------------
        self.conv_cell = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=8),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=8),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=8),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(21888, output_dim) 
        )

        # -----------------------------------------------------------------
        # 2.3 KHỞI TẠO MODULE CROSS-ATTENTION
        # -----------------------------------------------------------------
        self.cross_attention = GlobalFusionAttention(drug_dim=output_dim, cell_dim=output_dim, hidden_dim=output_dim)

        # -----------------------------------------------------------------
        # 2.4 PREDICTION HEAD
        # Nhận vector h_final có kích thước = output_dim (128)
        # -----------------------------------------------------------------
        self.MLPpred = Sequential(
            Linear(output_dim, 1024),
            ReLU(),
            Dropout(dropout),
            Linear(1024, 128),
            ReLU(),
            Dropout(dropout),
            Linear(128, n_output)
        )

    def forward(self, data):
        # --- [Nhánh 1: AtomGNN -> z_a] ---
        x, edge_index, batch = data.x, data.edge_index, data.node_batch
        x = F.relu(self.conv1(x, edge_index)); x = self.bn1(x)
        x = F.relu(self.conv2(x, edge_index)); x = self.bn2(x)
        x = F.relu(self.conv3(x, edge_index)); x = self.bn3(x)
        x = F.relu(self.conv4(x, edge_index)); x = self.bn4(x)
        x = F.relu(self.conv5(x, edge_index)); x = self.bn5(x)
        z_a = global_add_pool(x, batch) 
        z_a = F.relu(self.fc1_xd(z_a))

        # --- [Nhánh 2: FragGNN -> z_f] ---
        f_x, f_edge_index, f_batch = data.frag, data.frag_edge_index, data.frag_batch
        f_x = self.frag_embedding(f_x.squeeze(-1))
        f_x = F.relu(self.frag_conv1(f_x, f_edge_index)); f_x = self.frag_bn1(f_x)
        f_x = F.relu(self.frag_conv2(f_x, f_edge_index)); f_x = self.frag_bn2(f_x)
        f_x = F.relu(self.frag_conv3(f_x, f_edge_index)); f_x = self.frag_bn3(f_x)
        f_x = F.relu(self.frag_conv4(f_x, f_edge_index)); f_x = self.frag_bn4(f_x)
        f_x = F.relu(self.frag_conv5(f_x, f_edge_index)); f_x = self.frag_bn5(f_x)
        z_f = global_add_pool(f_x, f_batch) 
        z_f = F.relu(self.fc1_xf(z_f))

        # --- STAGE 1 FUSION: DrugFusion (Odrug) ---
        alpha_weight = torch.sigmoid(self.alpha)
        O_drug = alpha_weight * z_a + (1.0 - alpha_weight) * z_f

        # --- STAGE 2: CELL LINE (1D CNN) ---
        h_c = self.conv_cell(data.target.view(-1, 1, 735))
        
        # --- STAGE 3 FUSION: Cross-Attention ---
        h_final = self.cross_attention(O_drug, h_c)
        
        # --- PREDICTION HEAD ---
        out = self.MLPpred(h_final)
        
        return out, O_drug