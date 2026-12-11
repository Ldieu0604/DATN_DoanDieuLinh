# Sơ đồ kiến trúc – `fg-graph-4omics.ipynb`

Code tương ứng: cell `%%writefile models/ginconv.py` trong [fg-graph-4omics.ipynb](file:///d:/Lab/DLomicsDRP/regerssion_model/GraOmicDRP_multiple_model/DraOmicDRP_ge_mut_meth/fg-graph-4omics.ipynb).

---

## 1. Khung tổng thể

```mermaid
flowchart LR
    subgraph DRUG["Drug branch"]
        S["SMILES"] --> A["AtomGNN"]
        S --> F["FragGNN"]
        A --> MIX["Trộn có trọng số alpha"]
        F --> MIX
    end

    subgraph CELL["Cell branch"]
        GE["GE 17737"] --> EGE["CNN"]
        MUT["MUT 735"] --> EMUT["CNN"]
        METH["METH 377"] --> EMETH["CNN"]
        PROT["PROT"] --> EPROT["MLP"]
        EGE --> FUSE["CELL FUSION"]
        EMUT --> FUSE
        EMETH --> FUSE
        EPROT --> FUSE
    end

    MIX -->|"drug 128"| CAT["Concat drug và cell"]
    FUSE -->|"cell"| CAT
    CAT --> FC1["FC 1024"] --> FC2["FC 128"] --> OUT["Sigmoid: IC50"]
```

**Nguyên tắc:** cell branch fusion **xong** các omics thành một vector, **sau đó** mới ghép với drug. Phần drug branch và prediction head giữ nguyên giữa mọi kịch bản; chỉ khối **CELL FUSION** (và tập omics) thay đổi.

---

## 2. Drug branch

```mermaid
flowchart TB
    S["SMILES"] -->|RDKit| AG["Đồ thị nguyên tử, 78 đặc trưng/node"]
    S -->|"BPE tokenizer"| FG["Đồ thị mảnh, ID trong vocab 3205"]

    AG --> GA["5 x GIN 32 + BN"] --> PA["add pool"] --> ZA["FC 32 -> 128 + ReLU = z_a"]
    FG --> EMB["Embedding 32"] --> GF["5 x GIN 32 + BN"] --> PF["add pool"] --> ZF["FC 32 -> 128 + ReLU = z_f"]

    ZA --> D["drug = a * z_a + (1 - a) * z_f, với a = sigmoid(alpha)"]
    ZF --> D
    D --> DR["Dropout 0.2 -> drug 128"]
```

Với `--no_frag`: chỉ dùng `drug = z_a`, giống GraphDRP / GraOmicDRP gốc (kịch bản **G1**).

---

## 3. Encoder từng omics và mask

```mermaid
flowchart LR
    subgraph CNN["CNN encoder: GE, MUT, METH"]
        X1["vector L"] --> C1["Conv1d 1->32 k8, ReLU, Pool3"] --> C2["Conv1d 32->64 k8, ReLU, Pool3"] --> C3["Conv1d 64->128 k8, ReLU, Pool3"] --> FL["Flatten -> Linear -> 128"]
    end
    subgraph MLP["MLP encoder: PROT"]
        X2["vector 214"] --> M1["Linear 256, BN, ReLU, Dropout"] --> M2["Linear -> 128"]
    end
    FL --> MK["nhân với mask"]
    M2 --> MK
    MK --> E["e_k, 128 chiều"]
```

- `mask[k] = 0` khi cell **thiếu** omics k, khi đó `e_k = 0`. Trường hợp này chỉ xảy ra với `--missing zero`; ở chế độ `drop`, mask luôn bằng 1.
- `--ge_encoder mlp` / `--mut_encoder mlp` / `--meth_encoder mlp` thay CNN bằng MLP.

---

## 4. Sáu kiểu cell fusion

Ký hiệu: $e_{ge}, e_{mut}, e_{meth}, e_{prot} \in \mathbb{R}^{128}$, K là số omics dùng.

### 4.1 `concat_raw` – baseline GraOmicDRP (late fusion phẳng)
```mermaid
flowchart LR
    G["e_ge"] --> C["Concat, 128 x K"]
    M["e_mut"] --> C
    T["e_meth"] --> C
    P["e_prot"] --> C
    D["drug 128"] --> H["Concat drug và cell"]
    C --> H
    H --> F["FC 1024, đầu vào 128 x (1+K)"]
```
- **Không có tham số fusion.** Các omics chỉ "gặp nhau" ở FC1, cùng lúc với drug.
- FC1 nhận 512 chiều với 3 omics, 640 chiều với 4 omics, 384 chiều với GE+PROT.

### 4.2 `concat` – concat có nén
```mermaid
flowchart LR
    G["e_ge"] --> C["Concat, 128 x K"]
    M["e_mut"] --> C
    T["e_meth"] --> C
    P["e_prot"] --> C
    C --> L["Linear 128K -> 128, ReLU, Dropout 0.2"] --> CELL["cell 128"]
```
$$\text{cell} = \text{Dropout}\big(\text{ReLU}(W[e_{ge}; e_{mut}; e_{meth}; e_{prot}])\big)$$
Các omics trộn với nhau qua một tầng **trước** khi gặp drug.

### 4.3 `gate` – trọng số cho từng omics (diễn giải được)
```mermaid
flowchart LR
    G["e_ge"] --> SC["score_k = w · tanh(W e_k)"]
    M["e_mut"] --> SC
    T["e_meth"] --> SC
    P["e_prot"] --> SC
    SC --> SM["softmax theo K omics -> a_k"]
    SM --> WS["cell = tổng a_k * e_k"]
    G --> WS
    M --> WS
    T --> WS
    P --> WS
```
$$a_k = \frac{\exp(s_k)}{\sum_j \exp(s_j)},\qquad \text{cell} = \sum_k a_k\, e_k$$
- Mỗi cell line có bộ trọng số riêng. Cuối mỗi lần train, chương trình in `Modality weights` (trung bình $a_k$ trên tập test).
- Omics bị thiếu có $s_k = -\infty$, nên $a_k = 0$.

### 4.4 `gated_residual` – GE là trục chính
```mermaid
flowchart LR
    G["e_ge (anchor)"] --> SUM["Cộng"]
    G --> G1["g_mut = sigmoid(W[e_ge; e_mut])"]
    G --> G2["g_meth = sigmoid(W[e_ge; e_meth])"]
    G --> G3["g_prot = sigmoid(W[e_ge; e_prot])"]
    M["e_mut"] --> G1
    T["e_meth"] --> G2
    P["e_prot"] --> G3
    G1 -->|"g_mut * e_mut"| SUM
    G2 -->|"g_meth * e_meth"| SUM
    G3 -->|"g_prot * e_prot"| SUM
    SUM --> LN["LayerNorm -> cell 128"]
```
$$\text{cell} = \text{LN}\Big(e_{ge} + \sum_{k \neq ge} g_k \odot e_k\Big),\quad g_k = \sigma\big(W_k[e_{ge}; e_k]\big)$$
- Bias của cổng được khởi tạo bằng −2, nên lúc đầu $g \approx 0{,}12$ và mô hình **gần như chỉ dùng GE**.
- Các omics khác chỉ được **cộng thêm** khi chúng thực sự giúp ích.

### 4.5 `attention` – Transformer trên các token omics
```mermaid
flowchart LR
    CLS["token CELL"] --> TR["Transformer encoder: 2 lớp, 4 heads"]
    G["e_ge + emb_ge"] --> TR
    M["e_mut + emb_mut"] --> TR
    T["e_meth + emb_meth"] --> TR
    P["e_prot + emb_prot"] --> TR
    TR --> O["Lấy output tại token CELL"] --> LN["LayerNorm -> cell 128"]
```
- Mỗi omics là một token, cộng thêm *modality embedding* để mô hình biết token đó là omics nào.
- Self-attention cho các omics **tương tác từng cặp**. Token [CELL] tổng hợp kết quả, tương tự token [CLS] của BERT.
- Omics bị thiếu được đánh dấu bằng `key_padding_mask`, nên các token khác không chú ý tới nó.
- Đây là kiểu fusion nhiều tham số nhất, nên dễ overfit vì chỉ có 764 cell.

### 4.6 `hierarchical` – 3 omics trước, protein sau
```mermaid
flowchart LR
    G["e_ge"] --> C["Tầng 1: concat -> Linear -> h"]
    M["e_mut"] --> C
    T["e_meth"] --> C
    C --> SUM["Cộng"]
    C --> GT["g = sigmoid(W[h; e_prot])"]
    P["e_prot"] --> GT
    GT -->|"g * e_prot"| SUM
    SUM --> LN["Tầng 2: LayerNorm -> cell 128"]
```
$$h = \text{ReLU}(W[e_{ge}; e_{mut}; e_{meth}]),\qquad \text{cell} = \text{LN}(h + g \odot e_{prot})$$
- Kiểu fusion này mô phỏng đúng câu hỏi nghiên cứu: **protein bổ sung được gì cho bộ 3 omics truyền thống?**
- Yêu cầu bắt buộc phải có `prot` cùng ít nhất một omics khác.

### Tóm tắt các kiểu fusion
| Fusion | Omics tương tác ở đâu | Có trọng số riêng cho mỗi cell? | Tham số fusion | Ưu tiên GE? |
|---|---|---|---|---|
| `concat_raw` | ở FC1 (cùng drug) | không | 0 | không |
| `concat` | tầng Linear trong cell branch | không | ít | không |
| `gate` | softmax giữa các omics | **có, in ra được** | rất ít | không |
| `gated_residual` | cổng theo GE | có (theo từng chiều) | vừa | **có** |
| `attention` | self-attention từng cặp | có (ngầm) | nhiều nhất | không |
| `hierarchical` | 2 tầng: 3 omics → protein | có (cho protein) | vừa | không |

---

## 5. Bản đồ các kịch bản

```mermaid
flowchart TB
    PRE["preprocess --missing drop: 764 cell, cùng split"] --> G
    PRE --> B
    PRE --> A
    PRE --> C
    PRE --> D

    subgraph G["G: Baseline GraOmicDRP (concat_raw)"]
        G1["G1: GE+MUT+METH, no_frag"]
        G2["G2: GE+MUT+METH, có FragGNN"]
        G3["G3: 4 omics"]
        G4["G4: GE+PROT"]
    end
    subgraph B["B: Baseline omics (concat)"]
        B1["B1: GE"]
        B2["B2: GE+PROT"]
        B3["B3: GE+MUT+METH"]
    end
    subgraph A["A: So sánh fusion, 4 omics"]
        A1["A1 concat"]
        A2["A2 gate"]
        A3["A3 gated_residual"]
        A4["A4 attention"]
        A5["A5 hierarchical"]
    end
    subgraph C["C: Leave-one-out với BEST"]
        C1["bỏ GE"]
        C2["bỏ MUT"]
        C3["bỏ METH"]
        C4["bỏ PROT"]
    end
    subgraph D["D: BEST x 3 seed"]
        D1["seed 0, 1, 2"]
    end
```

| So sánh | Câu hỏi được trả lời |
|---|---|
| G2 vs G1 | FragGNN giúp được bao nhiêu? |
| G3 vs G2 | Thêm protein vào GraOmicDRP (late fusion phẳng) có lợi không? |
| A\* vs G3 | Fusion trong cell branch có tốt hơn late fusion phẳng không? |
| A1 … A5 | Kiểu fusion nào tốt nhất? |
| B3 vs A\* | Protein đóng góp gì khi đã có 3 omics? |
| G4 vs B2 | Tầng nén của `concat` ảnh hưởng thế nào (cùng dữ liệu, cùng omics)? |
| C1 … C4 | Omics nào quan trọng nhất (kết quả giảm nhiều nhất khi bị bỏ)? |
| D | Kết quả có ổn định qua các seed không (mean ± std)? |
