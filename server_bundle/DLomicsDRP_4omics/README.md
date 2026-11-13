# DLomicsDRP – 4 omics (GE + MUT + METH + Protein) – bản chạy trên server

Gói này chứa toàn bộ code và dữ liệu để chạy các kịch bản của notebook `fg-graph-4omics.ipynb` ở chế độ chạy ngầm (`nohup`), và tự tách kết quả của từng kịch bản vào thư mục riêng.

## 0. Cấu trúc

```
DLomicsDRP_4omics/
├── code/
│   ├── preprocess.py        # tạo bảng tế bào 4 omics + đồ thị thuốc -> data/processed/
│   ├── training.py          # train 1 cấu hình, ghi mọi output vào --out_dir
│   ├── run_scenarios.py     # chạy tuần tự nhiều kịch bản (tự preprocess, tự bỏ qua run đã xong)
│   ├── collect_results.py   # gom kết quả -> results/summary_*.csv
│   ├── check_env.py         # kiểm tra thư viện, GPU, dữ liệu
│   ├── models/ginconv.py    # GINConvNet + 6 kiểu cell fusion
│   ├── utils_drp.py, mol_bpe.py, molecule.py, utils/, vocab.txt   # FragGNN tokenizer + dataset
├── data/                    # dữ liệu thô (+ data/processed/ sinh ra khi preprocess)
├── results/                 # kết quả từng kịch bản
├── logs/                    # log tổng của các lần nohup
├── start.sh                 # khởi chạy nohup
├── status.sh                # xem tiến độ
├── setup_env.sh, requirements.txt
```

## 1. Chuẩn bị (làm 1 lần)

> [!IMPORTANT]
> **`data/Hybrid_Proteomics.npy` KHÔNG có trong gói.** File này nằm trong Kaggle dataset `duysakura/hybrid-protein`. Hãy tải về rồi chép vào `data/`. Số hàng của nó phải bằng số hàng của `Cell_list.csv` (1.074).

```bash
# chép gói lên server, ví dụ:
scp -r DLomicsDRP_4omics user@server:~/
ssh user@server
cd ~/DLomicsDRP_4omics

# môi trường (chọn cu118 / cu121 / cu124 theo driver, xem nvidia-smi)
bash setup_env.sh cu121
conda activate dlomics

# kiểm tra: phải in READY
python code/check_env.py
```

## 2. Chạy ngầm

```bash
bash start.sh <missing> <kịch bản | nhóm> [gpu] [tham số thêm]
```

| Lệnh | Ý nghĩa |
|---|---|
| `bash start.sh drop G1,G2 0` | Baseline GraOmicDRP (764 cell) trên GPU 0 |
| `bash start.sh drop A 1` | Cả nhóm A (5 kiểu fusion) trên GPU 1 |
| `bash start.sh drop B 0` | Nhóm B (baseline omics) |
| `bash start.sh drop C 0 --best gate` | Leave-one-out với fusion tốt nhất |
| `bash start.sh drop A2 0 --seeds 0,1,2` | Thêm seed (nhóm D) |
| `bash start.sh zero G4 0` | Tái hiện `fg-graph.ipynb` (985 cell) |
| `python code/run_scenarios.py --list` | Xem toàn bộ kịch bản |

- Lần chạy đầu của mỗi chế độ `drop`/`zero` sẽ **tự chạy preprocess** (log tại `logs/preprocess_<missing>_mix.log`).
- Các run đã có file `DONE` sẽ được bỏ qua. Nếu server bị ngắt, chỉ cần chạy lại **đúng lệnh cũ** để chạy tiếp.
- Có nhiều GPU thì chạy song song, mỗi GPU một nhóm, ví dụ `bash start.sh drop A 0` và `bash start.sh drop B 1`. Preprocess có khoá nên hai tiến trình không chạy preprocess chồng lên nhau.
- Dữ liệu `drop` và `zero` lưu thành **file riêng**, kết quả cũng nằm ở **thư mục riêng**, nên không ghi đè nhau.

## 3. Theo dõi

```bash
bash status.sh                                              # tiến trình, GPU, epoch hiện tại
tail -f logs/<tag>.out                                      # log tổng
tail -f results/drop/mix/A2_gate/seed42/train.log           # log 1 run
```

## 4. Kết quả

```
results/<missing>/<split>/<scenario>/seed<seed>/
├── config.json            # toàn bộ tham số
├── train.log              # log huấn luyện
├── history.csv            # metric val/test theo từng epoch
├── best_model.pt          # trọng số tại epoch có val MSE thấp nhất
├── result.csv             # kết quả test tại epoch tốt nhất
├── loss.png, pearson.png
├── modality_weights.json  # (chỉ với fusion gate) mức đóng góp mỗi omics
└── DONE
results/<missing>/<split>/runs_status.csv   # trạng thái + thời gian từng run
```

Tổng hợp tất cả kết quả:
```bash
python code/collect_results.py
# -> results/summary_all_runs.csv, results/summary_mean_std.csv (mean ± std theo seed)
```

## 5. Kịch bản

| Nhóm | Kịch bản | Cấu hình |
|---|---|---|
| G | G1_graomic_3omics_nofrag | GE+MUT+METH, `concat_raw`, AtomGNN (giống GraOmicDRP gốc nhất) |
| | G2_graomic_3omics | GE+MUT+METH, `concat_raw`, + FragGNN |
| | G3_graomic_4omics | GE+MUT+METH+PROT, `concat_raw` |
| | G4_ge_prot_raw | GE+PROT, `concat_raw` (= concat của `fg-graph.ipynb`) |
| A | A1…A5 | 4 omics, `concat` / `gate` / `gated_residual` / `attention` / `hierarchical` |
| B | B1_ge_only, B2_ge_prot, B3_ge_mut_meth | baseline omics với `concat` |
| C | C1…C4 | bỏ lần lượt GE / MUT / METH / PROT, fusion = `--best` |

Mặc định: batch 128, lr 1e-4, 200 epoch, split seed 42, train seed 42. Có thể đổi bằng `--epochs`, `--batch`, `--lr`, `--seeds`.

## 6. Chế độ dữ liệu

| `--missing` | Cell giữ lại | Dùng khi |
|---|---|---|
| `drop` | 764 cell có đủ GE+MUT+METH+PROT | Thí nghiệm chính (mọi kịch bản cùng tập cell, cùng split) |
| `zero` | 985 cell có GE (+PROT), omics thiếu = 0 + mask | So với `fg-graph.ipynb` / thí nghiệm bổ sung |
