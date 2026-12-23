# Deep Leakage from Gradients (DLG) — Thực nghiệm NeurIPS 2019 & Phần mở rộng

Mã nguồn chạy lại 3 thực nghiệm cốt lõi của bài báo **Zhu, L., Liu, Z., & Han, S. (2019), *Deep Leakage from Gradients* (NeurIPS 2019)** và phần mở rộng phòng thủ bảo vệ ảnh trước khi gửi gradient $\nabla W$.

- **Học phần:** Chuyên đề Chính sách và Quản trị An ninh mạng (CTC003) — Đề tài 17
- **Đơn vị:** Trường Công nghệ Thông tin & Truyền thông — Đại học Cần Thơ
- **Nhóm thực hiện:**
  1. Nguyễn Duy Khang (M5125015)
  2. Nguyễn Trương Ngọc Thảo Loan (M5125016)
  3. Nguyễn Thị Anh Thư (M5125025)

## 1. Cấu trúc thư mục

| Tập tin | Chức năng |
|---|---|
| `dlg_core.py` | Thư viện lõi: kiến trúc ResNet-20/ResNet-56 (Sigmoid), nạp dữ liệu, thuật toán DLG (L-BFGS), các cơ chế phòng thủ và chỉ số đánh giá (MSE, PSNR, SSIM, Cosine Similarity). |
| `exp1_claim1.py` | **Claim 1 (Mục 4.1, Hình 3, 4 & 5):** Khôi phục ảnh đơn lẻ (`BS = 1`) trên ResNet-56 qua 4 bộ dữ liệu (MNIST, CIFAR-100, SVHN, LFW). |
| `exp2_claim2.py` | **Claim 2 (Mục 4.3, Hình 6 & Bảng 2):** Khôi phục lô nhiều ảnh (`BS = 1, 2, 4, 8`) trên ResNet-20 với 8 lớp vật thể CIFAR-100 tương ứng Hình 6. |
| `exp3_claim3.py` | **Claim 3 (Mục 5, Hình 7 & Bảng 3):** Kiểm chứng 3 nhóm phòng thủ gốc (Nhiễu Gaussian/Laplacian, Lượng tử hóa FP16/BF16/Int8, Cắt tỉa gradient 1%–70%) trên ảnh cây CIFAR-100. |
| `exp4_extension.py` | **Phần mở rộng của nhóm:** So sánh 3 hướng phòng thủ bảo vệ ảnh trước khi gửi gradient $\nabla W$ (Nhiễu ảnh đầu vào, Bảo vệ lớp nông `Conv1`, Phòng thủ lai Hybrid $\nabla W$). |
| `requirements.txt` | Danh sách thư viện Python cần cài đặt. |

## 2. Yêu cầu hệ thống

- Python **3.10** hoặc **3.11**
- Kết nối Internet ở lần chạy đầu để tự động tải tập dữ liệu vào thư mục `./data`

## 3. Hướng dẫn cài đặt & chạy trên macOS

Mở **Terminal** tại thư mục chứa mã nguồn và chạy lần lượt:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Chạy từng thực nghiệm (thêm `--open` để tự động mở ảnh kết quả sau khi chạy xong):

```bash
# Claim 1 (ResNet-56, 120 lần lặp; thêm --fast nếu muốn chạy nhanh hơn bằng ResNet-20)
python3 exp1_claim1.py --open

# Claim 2 (ResNet-20, BS = 1 -> 8; thêm --full-paper nếu chạy trên GPU)
python3 exp2_claim2.py --open

# Claim 3 (Thêm --fast để chạy nhanh trên CPU Mac với ResNet-20, 60 lần lặp)
python3 exp3_claim3.py --fast --open

# Phần mở rộng của nhóm (ResNet-20, phòng thủ khi gửi gradient ∇W)
python3 exp4_extension.py --fast --open
```

## 4. Hướng dẫn cài đặt & chạy trên Windows

Mở **Command Prompt (CMD)** hoặc **PowerShell** tại thư mục chứa mã nguồn:

### Tạo môi trường ảo và cài thư viện

Trên **PowerShell**:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Trên **Command Prompt (CMD)**:

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(Nếu máy Windows có GPU NVIDIA hỗ trợ CUDA, cài bản PyTorch hỗ trợ CUDA theo trang chủ `https://pytorch.org/get-started/locally/` để tăng tốc; mã nguồn sẽ tự động nhận GPU CUDA.)*

### Chạy từng thực nghiệm trên Windows

```powershell
python exp1_claim1.py --open
python exp2_claim2.py --open
python exp3_claim3.py --fast --open
python exp4_extension.py --fast --open
```

## 5. Các tham số dòng lệnh hữu ích

- `--fast`: Chế độ chạy nhanh trên CPU (dùng ResNet-20 và 60 lần lặp tối ưu).
- `--model resnet20` hoặc `--model resnet56`: Chọn thủ công kiến trúc mạng.
- `--iters 60`: Chỉ định số lần lặp tối ưu tùy chọn.
- `--device auto|cpu|cuda|mps`: Chọn thiết bị tính toán (mặc định `auto` ưu tiên GPU CUDA, trên Mac Apple Silicon dùng CPU đa nhân để đạo hàm bậc hai ổn định).
- `--open`: Tự động mở hình ảnh kết quả sau khi chạy xong (hỗ trợ cả macOS và Windows).

## 6. Kết quả đầu ra

Toàn bộ hình ảnh (`.png`) và bảng số liệu (`.csv`) được tự động lưu trong thư mục `paper_exp_outputs/`:

- **Claim 1:** `paper_exp1_fig3_vision.png`, `paper_exp1_fig4_layers.png`, `paper_exp1_fig5_mse.csv`
- **Claim 2:** `paper_exp2_fig6_batch8.png`, `paper_exp2_batch_summary.png`, `paper_exp2_table2.csv`
- **Claim 3:** `paper_exp3_fig7_defenses.png`, `paper_exp3_defenses_grid.png`, `paper_exp3_table3.csv`
- **Phần mở rộng:** `ext_defense_comparison.png`, `ext_defense_metrics.csv`
