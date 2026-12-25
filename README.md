# Deep Leakage from Gradients (DLG) — Thực nghiệm NeurIPS 2019 & Mở rộng PowerSGD ($r = 1$)

Mã nguồn kiểm chứng thực nghiệm 3 tuyên bố cốt lõi (Claims 1–3) của bài báo **Zhu, L., Liu, Z., & Han, S. (2019), *Deep Leakage from Gradients* (NeurIPS 2019)** và phần mở rộng tối ưu gradient $\nabla W$ bằng **phân rã ma trận hạng 1 ($r = 1$)**.

- **Học phần:** Chuyên đề Chính sách và Quản trị An ninh mạng (CTC003) — Đề tài 17
- **Đơn vị:** Trường Công nghệ Thông tin & Truyền thông — Đại học Cần Thơ
- **Nhóm thực hiện:**
  1. Nguyễn Duy Khang (M5125015)
  2. Nguyễn Trương Ngọc Thảo Loan (M5125016)
  3. Nguyễn Thị Anh Thư (M5125025)
- **Kho mã nguồn:** `https://github.com/nguyenduykhang444/anm_dlg`

---

## 1. Cấu trúc thư mục

| Tập tin | Chức năng |
|---|---|
| `dlg_core.py` | Thư viện lõi: kiến trúc ResNet-20 / ResNet-56 (kích hoạt `Sigmoid`), nạp dữ liệu, thuật toán DLG (L-BFGS `strong_wolfe`), các cơ chế phòng thủ và chỉ số đánh giá (`MSE`, `PSNR`, `SSIM`, `Cosine Similarity`). |
| `exp1_claim1.py` | **Claim 1 (Mục 4.1, Hình 3, 4 & 5):** Khôi phục ảnh đơn lẻ (`BS = 1`) và nhãn trên **ResNet-56** qua 4 bộ dữ liệu (MNIST, CIFAR-100, SVHN, LFW). |
| `exp2_claim2.py` | **Claim 2 (Mục 4.3, Hình 6 & Bảng 2):** Khôi phục lô nhiều ảnh (`BS = 1, 2, 4, 8`) trên **ResNet-20** với đúng 8 lớp vật thể CIFAR-100 của Hình 6. |
| `exp3_claim3.py` | **Claim 3 (Mục 5, Hình 7 & Bảng 3):** Kiểm chứng 18 cấu hình phòng thủ gốc (Nhiễu Gaussian/Laplacian $10^{-4} \to 10^{-1}$, Lượng tử hóa FP16/BF16/Int8, Cắt tỉa 1%–70%) trên ảnh `oak_tree` (CIFAR-100). |
| `exp4_extension.py` | **Phần mở rộng của nhóm:** Phân rã ma trận hạng 1 ($r = 1$)** đối chiếu với Không phòng thủ, Gaussian $10^{-2}$ và Int8 trên **ResNet-20** (CIFAR-100). |
| `requirements.txt` | Danh sách thư viện Python cần cài đặt. |

---

## 2. Yêu cầu hệ thống

- **Python:** 3.10 hoặc 3.11 (hoặc môi trường **Google Colab** có sẵn Python + PyTorch GPU).
- **Kết nối Internet:** Cần ở lần chạy đầu tiên để tự động tải dữ liệu vào thư mục `./data`.

---

## 4. Hướng dẫn cài đặt & chạy trên macOS

Mở **Terminal** tại thư mục `anm_dlg_source` và chạy lần lượt:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip3 install --upgrade pip
pip3 install -r requirements.txt
```

Chạy từng thực nghiệm (thêm `--open` để tự động mở ảnh kết quả sau khi chạy xong):

```bash
# Claim 1 (ResNet-56)
python3 exp1_claim1.py --open --iter 20

# Claim 2 (ResNet-20, BS = 1 -> 8)
python3 exp2_claim2.py --open --iter 20

# Claim 3 (ResNet-20)
python3 exp3_claim3.py --open --iter 20

# Phần mở rộng dùng phân rã ma trận (r = 1) trên ResNet-20
python3 exp4_extension.py --ope --iter 20
```

*(Trên Mac Apple Silicon, chế độ `--device auto` mặc định dùng CPU đa nhân vì đạo hàm bậc hai `create_graph=True` của DLG trên PyTorch MPS chưa được hỗ trợ đầy đủ. Bạn vẫn có thể thử nghiệm MPS bằng cờ `--device mps`.)*

---

## 5. Hướng dẫn cài đặt & chạy trên Windows

Mở **PowerShell** hoặc **Command Prompt (CMD)** tại thư mục `anm_dlg_source`:

### Trên PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Trên Command Prompt (CMD)

```cmd
python -m venv .venv
.venv\Scriptsctivate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(Nếu máy Windows có GPU NVIDIA hỗ trợ CUDA, cài bản PyTorch CUDA tại `https://pytorch.org/get-started/locally/`; mã nguồn sẽ tự động nhận GPU CUDA.)*

### Lệnh chạy thực nghiệm trên Windows

```powershell
python exp1_claim1.py --open
python exp2_claim2.py --open
python exp3_claim3.py --fast --open
python exp4_extension.py --fast --open
```

---

## 6. Bảng tham số dòng lệnh

| Tham số | Mặc định | Áp dụng | Ý nghĩa |
|---|---|---|---|
| `-i`, `--iters <N>` | `0` (tự động) | `exp1`–`exp4` | Chỉ định trực tiếp số lần lặp tối ưu DLG (ví dụ `--iters 30` hoặc `-i 30`). |
| `--fast` | Tắt | `exp1`–`exp4` | Chế độ chạy nhanh: dùng ResNet-20 và giảm số lần lặp mặc định (60 lần cho `exp1/3/4`; 25–80 lần cho `exp2`). |
| `--model <tên>` | `resnet56` (`exp1/3`), `resnet20` (`exp2/4`) | `exp1`–`exp4` | Chọn kiến trúc mạng (`resnet20` hoặc `resnet56`). |
| `--device <loại>` | `auto` | `exp1`–`exp4` | Chọn thiết bị: `auto` (ưu tiên CUDA), `cuda`, `mps` hoặc `cpu`. |
| `--lbfgs-max-iter <N>` | `20` | `exp1`–`exp4` | Số bước nội bộ tối đa của L-BFGS trong mỗi lần lặp. |
| `--batch-mode <chế độ>` | `joint` | `exp2` | Cách tối ưu lô nhiều ảnh: `joint` (đồng thời) hoặc `seq` (tuần tự). |
| `--full-paper` | Tắt | `exp2` | Chạy đúng số lần lặp tối đa trong Bảng 2 bài báo gốc (`270 / 602 / 1173 / 2711`). |
| `--seed <N>` | `1234` | `exp1`–`exp4` | Hạt giống ngẫu nhiên để cố định kết quả chạy. |
| `--no-stride` | Tắt | `exp1`–`exp4` | Thay stride=2 bằng `AvgPool2d` cuối khối trong ResNet. |
| `--no-strong-wolfe` | Tắt | `exp1`–`exp4` | Tắt tìm kiếm đường `strong_wolfe` của L-BFGS (dùng để kiểm chứng lỗi vỡ hội tụ). |
| `--open` | Tắt | `exp1`–`exp4` | Tự động mở ảnh kết quả sau khi chạy xong (dùng trên macOS / Windows, bỏ qua trên Colab). |

---

## 7. Giải thích chỉ số & kết quả đầu ra

### Các chỉ số hiển thị khi chạy

- **`RelLoss`:** Sai lệch tương đối trung bình giữa gradient giả $\nabla W'$ và gradient thật $\nabla W$ trên toàn bộ các lớp; càng tiến về `0` thì $\nabla W'$ càng khớp sát $\nabla W$.
- **`MSE` / `PSNR (dB)` / `SSIM`:** Đo độ giống nhau giữa ảnh khôi phục $x'$ và ảnh gốc $x$. Ảnh càng sắc nét thì `MSE` càng nhỏ, `PSNR` càng cao (trên `25 dB` rất rõ; dưới `15 dB` coi như chặn được rò rỉ) và `SSIM` càng gần `1,00`.
- **`Cos` (Cosine Similarity):** Đo độ trùng hướng giữa gradient sau phòng thủ và gradient gốc; càng gần `1,00` thì chất lượng huấn luyện mô hình càng ổn định.

### Các tệp đầu ra trong thư mục `paper_exp_outputs/`

- **Claim 1:** `paper_exp1_fig3_vision.png`, `paper_exp1_fig4_layers.png`, `paper_exp1_fig5_mse.csv`
- **Claim 2:** `paper_exp2_fig6_batch8.png`, `paper_exp2_batch_summary.png`, `paper_exp2_table2.csv`
- **Claim 3:** `paper_exp3_fig7_defenses.png`, `paper_exp3_defenses_grid.png`, `paper_exp3_table3.csv`
- **Mở rộng phân rã ma trận ($r = 1$):** `ext_powersgd_r1_comparison.png`, `ext_powersgd_r1_metrics.csv`
