# Phần Mở rộng Tấn công & Phòng thủ DLG trên CIFAR-100 (PyTorch — Chỉ truyền `--index`)

Thiết kế tương tự kho mã gốc `mit-han-lab/dlg`: giải nén xong là chạy ngay, không cần tệp ngoài, mỗi kịch bản chỉ truyền duy nhất tham số `--index` (mặc định `25`).

## Cài đặt thư viện (trong `.venv` trên Mac / Linux / Windows)
```bash
pip install torch torchvision matplotlib numpy pillow
```

## Các lệnh chạy Tấn công & Phòng thủ
```bash
# 1. Tấn công DLG gốc (Zhu et al., 2019)
python3 attack_dlg.py --index 25

# 2. So sánh tấn công mở rộng: DLG vs iDLG vs iDLG+TV
python3 attack_idlg.py --index 25

# 3. Phòng thủ bằng thêm nhiễu cho hình ảnh đầu vào (σ = 0 .. 0.30)
python3 defense_image_noise.py --index 25

# 4. Phòng thủ bằng thêm nhiễu vào gradient (Gaussian) & DP-SGD
python3 defense_grad_noise.py --index 25

# 5. Phòng thủ bằng nén gradient (Cắt tỉa 20%-90%, FP16, Int8)
python3 defense_grad_compression.py --index 25

# 6. Tấn công Cosine Loss + TV phá mạng ReLU (Inverting Gradients — Geiping et al., 2020)
python3 attack_cosine_relu.py --index 25
```

Mọi hình kết quả đều tự động lưu vào thư mục `results/` và hiển thị trực tiếp trên màn hình.
