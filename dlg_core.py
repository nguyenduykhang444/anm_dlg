"""
Lõi dùng chung cho các kịch bản Tấn công & Phòng thủ DLG / iDLG trên CIFAR-100 (PyTorch).
Tương thích hoàn toàn với macOS (Apple Silicon / Intel), Linux và Windows.
"""
import os
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def get_device():
    """Chọn thiết bị an toàn: CUDA nếu có; MPS trên Mac nếu bật fallback; mặc định CPU (rất nhanh cho LeNet 32x32)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"
    ):
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed=1234):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class LeNet(nn.Module):
    """Kiến trúc LeNet-Sigmoid chuẩn theo kho mã gốc mit-han-lab/dlg."""
    def __init__(self, num_classes=100):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=5, padding=2, stride=2),
            nn.Sigmoid(),
            nn.Conv2d(12, 12, kernel_size=5, padding=2, stride=2),
            nn.Sigmoid(),
            nn.Conv2d(12, 12, kernel_size=5, padding=2, stride=1),
            nn.Sigmoid(),
        )
        self.fc = nn.Linear(12 * 8 * 8, num_classes)

    def forward(self, x):
        out = self.body(x)
        return self.fc(out.view(out.size(0), -1))


def weights_init(m):
    if hasattr(m, "weight") and m.weight is not None:
        m.weight.data.uniform_(-0.5, 0.5)
    if hasattr(m, "bias") and m.bias is not None:
        m.bias.data.uniform_(-0.5, 0.5)


def load_cifar100_sample(index, device):
    data_dir = os.path.expanduser("~/.torch")
    dst = datasets.CIFAR100(data_dir, download=True, transform=transforms.ToTensor())
    img_t, label_int = dst[index]
    x = img_t.unsqueeze(0).to(device)
    y = torch.tensor([label_int], dtype=torch.long, device=device)
    return x, y, label_int, dst.classes[label_int], dst.classes


def compute_metrics(rec_tensor, gt_tensor):
    x = rec_tensor.detach().clamp(0.0, 1.0).cpu().numpy()[0]
    y = gt_tensor.detach().clamp(0.0, 1.0).cpu().numpy()[0]
    mse = float(np.mean((x - y) ** 2))
    psnr = 100.0 if mse < 1e-12 else float(10.0 * np.log10(1.0 / mse))
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssims = []
    for ch in range(x.shape[0]):
        xc, yc = x[ch].ravel(), y[ch].ravel()
        mx, my = xc.mean(), yc.mean()
        vx, vy = xc.var(), yc.var()
        cov = np.mean((xc - mx) * (yc - my))
        ssims.append(((2 * mx * my + c1) * (2 * cov + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2)))
    return mse, psnr, float(np.mean(ssims))


def verdict_label(mse, psnr, ssim, role="defense"):
    """Trả về nhãn kết quả đúng góc nhìn của kịch bản ('attack' hoặc 'defense')."""
    if role == "attack":
        if mse < 0.03 or psnr >= 15.0:
            return "TẤN CÔNG THÀNH CÔNG (Rò rỉ rõ)", "#B91C1C"
        elif psnr >= 10.0 or ssim >= 0.35:
            return "XUYÊN THỦNG / RÒ RỈ RÕ", "#B45309"
        return "TẤN CÔNG THẤT BẠI (Nhiễu mù)", "#15803D"
    else:
        if mse < 0.03 or psnr >= 15.0:
            return "PHÒNG THỦ THẤT BẠI (Lộ ảnh)", "#B91C1C"
        elif psnr >= 10.0 or ssim >= 0.35:
            return "CHẶN CHƯA TRIỆT ĐỂ (Còn lộ)", "#B45309"
        return "PHÒNG THỦ THÀNH CÔNG (An toàn)", "#15803D"


def total_variation(x):
    dh = torch.sqrt((x[:, :, 1:, :] - x[:, :, :-1, :]) ** 2 + 1e-4).mean()
    dw = torch.sqrt((x[:, :, :, 1:] - x[:, :, :, :-1]) ** 2 + 1e-4).mean()
    return dh + dw


def victim_compute_gradients(net, x_input, y_target):
    criterion = nn.CrossEntropyLoss()
    loss = criterion(net(x_input), y_target)
    return [g.detach().clone() for g in torch.autograd.grad(loss, net.parameters())]


def attacker_reconstruct(net, received_grads, x_clean, y_true_int, device,
                         method="idlg", tv_weight=0.0, iters=50, seed=1234, snap_iters=None, role="defense"):
    """Phía kẻ tấn công: CHỈ nhận received_grads và chạy L-BFGS để khôi phục ảnh."""
    t0 = time.perf_counter()
    set_seed(seed + 1000)
    criterion = nn.CrossEntropyLoss()

    dummy_data = (torch.randn_like(x_clean, device=device) * 0.25 + 0.5).requires_grad_(True)
    if method in ("idlg", "idlg_tv"):
        pred_label = torch.argmin(torch.sum(received_grads[-2], dim=-1), dim=-1).reshape((1,))
        optimizer = torch.optim.LBFGS([dummy_data], lr=1.0, max_iter=20, line_search_fn="strong_wolfe")
    else:
        dummy_label = torch.randn((1, 100), device=device).requires_grad_(True)
        optimizer = torch.optim.LBFGS([dummy_data, dummy_label], lr=1.0, max_iter=20, line_search_fn="strong_wolfe")

    snaps = {}
    if snap_iters and 0 in snap_iters:
        snaps[0] = dummy_data.detach().clamp(0, 1).cpu()[0].permute(1, 2, 0).numpy()

    for it in range(1, iters + 1):
        def closure():
            optimizer.zero_grad()
            pred = net(dummy_data)
            if method in ("idlg", "idlg_tv"):
                d_loss = criterion(pred, pred_label)
            else:
                d_loss = -torch.mean(torch.sum(F.softmax(dummy_label, dim=-1) * F.log_softmax(pred, dim=-1), dim=-1))
            d_grads = torch.autograd.grad(d_loss, net.parameters(), create_graph=True)
            loss_val = sum(((gx - gy) ** 2).sum() for gx, gy in zip(d_grads, received_grads))
            if method == "idlg_tv" and tv_weight > 0:
                loss_val = loss_val + tv_weight * total_variation(dummy_data)
            loss_val.backward()
            return loss_val

        optimizer.step(closure)
        if snap_iters and it in snap_iters:
            snaps[it] = dummy_data.detach().clamp(0, 1).cpu()[0].permute(1, 2, 0).numpy()

    elapsed = time.perf_counter() - t0
    rec_t = dummy_data.detach().clamp(0.0, 1.0)
    mse, psnr, ssim = compute_metrics(rec_t, x_clean)
    pred_cls = int(pred_label.item()) if method in ("idlg", "idlg_tv") else int(torch.argmax(dummy_label, dim=-1).item())
    verdict, color = verdict_label(mse, psnr, ssim, role=role)
    return {
        "rec_img": rec_t.cpu()[0].permute(1, 2, 0).numpy(),
        "mse": mse,
        "psnr": psnr,
        "ssim": ssim,
        "pred_cls": pred_cls,
        "label_ok": int(pred_cls == y_true_int),
        "verdict": verdict,
        "color": color,
        "elapsed": elapsed,
        "snaps": snaps,
    }
