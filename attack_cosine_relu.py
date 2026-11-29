"""
Mở rộng Hướng 1: Tấn công Cosine Loss + Total Variation (Inverting Gradients — Geiping et al., NeurIPS 2020)
để phá vỡ mạng ReLU trên CIFAR-100, đối chứng trực tiếp với DLG và iDLG (L2 + L-BFGS) trên CÙNG trọng số ReLU.

Cách chạy (chỉ cần truyền --index):
    python3 attack_cosine_relu.py --index 25
"""
import argparse
import os
import time
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from dlg_core import (
    RESULTS_DIR, get_device, set_seed, load_cifar100_sample,
    compute_metrics, verdict_label, total_variation,
    victim_compute_gradients, attacker_reconstruct
)


class LeNetReLU(nn.Module):
    """Kiến trúc LeNet dùng hàm kích hoạt ReLU thực tế (thay toàn bộ Sigmoid bằng ReLU)."""
    def __init__(self, num_classes=100):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=5, padding=2, stride=2),
            nn.ReLU(),
            nn.Conv2d(12, 12, kernel_size=5, padding=2, stride=2),
            nn.ReLU(),
            nn.Conv2d(12, 12, kernel_size=5, padding=2, stride=1),
            nn.ReLU(),
        )
        self.fc = nn.Linear(12 * 8 * 8, num_classes)

    def forward(self, x):
        out = self.body(x)
        return self.fc(out.view(out.size(0), -1))


def cosine_gradient_loss(dummy_grads, target_grads):
    """Hàm mất mát độ tương đồng Cosin: 1 - cos(g', g) (Geiping et al., 2020)."""
    dot = 0.0
    norm_d = 0.0
    norm_t = 0.0
    for gd, gt in zip(dummy_grads, target_grads):
        dot = dot + (gd * gt).sum()
        norm_d = norm_d + (gd * gd).sum()
        norm_t = norm_t + (gt * gt).sum()
    return 1.0 - dot / (torch.sqrt(norm_d) * torch.sqrt(norm_t) + 1e-12)


def attack_inverting_gradients(net, received_grads, x_clean, y_true_int, device,
                               iters=600, lr=0.1, tv_weight=1e-3, seed=1234):
    """
    Tấn công Inverting Gradients (Geiping et al., 2020):
      - Trích xuất nhãn giải tích (iDLG)
      - Tối ưu bằng Adam + Signed Gradient + Cosine Similarity Loss + Total Variation
      - Kẹp miền ảnh về [0, 1] sau mỗi bước
    """
    t0 = time.perf_counter()
    set_seed(seed + 1000)
    criterion = nn.CrossEntropyLoss()

    pred_label = torch.argmin(torch.sum(received_grads[-2], dim=-1), dim=-1).reshape((1,))
    dummy_data = (torch.randn_like(x_clean, device=device) * 0.25 + 0.5).clamp(0.0, 1.0).detach().requires_grad_(True)

    optimizer = torch.optim.Adam([dummy_data], lr=lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[int(iters * 0.4), int(iters * 0.7), int(iters * 0.88)], gamma=0.25
    )

    best_loss = float("inf")
    best_img = dummy_data.detach().clone()

    for it in range(1, iters + 1):
        optimizer.zero_grad()
        pred = net(dummy_data)
        d_loss = criterion(pred, pred_label)
        d_grads = torch.autograd.grad(d_loss, net.parameters(), create_graph=True)

        rec_loss = cosine_gradient_loss(d_grads, received_grads)
        loss_total = rec_loss + tv_weight * total_variation(dummy_data)
        loss_total.backward()

        # Signed gradient update theo Geiping et al. (2020) giúp ổn định trên ReLU
        if dummy_data.grad is not None:
            dummy_data.grad.sign_()
        optimizer.step()
        scheduler.step()

        with torch.no_grad():
            dummy_data.clamp_(0.0, 1.0)
            cur_val = float(rec_loss.item())
            if cur_val < best_loss:
                best_loss = cur_val
                best_img = dummy_data.detach().clone()

    elapsed = time.perf_counter() - t0
    mse, psnr, ssim = compute_metrics(best_img, x_clean)
    pred_cls = int(pred_label.item())
    verdict, color = verdict_label(mse, psnr, ssim, role="attack")
    return {
        "rec_img": best_img.cpu()[0].permute(1, 2, 0).numpy(),
        "mse": mse,
        "psnr": psnr,
        "ssim": ssim,
        "pred_cls": pred_cls,
        "label_ok": int(pred_cls == y_true_int),
        "verdict": verdict,
        "color": color,
        "elapsed": elapsed,
    }


def main():
    parser = argparse.ArgumentParser(description="Tấn công Cosine Loss phá mạng ReLU trên CIFAR-100")
    parser.add_argument("--index", type=int, default=25, help="Chỉ số ảnh CIFAR-100")
    args = parser.parse_args()

    device = get_device()
    x_gt, y_gt, y_int, cls_name, classes = load_cifar100_sample(args.index, device)
    print(f"[MỞ RỘNG: COSINE LOSS PHÁ MẠNG ReLU] Device={device} | CIFAR-100 #{args.index} ({cls_name})")

    # Khởi tạo 1 mạng LeNet-ReLU chuẩn (Kaiming default PyTorch) dùng chung cho cả 3 tấn công
    set_seed(1234)
    net_relu = LeNetReLU(num_classes=100).to(device)
    target_grads = victim_compute_gradients(net_relu, x_gt, y_gt)

    # 1. DLG gốc (L2 + L-BFGS) trên ReLU
    r_dlg = attacker_reconstruct(net_relu, target_grads, x_gt, y_int, device, method="dlg", iters=40, seed=1234, role="attack")
    print(f"  1. ReLU + DLG (L2 + L-BFGS)          | MSE={r_dlg['mse']:.4f} | PSNR={r_dlg['psnr']:5.2f} dB | SSIM={r_dlg['ssim']:.3f} | "
          f"Nhãn: {classes[r_dlg['pred_cls']]:12s} | {r_dlg['elapsed']:.1f}s -> {r_dlg['verdict']}")

    # 2. iDLG (L2 + L-BFGS) trên ReLU
    r_idlg = attacker_reconstruct(net_relu, target_grads, x_gt, y_int, device, method="idlg", iters=40, seed=1234, role="attack")
    print(f"  2. ReLU + iDLG (L2 + L-BFGS)         | MSE={r_idlg['mse']:.4f} | PSNR={r_idlg['psnr']:5.2f} dB | SSIM={r_idlg['ssim']:.3f} | "
          f"Nhãn: {classes[r_idlg['pred_cls']]:12s} | {r_idlg['elapsed']:.1f}s -> {r_idlg['verdict']}")

    # 3. Inverting Gradients (Cosine Loss + Adam + TV) trên ReLU
    r_cos = attack_inverting_gradients(net_relu, target_grads, x_gt, y_int, device, iters=600, lr=0.1, tv_weight=1e-3, seed=1234)
    print(f"  3. ReLU + Cosine Loss + TV (Geiping) | MSE={r_cos['mse']:.4f} | PSNR={r_cos['psnr']:5.2f} dB | SSIM={r_cos['ssim']:.3f} | "
          f"Nhãn: {classes[r_cos['pred_cls']]:12s} | {r_cos['elapsed']:.1f}s -> {r_cos['verdict']}")

    # Vẽ hình đối chứng 4 khung
    fig, axes = plt.subplots(1, 4, figsize=(11.8, 3.3), dpi=160)
    axes[0].imshow(x_gt.cpu()[0].permute(1, 2, 0).numpy())
    axes[0].set_title(f"Ảnh gốc nạn nhân\n({cls_name})", fontsize=9, fontweight="bold", color="#1858A8")
    axes[0].axis("off")

    panels = [
        ("ReLU + DLG (L2)", r_dlg),
        ("ReLU + iDLG (L2)", r_idlg),
        ("ReLU + Cosine + TV\n(Inverting Gradients)", r_cos),
    ]
    for i, (title, r) in enumerate(panels, start=1):
        axes[i].imshow(r["rec_img"])
        axes[i].set_title(f"{title}\n{r['verdict']}\nPSNR: {r['psnr']:.1f} dB | SSIM: {r['ssim']:.2f}",
                          fontsize=8.3, fontweight="bold", color=r["color"])
        for sp in axes[i].spines.values():
            sp.set_edgecolor(r["color"]); sp.set_linewidth(2.5)
        axes[i].set_xticks([]); axes[i].set_yticks([])

    plt.suptitle(f"Đối chứng trên mạng ReLU: DLG/iDLG (L2) vs Cosine Loss (Geiping et al., 2020) — CIFAR-100 #{args.index}",
                 fontsize=10.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    out_png = os.path.join(RESULTS_DIR, f"attack_cosine_relu_idx{args.index}.png")
    plt.savefig(out_png, dpi=180, bbox_inches="tight")
    print(f"Đã lưu hình: {out_png}")
    plt.show()


if __name__ == "__main__":
    main()
