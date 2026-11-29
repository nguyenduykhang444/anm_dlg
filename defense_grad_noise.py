"""
Phòng thủ 2: Thêm nhiễu vào Gradient (Gaussian 1e-4..1e-1) và DP-SGD (Cắt chuẩn L2 + Nhiễu).
Cách chạy:
    python3 defense_grad_noise.py --index 25
"""
import argparse
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from dlg_core import (
    RESULTS_DIR, get_device, set_seed, LeNet, weights_init,
    load_cifar100_sample, victim_compute_gradients, attacker_reconstruct
)


def protect_grads(grads, mode, param):
    set_seed(701)
    if mode == "none":
        return grads
    elif mode == "gaussian":
        std = float(np.sqrt(param))
        return [g + torch.randn_like(g) * std for g in grads]
    elif mode == "dp_sgd":
        C, sigma = param
        total_norm = torch.sqrt(sum((g ** 2).sum() for g in grads))
        coef = min(1.0, C / max(float(total_norm.item()), 1e-12))
        return [g * coef + torch.randn_like(g) * sigma for g in grads]
    raise ValueError(mode)


def main():
    parser = argparse.ArgumentParser(description="Phòng thủ bằng nhiễu Gradient & DP-SGD trên CIFAR-100")
    parser.add_argument("--index", type=int, default=25, help="Chỉ số ảnh CIFAR-100")
    args = parser.parse_args()

    device = get_device()
    x_gt, y_gt, y_int, cls_name, _ = load_cifar100_sample(args.index, device)
    cfgs = [
        ("Không PT", "none", 0.0),
        ("Gauss 1e-4", "gaussian", 1e-4),
        ("Gauss 1e-3", "gaussian", 1e-3),
        ("Gauss 1e-2", "gaussian", 1e-2),
        ("DP-SGD (C=1, σ=0,01)", "dp_sgd", (1.0, 0.01)),
        ("DP-SGD (C=1, σ=0,05)", "dp_sgd", (1.0, 0.05)),
    ]
    print(f"[PHÒNG THỦ: NHIỄU GRADIENT & DP-SGD] Device={device} | CIFAR-100 #{args.index} ({cls_name})")

    results = []
    for name, mode, param in cfgs:
        set_seed(1234)
        net = LeNet(num_classes=100).to(device)
        net.apply(weights_init)
        raw_grads = victim_compute_gradients(net, x_gt, y_gt)
        def_grads = protect_grads(raw_grads, mode, param)

        res = attacker_reconstruct(net, def_grads, x_gt, y_int, device, method="idlg", iters=40, seed=1234)
        results.append((name, res))
        print(f"  {name:22s} | MSE={res['mse']:.4f} | PSNR={res['psnr']:5.2f} dB | SSIM={res['ssim']:.3f} | => {res['verdict']}")

    fig, axes = plt.subplots(1, len(cfgs) + 1, figsize=(13.5, 2.8), dpi=150)
    axes[0].imshow(x_gt.cpu()[0].permute(1, 2, 0).numpy())
    axes[0].set_title(f"Ảnh gốc\n({cls_name})", fontsize=8.5, fontweight="bold", color="#1858A8")
    axes[0].axis("off")
    for i, (name, res) in enumerate(results, start=1):
        axes[i].imshow(res["rec_img"])
        axes[i].set_title(f"{name}\n{res['verdict']}\nPSNR: {res['psnr']:.1f} dB", fontsize=7.8, fontweight="bold", color=res["color"])
        for sp in axes[i].spines.values():
            sp.set_edgecolor(res["color"]); sp.set_linewidth(2.2)
        axes[i].set_xticks([]); axes[i].set_yticks([])

    plt.suptitle(f"Phòng thủ: Nhiễu Gradient & DP-SGD vs Tấn công iDLG — CIFAR-100 #{args.index}", fontweight="bold", y=1.04)
    plt.tight_layout()
    out_png = os.path.join(RESULTS_DIR, f"defense_grad_noise_idx{args.index}.png")
    plt.savefig(out_png, dpi=180, bbox_inches="tight")
    print(f"Đã lưu hình: {out_png}")
    plt.show()


if __name__ == "__main__":
    main()
