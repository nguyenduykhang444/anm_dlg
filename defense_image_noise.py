"""
Phòng thủ 1: Thêm nhiễu Gaussian cho hình ảnh đầu vào trước khi tính gradient.
Cách chạy:
    python3 defense_image_noise.py --index 25
"""
import argparse
import os
import torch
import matplotlib.pyplot as plt
from dlg_core import (
    RESULTS_DIR, get_device, set_seed, LeNet, weights_init,
    load_cifar100_sample, victim_compute_gradients, attacker_reconstruct
)


def main():
    parser = argparse.ArgumentParser(description="Phòng thủ bằng thêm nhiễu cho hình ảnh trên CIFAR-100")
    parser.add_argument("--index", type=int, default=25, help="Chỉ số ảnh CIFAR-100")
    args = parser.parse_args()

    device = get_device()
    x_gt, y_gt, y_int, cls_name, _ = load_cifar100_sample(args.index, device)
    sigmas = [0.0, 0.05, 0.10, 0.20, 0.30]
    print(f"[PHÒNG THỦ: THÊM NHIỄU HÌNH ẢNH] Device={device} | CIFAR-100 #{args.index} ({cls_name})")

    results = []
    for sigma in sigmas:
        set_seed(1234)
        net = LeNet(num_classes=100).to(device)
        net.apply(weights_init)

        # Phía Nạn nhân: thêm nhiễu lên ảnh trước khi tính gradient
        set_seed(601)
        x_noisy = x_gt.clone() if sigma == 0.0 else (x_gt + torch.randn_like(x_gt) * sigma).clamp(0.0, 1.0)
        grads = victim_compute_gradients(net, x_noisy, y_gt)

        # Phía Kẻ tấn công: chỉ nhận gradient và tấn công bằng iDLG
        res = attacker_reconstruct(net, grads, x_gt, y_int, device, method="idlg", iters=40, seed=1234)
        results.append((sigma, x_noisy.cpu()[0].permute(1, 2, 0).numpy(), res))
        lbl = "Không PT (σ=0)" if sigma == 0 else f"Nhiễu ảnh σ={sigma:.2f}"
        print(f"  {lbl:18s} | MSE={res['mse']:.4f} | PSNR={res['psnr']:5.2f} dB | SSIM={res['ssim']:.3f} | => {res['verdict']}")

    fig, axes = plt.subplots(2, len(sigmas), figsize=(12.5, 4.8), dpi=150)
    for i, (sigma, noisy_im, res) in enumerate(results):
        lbl = "Ảnh gốc (σ=0)" if sigma == 0 else f"Nhiễu σ={sigma:.2f}"
        axes[0, i].imshow(noisy_im)
        axes[0, i].set_title(f"[NẠN NHÂN]\n{lbl}", fontsize=8.5, fontweight="bold", color="#0F2B5B")
        axes[0, i].axis("off")

        axes[1, i].imshow(res["rec_img"])
        axes[1, i].set_title(f"[KẺ TẤN CÔNG]\n{res['verdict']}\nPSNR: {res['psnr']:.1f} dB", fontsize=8.2, fontweight="bold", color=res["color"])
        for sp in axes[1, i].spines.values():
            sp.set_edgecolor(res["color"]); sp.set_linewidth(2.5)
        axes[1, i].set_xticks([]); axes[1, i].set_yticks([])

    plt.suptitle(f"Phòng thủ: Thêm nhiễu hình ảnh vs Tấn công iDLG — CIFAR-100 #{args.index}", fontweight="bold", y=1.02)
    plt.tight_layout()
    out_png = os.path.join(RESULTS_DIR, f"defense_image_noise_idx{args.index}.png")
    plt.savefig(out_png, dpi=180, bbox_inches="tight")
    print(f"Đã lưu hình: {out_png}")
    plt.show()


if __name__ == "__main__":
    main()
