"""
So sánh 3 kỹ thuật tấn công mở rộng: DLG (2019) vs iDLG (2020) vs iDLG+TV (2020) trên CIFAR-100.
Cách chạy:
    python3 attack_idlg.py --index 25
"""
import argparse
import os
import matplotlib.pyplot as plt
from dlg_core import (
    RESULTS_DIR, get_device, set_seed, LeNet, weights_init,
    load_cifar100_sample, victim_compute_gradients, attacker_reconstruct
)


def main():
    parser = argparse.ArgumentParser(description="So sánh tấn công DLG vs iDLG vs iDLG+TV trên CIFAR-100")
    parser.add_argument("--index", type=int, default=25, help="Chỉ số ảnh CIFAR-100")
    args = parser.parse_args()

    device = get_device()
    x_gt, y_gt, y_int, cls_name, classes = load_cifar100_sample(args.index, device)
    print(f"[SO SÁNH TẤN CÔNG] Device={device} | CIFAR-100 #{args.index} ({cls_name})")

    attacks = [
        ("DLG (2019)", "dlg", 0.0),
        ("iDLG (2020)", "idlg", 0.0),
        ("iDLG + TV Prior", "idlg_tv", 1e-4),
    ]
    results = []
    for title, m_code, tv_w in attacks:
        set_seed(1234)
        net = LeNet(num_classes=100).to(device)
        net.apply(weights_init)
        grads = victim_compute_gradients(net, x_gt, y_gt)
        res = attacker_reconstruct(net, grads, x_gt, y_int, device, method=m_code, tv_weight=tv_w, iters=40, seed=1234, role="attack")
        results.append((title, res))
        print(f"  {title:16s} | MSE={res['mse']:.5f} | PSNR={res['psnr']:5.2f} dB | SSIM={res['ssim']:.3f} | "
              f"Nhãn: {classes[res['pred_cls']]:12s} | {res['elapsed']:.1f}s")

    fig, axes = plt.subplots(1, 4, figsize=(10.5, 3.0), dpi=150)
    axes[0].imshow(x_gt.cpu()[0].permute(1, 2, 0).numpy())
    axes[0].set_title(f"Ảnh gốc nạn nhân\n({cls_name})", fontsize=9, fontweight="bold", color="#1858A8")
    axes[0].axis("off")
    for i, (title, res) in enumerate(results, start=1):
        axes[i].imshow(res["rec_img"])
        axes[i].set_title(f"{title}\nPSNR: {res['psnr']:.1f} dB | SSIM: {res['ssim']:.2f}", fontsize=9, fontweight="bold", color=res["color"])
        axes[i].axis("off")
    plt.suptitle(f"So sánh các phương pháp Tấn công — CIFAR-100 #{args.index}", fontweight="bold")
    plt.tight_layout()
    out_png = os.path.join(RESULTS_DIR, f"attack_idlg_idx{args.index}.png")
    plt.savefig(out_png, dpi=180, bbox_inches="tight")
    print(f"Đã lưu hình: {out_png}")
    plt.show()


if __name__ == "__main__":
    main()
