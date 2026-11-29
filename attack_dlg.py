"""
Tấn công DLG gốc (Zhu et al., NeurIPS 2019) trên CIFAR-100.
Cách chạy:
    python3 attack_dlg.py --index 25
"""
import argparse
import os
import matplotlib.pyplot as plt
from dlg_core import (
    RESULTS_DIR, get_device, set_seed, LeNet, weights_init,
    load_cifar100_sample, victim_compute_gradients, attacker_reconstruct
)


def main():
    parser = argparse.ArgumentParser(description="Tấn công DLG gốc trên CIFAR-100")
    parser.add_argument("--index", type=int, default=25, help="Chỉ số ảnh CIFAR-100")
    args = parser.parse_args()

    device = get_device()
    set_seed(1234)
    x_gt, y_gt, y_int, cls_name, classes = load_cifar100_sample(args.index, device)
    print(f"[TẤN CÔNG DLG GỐC] Device={device} | CIFAR-100 #{args.index} ({cls_name})")

    net = LeNet(num_classes=100).to(device)
    net.apply(weights_init)
    grads = victim_compute_gradients(net, x_gt, y_gt)

    snaps_at = [0, 2, 5, 10, 20, 40]
    res = attacker_reconstruct(net, grads, x_gt, y_int, device, method="dlg", iters=40, seed=1234, snap_iters=snaps_at, role="attack")
    print(f"Kết quả DLG | MSE={res['mse']:.5f} | PSNR={res['psnr']:.2f} dB | SSIM={res['ssim']:.3f} | "
          f"Nhãn đoán: {classes[res['pred_cls']]} ({'ĐÚNG' if res['label_ok'] else 'SAI'}) | {res['elapsed']:.1f}s -> {res['verdict']}")

    fig, axes = plt.subplots(1, len(snaps_at) + 1, figsize=(13, 2.5), dpi=150)
    for i, it in enumerate(snaps_at):
        axes[i].imshow(res["snaps"][it])
        axes[i].set_title(f"Vòng {it}", fontsize=9, fontweight="bold")
        axes[i].axis("off")
    axes[-1].imshow(x_gt.cpu()[0].permute(1, 2, 0).numpy())
    axes[-1].set_title(f"Ảnh gốc\n({cls_name})", fontsize=9, fontweight="bold", color="#1858A8")
    axes[-1].axis("off")
    plt.suptitle(f"Tấn công DLG gốc — CIFAR-100 #{args.index} | PSNR: {res['psnr']:.1f} dB | {res['verdict']}", fontweight="bold")
    plt.tight_layout()
    out_png = os.path.join(RESULTS_DIR, f"attack_dlg_idx{args.index}.png")
    plt.savefig(out_png, dpi=180, bbox_inches="tight")
    print(f"Đã lưu hình: {out_png}")
    plt.show()


if __name__ == "__main__":
    main()
