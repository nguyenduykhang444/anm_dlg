"""
Phòng thủ 3: Nén Gradient (Cắt tỉa 20%-90%, FP16, Int8 per-tensor & Int8 global).
Cách chạy:
    python3 defense_grad_compression.py --index 25
"""
import argparse
import os
import torch
import matplotlib.pyplot as plt
from dlg_core import (
    RESULTS_DIR, get_device, set_seed, LeNet, weights_init,
    load_cifar100_sample, victim_compute_gradients, attacker_reconstruct
)


def compress_grads(grads, mode, ratio):
    if mode == "none":
        return grads
    elif mode == "pruning":
        all_abs = torch.cat([g.abs().flatten() for g in grads])
        thresh = torch.quantile(all_abs, ratio)
        return [torch.where(g.abs() < thresh, torch.zeros_like(g), g) for g in grads]
    elif mode == "fp16":
        return [g.half().float() for g in grads]
    elif mode == "int8_per_tensor":
        out = []
        for g in grads:
            m = g.abs().max()
            out.append(g if m < 1e-12 else torch.clamp(torch.round(g / (m / 127.0)), -127, 127) * (m / 127.0))
        return out
    elif mode == "int8_global":
        gm = max(g.abs().max() for g in grads)
        if gm < 1e-12:
            return grads
        scale = gm / 127.0
        return [torch.clamp(torch.round(g / scale), -127, 127) * scale for g in grads]
    raise ValueError(mode)


def main():
    parser = argparse.ArgumentParser(description="Phòng thủ bằng Nén Gradient trên CIFAR-100")
    parser.add_argument("--index", type=int, default=25, help="Chỉ số ảnh CIFAR-100")
    args = parser.parse_args()

    device = get_device()
    x_gt, y_gt, y_int, cls_name, _ = load_cifar100_sample(args.index, device)
    cfgs = [
        ("Không nén", "none", 0.0),
        ("Cắt tỉa 20%", "pruning", 0.20),
        ("Cắt tỉa 50%", "pruning", 0.50),
        ("Cắt tỉa 70%", "pruning", 0.70),
        ("Cắt tỉa 90%", "pruning", 0.90),
        ("FP16", "fp16", 0.0),
        ("Int8 (per-tensor)", "int8_per_tensor", 0.0),
        ("Int8 (global)", "int8_global", 0.0),
    ]
    print(f"[PHÒNG THỦ: NÉN GRADIENT] Device={device} | CIFAR-100 #{args.index} ({cls_name})")

    results = []
    for name, mode, ratio in cfgs:
        set_seed(1234)
        net = LeNet(num_classes=100).to(device)
        net.apply(weights_init)
        raw_grads = victim_compute_gradients(net, x_gt, y_gt)
        comp_grads = compress_grads(raw_grads, mode, ratio)

        res = attacker_reconstruct(net, comp_grads, x_gt, y_int, device, method="idlg", iters=40, seed=1234)
        results.append((name, res))
        print(f"  {name:18s} | MSE={res['mse']:.4f} | PSNR={res['psnr']:5.2f} dB | SSIM={res['ssim']:.3f} | => {res['verdict']}")

    fig, axes = plt.subplots(2, 4, figsize=(11.5, 5.2), dpi=150)
    for idx, (name, res) in enumerate(results):
        rr, cc = divmod(idx, 4)
        axes[rr, cc].imshow(res["rec_img"])
        axes[rr, cc].set_title(f"{name}\n{res['verdict']}\nPSNR: {res['psnr']:.1f} dB", fontsize=8.5, fontweight="bold", color=res["color"])
        for sp in axes[rr, cc].spines.values():
            sp.set_edgecolor(res["color"]); sp.set_linewidth(2.4)
        axes[rr, cc].set_xticks([]); axes[rr, cc].set_yticks([])

    plt.suptitle(f"Phòng thủ: Nén Gradient (Cắt tỉa & Lượng tử hóa) — CIFAR-100 #{args.index}", fontweight="bold", y=1.02)
    plt.tight_layout()
    out_png = os.path.join(RESULTS_DIR, f"defense_grad_compression_idx{args.index}.png")
    plt.savefig(out_png, dpi=180, bbox_inches="tight")
    print(f"Đã lưu hình: {out_png}")
    plt.show()


if __name__ == "__main__":
    main()
