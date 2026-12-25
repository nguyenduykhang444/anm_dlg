import argparse
import csv
import os
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from dlg_core import (
    OUT_DIR,
    apply_defense,
    build_model,
    compute_grad_cosine,
    compute_mse_psnr,
    compute_ssim,
    find_cifar100_by_class,
    load_cifar100,
    open_output_file,
    run_dlg_paper,
    select_device,
    set_seed,
    tensor_to_img,
)


def apply_powersgd_defense(
    grads: List[torch.Tensor],
    rank: int = 1,
    n_power_iters: int = 1,
) -> Tuple[List[torch.Tensor], float]:
    out: List[torch.Tensor] = []
    total_floats = 0
    sent_floats = 0

    for g in grads:
        n_elem = g.numel()
        total_floats += n_elem
        if g.ndim < 2 or g.norm().item() < 1e-12:
            out.append(g.detach().clone())
            sent_floats += n_elem
            continue

        mat = g.detach().float().reshape(g.shape[0], -1)
        m, n = mat.shape
        r = min(rank, m, n)
        if r * (m + n) >= m * n:
            out.append(g.detach().clone())
            sent_floats += n_elem
            continue

        q = torch.randn((n, r), device=mat.device, dtype=mat.dtype)
        for _ in range(n_power_iters):
            p = mat @ q
            p, _ = torch.linalg.qr(p, mode="reduced")
            q = mat.t() @ p

        approx = (p @ q.t()).reshape(g.shape).to(g.dtype)
        out.append(approx)
        sent_floats += r * (m + n)

    bw_saved_pct = 100.0 * (1.0 - sent_floats / max(total_floats, 1))
    return out, bw_saved_pct


def run_exp4_extension(
    cifar_dst,
    model_name: str,
    no_stride: bool,
    device: torch.device,
    iters: int,
    seed: int,
    lbfgs_max_iter: int,
    use_sw: bool,
    auto_open: bool,
):
    c_idx, img, lbl = find_cifar100_by_class(cifar_dst, "oak_tree", skip=0)
    print(f"\n=== PHẦN MỞ RỘNG — Nén gradient hạng 1 PowerSGD (r = 1) ({model_name.upper()}, CIFAR-100 #{c_idx}) ===")

    set_seed(seed)
    net = build_model(model_name, num_classes=100, no_stride=no_stride).to(device)
    net.eval()
    param_names = [n for n, _ in net.named_parameters()]

    gt_x = img.unsqueeze(0).to(device)
    gt_y = torch.tensor([lbl], dtype=torch.long, device=device)
    loss_orig = nn.CrossEntropyLoss()(net(gt_x), gt_y)
    base_grads = [g.detach().clone() for g in torch.autograd.grad(loss_orig, net.parameters())]

    methods = [
        ("Không phòng thủ\n(Gốc)", "none", 0.0, 0),
        ("Gaussian 1e-2\n(Bài báo gốc)", "gaussian", 1e-2, 0),
        ("Int8\n(Bài báo gốc)", "int8", 0.0, 0),
        ("PowerSGD\n(Rank r = 1)", "powersgd", 0.0, 1),
    ]

    results = []
    for title, d_type, param, rank in methods:
        set_seed(seed + 7)
        if d_type == "powersgd":
            def_grads, bw_saved = apply_powersgd_defense(base_grads, rank=rank, n_power_iters=1)
        else:
            def_grads = apply_defense(base_grads, d_type, param, param_names=param_names)
            bw_saved = 75.0 if d_type == "int8" else 0.0

        g_cos = compute_grad_cosine(def_grads, base_grads)
        res = run_dlg_paper(
            net, def_grads, batch_size=1, num_classes=100, iters=iters,
            device=device, seed=seed, lbfgs_max_iter=lbfgs_max_iter,
            stop_layer_rel=1e-10, use_strong_wolfe=use_sw, log_every=0,
            ref_grads=base_grads, precond_mode="global", bounded_img=True,
        )
        mse, psnr = compute_mse_psnr(res["dummy_data"][0], gt_x[0])
        ssim = compute_ssim(res["dummy_data"][0], gt_x[0])
        clean_name = title.replace("\n", " ")
        print(
            f"  {clean_name:30s} | PSNR={psnr:5.2f} dB | SSIM={ssim:.3f} "
            f"| Cos(∇W)={g_cos:.3f} | Giảm băng thông={bw_saved:5.1f}%"
        )
        results.append({
            "label": title, "name": clean_name, "img": tensor_to_img(res["dummy_data"][0]),
            "mse": round(mse, 6), "psnr": round(psnr, 2), "ssim": round(ssim, 3),
            "grad_cos": round(g_cos, 4), "bw_saved_pct": round(bw_saved, 1),
        })

    fig = plt.figure(figsize=(13.2, 6.6), dpi=170)
    gs = fig.add_gridspec(2, len(results) + 1, height_ratios=[1.05, 1.35])

    ax_gt = fig.add_subplot(gs[0, 0])
    ax_gt.imshow(tensor_to_img(gt_x[0]))
    ax_gt.set_title("Ảnh gốc\n(Ground Truth)", fontsize=9.5, fontweight="bold", color="#0F2B5B")
    ax_gt.axis("off")

    for i, r in enumerate(results, start=1):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(r["img"])
        col = "#157F3B" if r["psnr"] < 15.0 else "#B84A00"
        ax.set_title(f"{r['label']}\n{r['psnr']:.1f} dB | SSIM {r['ssim']:.2f}", fontsize=8.8, fontweight="bold", color=col)
        ax.axis("off")

    ax_bar1 = fig.add_subplot(gs[1, :3])
    x_pos = np.arange(len(results))
    psnr_vals = [r["psnr"] for r in results]
    bar_cols = ["#B84A00" if p >= 15.0 else "#157F3B" for p in psnr_vals]
    bars1 = ax_bar1.bar(x_pos, psnr_vals, color=bar_cols, width=0.52)
    ax_bar1.axhline(15.0, color="#0F2B5B", linestyle="--", lw=1.2, label="Ngưỡng chặn rò rỉ (15 dB)")
    ax_bar1.set_xticks(x_pos)
    ax_bar1.set_xticklabels([r["label"] for r in results], fontsize=8.4)
    ax_bar1.set_ylabel("PSNR ảnh khôi phục (dB) — Thấp hơn = An toàn hơn")
    ax_bar1.set_title("Mức độ chặn rò rỉ ảnh (PSNR)", fontsize=10.2, fontweight="bold")
    ax_bar1.grid(axis="y", linestyle="--", alpha=0.35)
    ax_bar1.legend(fontsize=8.4)
    for b, v in zip(bars1, psnr_vals):
        ax_bar1.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold")

    ax_bar2 = fig.add_subplot(gs[1, 3:])
    cos_vals = [r["grad_cos"] for r in results]
    bars2 = ax_bar2.bar(x_pos, cos_vals, color="#1858A8", width=0.52)
    ax_bar2.set_xticks(x_pos)
    ax_bar2.set_xticklabels([r["label"] for r in results], fontsize=8.4)
    ax_bar2.set_ylim(0, 1.15)
    ax_bar2.set_ylabel("Cosine Similarity(∇W_nén, ∇W_gốc)")
    ax_bar2.set_title("Bảo toàn hướng gradient ∇W (Cao hơn = Huấn luyện ổn định)", fontsize=9.8, fontweight="bold")
    ax_bar2.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(bars2, cos_vals):
        ax_bar2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold")

    fig.suptitle(
        f"Phần mở rộng của nhóm — Nén gradient hạng 1 PowerSGD (r = 1) ({model_name.upper()}, CIFAR-100)",
        fontsize=12.0, fontweight="bold",
    )
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "ext_powersgd_r1_comparison.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    csv_path = os.path.join(OUT_DIR, "ext_powersgd_r1_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["name", "mse", "psnr", "ssim", "grad_cos", "bw_saved_pct"])
        w.writeheader()
        for r in results:
            w.writerow({k: r[k] for k in ["name", "mse", "psnr", "ssim", "grad_cos", "bw_saved_pct"]})

    print(f"  [+] Đã lưu kết quả PowerSGD (r=1): {out_path}, {csv_path}")
    open_output_file(out_path, auto_open)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["resnet20", "resnet56"], default="resnet20")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--no-stride", action="store_true")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("-i", "--iters", type=int, default=0)
    parser.add_argument("--lbfgs-max-iter", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--no-strong-wolfe", action="store_true")
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    device = select_device(args.device)
    iters = args.iters if args.iters > 0 else (60 if args.fast else 120)
    cifar_dst = load_cifar100()
    run_exp4_extension(
        cifar_dst, args.model, args.no_stride, device, iters,
        args.seed, args.lbfgs_max_iter, not args.no_strong_wolfe, args.open,
    )


if __name__ == "__main__":
    main()