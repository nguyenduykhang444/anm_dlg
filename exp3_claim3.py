import argparse
import csv
import math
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


def run_exp3(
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
    print(f"\n=== THỰC NGHIỆM 3 (Claim 3) — {model_name.upper()}, ảnh cây CIFAR-100 #{c_idx} ===")
    set_seed(seed)
    net = build_model(model_name, num_classes=100, no_stride=no_stride).to(device)
    net.eval()

    gt_x = img.unsqueeze(0).to(device)
    gt_y = torch.tensor([lbl], dtype=torch.long, device=device)
    loss = nn.CrossEntropyLoss()(net(gt_x), gt_y)
    base_grads = [g.detach().clone() for g in torch.autograd.grad(loss, net.parameters())]

    panels = [
        ("(a) Gaussian Noise (Phương sai)", [
            ("original", "none", 0.0),
            ("gaussian-1e-4", "gaussian", 1e-4),
            ("gaussian-1e-3", "gaussian", 1e-3),
            ("gaussian-1e-2", "gaussian", 1e-2),
            ("gaussian-1e-1", "gaussian", 1e-1),
        ]),
        ("(b) Laplacian Noise (Phương sai)", [
            ("original", "none", 0.0),
            ("laplacian-1e-4", "laplacian", 1e-4),
            ("laplacian-1e-3", "laplacian", 1e-3),
            ("laplacian-1e-2", "laplacian", 1e-2),
            ("laplacian-1e-1", "laplacian", 1e-1),
        ]),
        ("(c) Low-Precision (FP16 / BF16 / Int8)", [
            ("original", "none", 0.0),
            ("IEEE-fp16", "fp16", 0.0),
            ("bfloat16", "bf16", 0.0),
            ("Int8", "int8", 0.0),
        ]),
        ("(d) Gradient Pruning", [
            ("original", "none", 0.0),
            ("prune-1%", "pruning", 0.01),
            ("prune-10%", "pruning", 0.10),
            ("prune-20%", "pruning", 0.20),
            ("prune-30%", "pruning", 0.30),
            ("prune-50%", "pruning", 0.50),
            ("prune-70%", "pruning", 0.70),
        ]),
    ]

    print("  [*] Đang chạy đường cơ sở (original)...")
    orig_res = run_dlg_paper(
        net, base_grads, batch_size=1, num_classes=100, iters=iters,
        device=device, seed=seed, lbfgs_max_iter=lbfgs_max_iter,
        stop_layer_rel=1e-10, use_strong_wolfe=use_sw, log_every=0,
        ref_grads=base_grads, precond_mode="global", bounded_img=True,
    )
    orig_mse, orig_psnr = compute_mse_psnr(orig_res["dummy_data"][0], gt_x[0])
    orig_ssim = compute_ssim(orig_res["dummy_data"][0], gt_x[0])

    grid_items: List[Tuple[str, np.ndarray, float, float]] = [
        ("Ảnh gốc", tensor_to_img(gt_x[0]), 99.0, 1.0),
        ("Không phòng thủ", tensor_to_img(orig_res["dummy_data"][0]), orig_psnr, orig_ssim),
    ]
    csv_rows = [{
        "group": "Baseline", "defense": "original", "mse": round(orig_mse, 6),
        "psnr": round(orig_psnr, 2), "ssim": round(orig_ssim, 3), "grad_cos": 1.0,
    }]

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.4), dpi=165)
    for ax, (title, cfgs) in zip(axes.flatten(), panels):
        print(f"\n  {title}:")
        for label, d_type, param in cfgs:
            if d_type == "none":
                res, psnr, ssim = orig_res, orig_psnr, orig_ssim
            else:
                set_seed(seed + 7)
                def_grads = apply_defense(base_grads, d_type, param)
                g_cos = compute_grad_cosine(def_grads, base_grads)
                res = run_dlg_paper(
                    net, def_grads, batch_size=1, num_classes=100, iters=iters,
                    device=device, seed=seed, lbfgs_max_iter=lbfgs_max_iter,
                    stop_layer_rel=1e-10, use_strong_wolfe=use_sw, log_every=0,
                    ref_grads=base_grads, precond_mode="global", bounded_img=True,
                )
                mse, psnr = compute_mse_psnr(res["dummy_data"][0], gt_x[0])
                ssim = compute_ssim(res["dummy_data"][0], gt_x[0])
                print(f"    {label:18s} | PSNR={psnr:5.2f} dB | SSIM={ssim:.2f} | Cos(∇W)={g_cos:.3f}")
                grid_items.append((label, tensor_to_img(res["dummy_data"][0]), psnr, ssim))
                csv_rows.append({
                    "group": title, "defense": label, "mse": round(mse, 6),
                    "psnr": round(psnr, 2), "ssim": round(ssim, 3), "grad_cos": round(g_cos, 4),
                })
            hist = [max(v, 1e-12) for v in res["loss_history"]]
            ax.semilogy(range(1, len(hist) + 1), hist, lw=1.6, label=f"{label} ({psnr:.1f} dB)")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Số lần lặp (Iterations)")
        ax.set_ylabel("Relative L2 Loss (thang log)")
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        ax.legend(fontsize=7.6, loc="best")

    fig.suptitle(f"Claim 3 (Hình 7 bài báo gốc) — 3 nhóm phòng thủ trên ảnh cây CIFAR-100 ({model_name.upper()})", fontsize=12.0, fontweight="bold")
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "paper_exp3_fig7_defenses.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    n_cols = 5
    n_rows = math.ceil(len(grid_items) / n_cols)
    fig_g, axes_g = plt.subplots(n_rows, n_cols, figsize=(13.6, 2.8 * n_rows), dpi=165)
    for idx_g, ax_g in enumerate(np.array(axes_g).reshape(-1)):
        if idx_g < len(grid_items):
            lbl_g, img_g, p_g, s_g = grid_items[idx_g]
            ax_g.imshow(img_g)
            if idx_g == 0:
                ax_g.set_title(f"{lbl_g}\n(CIFAR-100 oak_tree)", fontsize=9.0, fontweight="bold", color="#0F2B5B")
            else:
                col = "#157F3B" if p_g < 15.0 else "#B84A00"
                ax_g.set_title(f"{lbl_g}\n{p_g:.1f} dB | SSIM {s_g:.2f}", fontsize=8.8, fontweight="bold", color=col)
        ax_g.axis("off")
    fig_g.suptitle(f"Claim 3 — Ảnh khôi phục theo từng cơ chế phòng thủ ({model_name.upper()})", fontsize=12.0, fontweight="bold")
    plt.tight_layout()
    grid_path = os.path.join(OUT_DIR, "paper_exp3_defenses_grid.png")
    plt.savefig(grid_path, bbox_inches="tight")
    plt.close(fig_g)

    csv_path = os.path.join(OUT_DIR, "paper_exp3_table3.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"  [+] Đã lưu Hình 7, lưới ảnh & CSV: {out_path}, {grid_path}, {csv_path}")
    open_output_file(out_path, auto_open)
    open_output_file(grid_path, auto_open)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["resnet20", "resnet56"], default="resnet56")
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
    model_name = "resnet20" if args.fast else args.model
    iters = args.iters if args.iters > 0 else (60 if args.fast else 120)
    cifar_dst = load_cifar100()
    run_exp3(
        cifar_dst, model_name, args.no_stride, device, iters,
        args.seed, args.lbfgs_max_iter, not args.no_strong_wolfe, args.open,
    )


if __name__ == "__main__":
    main()
