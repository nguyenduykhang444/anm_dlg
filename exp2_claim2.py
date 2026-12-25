import argparse
import csv
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from dlg_core import (
    FIG6_CIFAR100_CLASSES,
    OUT_DIR,
    build_model,
    find_cifar100_by_class,
    load_cifar100,
    match_batch,
    open_output_file,
    run_dlg_paper,
    select_device,
    set_seed,
    tensor_to_img,
)


def run_exp2(
    cifar_dst,
    model_name: str,
    no_stride: bool,
    device: torch.device,
    batch_mode: str,
    seed: int,
    lbfgs_max_iter: int,
    full_paper: bool,
    use_sw: bool,
    auto_open: bool,
    iters: int = 0,
    fast: bool = False,
):
    print(f"\n=== THỰC NGHIỆM 2 (Claim 2) — {model_name.upper()} trên CIFAR-100 ===")
    fig6_imgs, fig6_lbls = [], []
    for cname in FIG6_CIFAR100_CLASSES:
        _, im, y = find_cifar100_by_class(cifar_dst, cname, skip=0)
        fig6_imgs.append(im)
        fig6_lbls.append(y)

    if iters > 0:
        plan = [(1, iters), (2, iters), (4, iters), (8, iters)]
    elif full_paper:
        plan = [(1, 270), (2, 602), (4, 1173), (8, 2711)]
    elif fast:
        plan = [(1, 25), (2, 40), (4, 60), (8, 80)]
    else:
        plan = [(1, 50), (2, 80), (4, 120), (8, 160)]

    csv_rows = []
    fig, axes = plt.subplots(len(plan), 2, figsize=(12.2, 7.6), dpi=165)

    for r_idx, (bs, max_it) in enumerate(plan):
        set_seed(seed)
        net = build_model(model_name, num_classes=100, no_stride=no_stride).to(device)
        net.eval()

        print(f"\n  --- Đang chạy BS = {bs} (tối đa {max_it} lần lặp) ---")
        gt_x = torch.stack(fig6_imgs[:bs], dim=0).to(device)
        gt_y = torch.tensor(fig6_lbls[:bs], dtype=torch.long, device=device)

        loss = nn.CrossEntropyLoss()(net(gt_x), gt_y)
        orig_grads = [g.detach().clone() for g in torch.autograd.grad(loss, net.parameters())]

        mid_it = max(1, max_it // 3)
        snaps = (0, mid_it, max_it) if bs == 8 else ()
        res = run_dlg_paper(
            net, orig_grads, batch_size=bs, num_classes=100, iters=max_it,
            device=device, gt_for_log=gt_x, seed=seed, batch_mode=batch_mode,
            lbfgs_max_iter=lbfgs_max_iter, snapshots=snaps, stop_layer_rel=1e-10,
            use_strong_wolfe=use_sw, log_every=max(1, min(40, max_it // 5)),
        )
        aligned, mean_mse, mean_psnr, mean_ssim = match_batch(res["dummy_data"], gt_x)
        print(
            f"  => BS={bs} XONG: {res['iters_run']} lần lặp | {res['elapsed']:.1f}s | "
            f"MSE={mean_mse:.5f} | PSNR={mean_psnr:.2f} dB | SSIM={mean_ssim:.3f}"
        )
        csv_rows.append({
            "BS": bs, "iters": res["iters_run"], "elapsed_s": round(res["elapsed"], 2),
            "mse": round(mean_mse, 6), "psnr": round(mean_psnr, 2), "ssim": round(mean_ssim, 3),
        })

        if bs == 8:
            fig6, ax6 = plt.subplots(4, 8, figsize=(13.2, 6.8), dpi=170)
            mid_aligned, _, _, _ = match_batch(res["snapshots"][mid_it], gt_x)
            rows_fig6 = [
                ("Initial", res["snapshots"][0]),
                (f"Middle (it={mid_it})", mid_aligned),
                ("Fully Leaked", aligned),
                ("Ground Truth", gt_x.cpu()),
            ]
            for rr, (r_lbl, batch_t) in enumerate(rows_fig6):
                for cc in range(8):
                    ax6[rr, cc].imshow(tensor_to_img(batch_t[cc]))
                    if cc == 0:
                        ax6[rr, cc].set_ylabel(r_lbl, fontsize=9.5, fontweight="bold", rotation=0, labelpad=48, va="center")
                    ax6[rr, cc].set_xticks([])
                    ax6[rr, cc].set_yticks([])
            fig6.suptitle(
                f"Claim 2 (Hình 6 bài báo gốc) — Khôi phục lô 8 ảnh CIFAR-100 trên {model_name.upper()} (PSNR {mean_psnr:.1f} dB)",
                fontsize=12.0, fontweight="bold",
            )
            plt.tight_layout()
            fig6_path = os.path.join(OUT_DIR, "paper_exp2_fig6_batch8.png")
            plt.savefig(fig6_path, bbox_inches="tight")
            plt.close(fig6)
            print(f"  [+] Đã lưu Hình 6 (lô 8 ảnh): {fig6_path}")
            open_output_file(fig6_path, auto_open)

        n_show = min(bs, 4)
        sep = np.ones((32, 2, 3), dtype=np.float32)
        gt_strip = np.concatenate([p for i in range(n_show) for p in ([sep] if i > 0 else []) + [tensor_to_img(gt_x[i])]], axis=1)
        rec_strip = np.concatenate([p for i in range(n_show) for p in ([sep] if i > 0 else []) + [tensor_to_img(aligned[i])]], axis=1)

        axes[r_idx, 0].imshow(gt_strip)
        axes[r_idx, 0].set_title(f"Ground Truth (BS={bs})", fontsize=9.5, fontweight="bold", color="#0F2B5B")
        axes[r_idx, 0].axis("off")

        axes[r_idx, 1].imshow(rec_strip)
        axes[r_idx, 1].set_title(
            f"{model_name.upper()} DLG — {res['iters_run']} lần lặp ({res['elapsed']:.1f}s) | PSNR {mean_psnr:.1f} dB | SSIM {mean_ssim:.2f}",
            fontsize=9.3,
        )
        axes[r_idx, 1].axis("off")

    csv_path = os.path.join(OUT_DIR, "paper_exp2_table2.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["BS", "iters", "elapsed_s", "mse", "psnr", "ssim"])
        w.writeheader()
        w.writerows(csv_rows)

    fig.suptitle(f"Claim 2 (Bảng 2) — Tác động của kích thước lô BS = 1 → 8 ({model_name.upper()}, CIFAR-100)", fontsize=11.8, fontweight="bold")
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "paper_exp2_batch_summary.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  [+] Đã lưu tổng hợp Bảng 2: {out_path}, {csv_path}")
    open_output_file(out_path, auto_open)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["resnet20", "resnet56"], default="resnet20")
    parser.add_argument("--no-stride", action="store_true")
    parser.add_argument("--batch-mode", choices=["joint", "seq"], default="joint")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("-i", "--iters", type=int, default=0)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--lbfgs-max-iter", type=int, default=20)
    parser.add_argument("--full-paper", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--no-strong-wolfe", action="store_true")
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    device = select_device(args.device)
    cifar_dst = load_cifar100()
    run_exp2(
        cifar_dst, args.model, args.no_stride, device, args.batch_mode,
        args.seed, args.lbfgs_max_iter, args.full_paper, not args.no_strong_wolfe, args.open,
        iters=args.iters, fast=args.fast,
    )


if __name__ == "__main__":
    main()
