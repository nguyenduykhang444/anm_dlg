import argparse
import csv
import os
from typing import Tuple

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from dlg_core import (
    OUT_DIR,
    build_model,
    compute_mse_psnr,
    compute_ssim,
    load_cifar100,
    load_paper_fig3_samples,
    open_output_file,
    run_dlg_paper,
    select_device,
    set_seed,
    tensor_to_img,
)


def run_exp1(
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
    print(f"\n=== THỰC NGHIỆM 1 (Claim 1) — {model_name.upper()} trên 4 bộ dữ liệu ===")
    samples = load_paper_fig3_samples(cifar_dst)
    snaps = tuple(sorted(set([0, min(iters, max(1, iters // 10)), min(iters, max(1, iters // 4)), min(iters, max(1, iters // 2)), iters])))

    fig3, axes3 = plt.subplots(len(samples), len(snaps) + 1, figsize=(12.6, 8.2), dpi=170)
    csv_rows = []
    face_curve_res = None
    face_track_idx: Tuple[int, ...] = ()

    for r_idx, sp in enumerate(samples):
        print(f"\n  --- [{r_idx + 1}/4] {sp['name']} ({sp['desc']}) | {model_name.upper()} ---")
        set_seed(seed)
        net = build_model(model_name, num_classes=sp["num_classes"], no_stride=no_stride).to(device)
        net.eval()

        gt_x = sp["img"].unsqueeze(0).to(device)
        gt_y = torch.tensor([sp["label"]], dtype=torch.long, device=device)
        loss = nn.CrossEntropyLoss()(net(gt_x), gt_y)
        orig_grads = [g.detach().clone() for g in torch.autograd.grad(loss, net.parameters())]

        n_layers = len(orig_grads)
        track_idx = tuple(sorted(set([0, n_layers // 2, n_layers - 1])))

        res = run_dlg_paper(
            net, orig_grads, batch_size=1, num_classes=sp["num_classes"], iters=iters,
            device=device, gt_for_log=gt_x, seed=seed, lbfgs_max_iter=lbfgs_max_iter,
            snapshots=snaps, track_layers=track_idx, stop_layer_rel=1e-10,
            use_strong_wolfe=use_sw, log_every=max(1, iters // 4),
        )
        mse, psnr = compute_mse_psnr(res["dummy_data"][0], gt_x[0])
        ssim = compute_ssim(res["dummy_data"][0], gt_x[0])
        pred_lbl = int(res["dummy_label"].argmax(dim=-1).item())
        print(
            f"  => {sp['name']:15s} | Nhãn={pred_lbl} (thật={sp['label']}) | "
            f"MSE={mse:.5f} (Bài gốc: {sp['paper_mse']:.4f}) | PSNR={psnr:.2f} dB | SSIM={ssim:.3f} | {res['elapsed']:.1f}s"
        )
        csv_rows.append({
            "dataset": sp["name"], "sample": sp["desc"], "model": model_name,
            "iters": res["iters_run"], "elapsed_s": round(res["elapsed"], 2),
            "mse": round(mse, 6), "paper_mse": sp["paper_mse"],
            "psnr": round(psnr, 2), "ssim": round(ssim, 3),
            "label_match": pred_lbl == sp["label"],
        })

        if r_idx == len(samples) - 1:
            face_curve_res = res
            face_track_idx = track_idx

        for c_idx, it in enumerate(snaps):
            ax = axes3[r_idx, c_idx]
            ax.imshow(tensor_to_img(res["snapshots"][it][0]))
            if r_idx == 0:
                ax.set_title(f"Iters={it}", fontsize=10.0, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(sp["name"], fontsize=10.0, fontweight="bold", rotation=0, labelpad=42, va="center")
            ax.set_xticks([])
            ax.set_yticks([])

        ax_gt = axes3[r_idx, len(snaps)]
        ax_gt.imshow(tensor_to_img(gt_x[0]))
        if r_idx == 0:
            ax_gt.set_title("Ground Truth", fontsize=10.0, fontweight="bold", color="#0F2B5B")
        ax_gt.set_xlabel(f"MSE {mse:.4f}\n{psnr:.1f} dB", fontsize=8.5, color="#157F3B")
        ax_gt.set_xticks([])
        ax_gt.set_yticks([])

    fig3.suptitle(
        f"Claim 1 (Hình 3 bài báo gốc) — Khôi phục 4 bộ dữ liệu trên {model_name.upper()} (BS = 1)",
        fontsize=12.2, fontweight="bold",
    )
    plt.tight_layout()
    fig3_path = os.path.join(OUT_DIR, "paper_exp1_fig3_vision.png")
    plt.savefig(fig3_path, bbox_inches="tight")
    plt.close(fig3)

    if face_curve_res is not None:
        fig4, ax4 = plt.subplots(figsize=(8.6, 4.6), dpi=170)
        xs = list(range(1, len(face_curve_res["loss_history"]) + 1))
        ax4.semilogy(xs, [max(v, 1e-16) for v in face_curve_res["loss_history"]], lw=2.0, label="Relative L2 Distance")
        labels_layer = ["Layer đầu (Conv1)", "Layer giữa", "Layer cuối (Linear)"]
        for li, lbl_l in zip(face_track_idx, labels_layer):
            vals = [max(v, 1e-16) for v in face_curve_res["layer_history"][li]]
            if vals:
                ax4.semilogy(range(1, len(vals) + 1), vals, lw=1.4, label=f"{lbl_l} (#{li + 1})")
        ax4.set_xlabel("Số lần lặp (Iterations)")
        ax4.set_ylabel("Loss (thang log)")
        ax4.set_title(f"Claim 1 (Hình 4) — Sai lệch gradient từng lớp trên ảnh khuôn mặt ({model_name.upper()})")
        ax4.grid(True, which="both", linestyle="--", alpha=0.35)
        ax4.legend(loc="upper right", fontsize=9.0)
        plt.tight_layout()
        fig4_path = os.path.join(OUT_DIR, "paper_exp1_fig4_layers.png")
        plt.savefig(fig4_path, bbox_inches="tight")
        plt.close(fig4)
        print(f"  [+] Đã lưu Hình 4: {fig4_path}")
        open_output_file(fig4_path, auto_open)

    csv_path = os.path.join(OUT_DIR, "paper_exp1_fig5_mse.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"  [+] Đã lưu Hình 3 & CSV: {fig3_path}, {csv_path}")
    open_output_file(fig3_path, auto_open)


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
    run_exp1(
        cifar_dst, model_name, args.no_stride, device, iters,
        args.seed, args.lbfgs_max_iter, not args.no_strong_wolfe, args.open,
    )


if __name__ == "__main__":
    main()
