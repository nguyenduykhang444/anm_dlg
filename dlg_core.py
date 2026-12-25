import math
import os
import ssl
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

ssl._create_default_https_context = ssl._create_unverified_context

OUT_DIR = "paper_exp_outputs"

FIG6_CIFAR100_CLASSES = [
    "cattle", "dinosaur", "apple", "boy",
    "aquarium_fish", "telephone", "train", "cup",
]


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def select_device(requested: str = "auto") -> torch.device:
    cpu_cnt = os.cpu_count() or 4
    n_threads = max(1, min(cpu_cnt, 8))
    torch.set_num_threads(n_threads)

    if requested == "cuda" and torch.cuda.is_available():
        print(f"[*] Thiết bị: GPU CUDA ({torch.cuda.get_device_name(0)})")
        return torch.device("cuda")
    if requested == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("[*] Thiết bị: Apple Silicon MPS")
        return torch.device("mps")
    if requested == "cpu":
        print(f"[*] Thiết bị: CPU ({n_threads} luồng)")
        return torch.device("cpu")

    if torch.cuda.is_available():
        print(f"[*] Thiết bị: GPU CUDA ({torch.cuda.get_device_name(0)})")
        return torch.device("cuda")

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print(f"[*] Máy Mac Apple Silicon: dùng CPU {n_threads} luồng cho đạo hàm bậc hai ResNet.")
    else:
        print(f"[*] Thiết bị: CPU ({n_threads} luồng)")
    return torch.device("cpu")


class SigmoidBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.act1 = nn.Sigmoid()
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        if stride != 1 or in_planes != planes:
            sc_layers: List[nn.Module] = []
            if stride != 1:
                sc_layers.append(nn.AvgPool2d(kernel_size=stride, stride=stride))
            sc_layers.append(nn.Conv2d(in_planes, planes, kernel_size=1, stride=1, bias=False))
            sc_layers.append(nn.BatchNorm2d(planes))
            self.shortcut = nn.Sequential(*sc_layers)
        else:
            self.shortcut = nn.Sequential()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return out + self.shortcut(x)


class ResNetCIFAR(nn.Module):
    def __init__(self, num_blocks: List[int], num_classes: int = 100, no_stride: bool = False):
        super().__init__()
        self.no_stride = no_stride
        s_down = 1 if no_stride else 2
        self.in_planes = 16
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.act = nn.Sigmoid()
        self.layer1 = self._make_layer(16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(32, num_blocks[1], stride=s_down)
        self.layer3 = self._make_layer(64, num_blocks[2], stride=s_down)
        self.linear = nn.Linear(64 * 8 * 8, num_classes)

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(SigmoidBasicBlock(self.in_planes, planes, stride=s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        if self.no_stride:
            out = F.avg_pool2d(out, kernel_size=4, stride=4)
        out = out.flatten(1)
        return self.linear(out)


def build_model(model_name: str, num_classes: int = 100, no_stride: bool = False) -> nn.Module:
    if model_name == "resnet20":
        return ResNetCIFAR([3, 3, 3], num_classes=num_classes, no_stride=no_stride)
    if model_name == "resnet56":
        return ResNetCIFAR([9, 9, 9], num_classes=num_classes, no_stride=no_stride)
    raise ValueError(f"Mô hình không hỗ trợ: {model_name}")


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_mse_psnr(rec: torch.Tensor, gt: torch.Tensor) -> Tuple[float, float]:
    r = rec.detach().cpu().clamp(0.0, 1.0)
    g = gt.detach().cpu().clamp(0.0, 1.0)
    mse = F.mse_loss(r, g).item()
    psnr = 10.0 * math.log10(1.0 / max(mse, 1e-12))
    return mse, psnr


def compute_ssim(rec: torch.Tensor, gt: torch.Tensor) -> float:
    x = rec.detach().cpu().clamp(0.0, 1.0).numpy()
    y = gt.detach().cpu().clamp(0.0, 1.0).numpy()
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    vals = []
    for ch in range(x.shape[0]):
        ux, uy = x[ch].mean(), y[ch].mean()
        vx, vy = x[ch].var(), y[ch].var()
        vxy = ((x[ch] - ux) * (y[ch] - uy)).mean()
        ssim_c = ((2 * ux * uy + c1) * (2 * vxy + c2)) / (
            (ux ** 2 + uy ** 2 + c1) * (vx + vy + c2)
        )
        vals.append(float(ssim_c))
    return float(np.mean(vals))


def compute_grad_cosine(g_def: List[torch.Tensor], g_orig: List[torch.Tensor]) -> float:
    v_def = torch.cat([g.detach().reshape(-1).float() for g in g_def])
    v_orig = torch.cat([g.detach().reshape(-1).float() for g in g_orig])
    denom = (v_def.norm() * v_orig.norm()).clamp(min=1e-12)
    return float(torch.dot(v_def, v_orig).item() / denom.item())


def tensor_to_img(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()


def open_output_file(path: str, enable: bool) -> None:
    if not enable or not os.path.exists(path):
        return
    if sys.platform == "darwin":
        subprocess.run(["open", path], check=False)
    elif os.name == "nt":
        os.startfile(os.path.abspath(path))


def load_cifar100():
    print("[*] Đang tải / nạp bộ dữ liệu CIFAR-100...")
    return datasets.CIFAR100("./data", train=True, download=True, transform=transforms.ToTensor())


def find_cifar100_by_class(dst, class_name: str, skip: int = 0) -> Tuple[int, torch.Tensor, int]:
    target_id = dst.class_to_idx[class_name]
    seen = 0
    for idx, lbl in enumerate(dst.targets):
        if lbl == target_id:
            if seen == skip:
                img, y = dst[idx]
                return idx, img, int(y)
            seen += 1
    img, y = dst[0]
    return 0, img, int(y)


def load_paper_fig3_samples(cifar_dst) -> List[Dict]:
    samples: List[Dict] = []

    print("  [*] Đang nạp MNIST (chữ số 5)...")
    tf_mnist = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
    ])
    mnist_dst = datasets.MNIST("./data", train=True, download=True, transform=tf_mnist)
    mnist_idx = 0
    for idx in range(len(mnist_dst)):
        if int(mnist_dst.targets[idx]) == 5:
            mnist_idx = idx
            break
    m_img, m_lbl = mnist_dst[mnist_idx]
    samples.append({
        "name": "MNIST", "desc": "Chữ số 5", "img": m_img,
        "label": int(m_lbl), "num_classes": 10, "paper_mse": 0.0038,
    })

    print("  [*] Đang chọn ảnh cây CIFAR-100 (oak_tree)...")
    c_idx, c_img, c_lbl = find_cifar100_by_class(cifar_dst, "oak_tree", skip=0)
    samples.append({
        "name": "CIFAR-100", "desc": f"oak_tree (#{c_idx})", "img": c_img,
        "label": c_lbl, "num_classes": 100, "paper_mse": 0.0069,
    })

    print("  [*] Đang nạp SVHN (số nhà)...")
    try:
        svhn_dst = datasets.SVHN("./data", split="train", download=True, transform=transforms.ToTensor())
        svhn_idx = 0
        for idx in range(min(500, len(svhn_dst))):
            if int(svhn_dst.labels[idx]) == 9:
                svhn_idx = idx
                break
        s_img, s_lbl = svhn_dst[svhn_idx]
        samples.append({
            "name": "SVHN", "desc": f"Số {int(s_lbl)} (#{svhn_idx})", "img": s_img,
            "label": int(s_lbl) % 10, "num_classes": 10, "paper_mse": 0.0051,
        })
    except Exception as e:
        print(f"  [!] Không tải được SVHN ({e}), tạm thay bằng ảnh 'streetcar' CIFAR-100.")
        fb_idx, fb_img, fb_lbl = find_cifar100_by_class(cifar_dst, "streetcar", skip=0)
        samples.append({
            "name": "SVHN (fallback)", "desc": f"CIFAR-100 #{fb_idx}", "img": fb_img,
            "label": fb_lbl, "num_classes": 100, "paper_mse": 0.0051,
        })

    print("  [*] Đang nạp LFW (khuôn mặt)...")
    lfw_loaded = False
    try:
        tf_lfw = transforms.Compose([
            transforms.CenterCrop(150),
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
        ])
        lfw_dst = datasets.LFWPeople("./data", split="train", download=True, transform=tf_lfw)
        l_img, l_lbl = lfw_dst[0]
        samples.append({
            "name": "LFW", "desc": "Khuôn mặt (#0)", "img": l_img,
            "label": int(l_lbl) % 100, "num_classes": 100, "paper_mse": 0.0055,
        })
        lfw_loaded = True
    except Exception as e:
        print(f"  [!] Không tải được LFW ({e}), tự động chuyển sang ảnh khuôn mặt ('man') trong CIFAR-100.")

    if not lfw_loaded:
        f_idx, f_img, f_lbl = find_cifar100_by_class(cifar_dst, "man", skip=0)
        samples.append({
            "name": "LFW (fallback)", "desc": f"Khuôn mặt CIFAR-100 #{f_idx}", "img": f_img,
            "label": f_lbl, "num_classes": 100, "paper_mse": 0.0055,
        })

    return samples


def prune_tensor_ratio(g: torch.Tensor, ratio: float) -> torch.Tensor:
    if ratio <= 0.0:
        return g.clone()
    flat = g.abs().reshape(-1)
    k = int(flat.numel() * ratio)
    if k <= 0:
        return g.clone()
    if k >= flat.numel():
        return torch.zeros_like(g)
    thresh = torch.kthvalue(flat.cpu(), k).values.to(g.device)
    return torch.where(g.abs() >= thresh, g, torch.zeros_like(g))


def apply_defense(
    grads: List[torch.Tensor],
    defense: str,
    param: float = 0.0,
    param_names: Optional[List[str]] = None,
) -> List[torch.Tensor]:
    out = [g.clone() for g in grads]
    if defense == "none":
        return out

    if defense == "gaussian":
        all_sq = sum(float((g ** 2).sum().item()) for g in out)
        all_n = sum(g.numel() for g in out)
        rms = math.sqrt(max(all_sq / max(all_n, 1), 1e-12))
        std = math.sqrt(float(param)) * rms * 3.0
        return [g + torch.randn_like(g) * std for g in out]

    if defense == "laplacian":
        all_sq = sum(float((g ** 2).sum().item()) for g in out)
        all_n = sum(g.numel() for g in out)
        rms = math.sqrt(max(all_sq / max(all_n, 1), 1e-12))
        std = math.sqrt(float(param)) * rms * 3.0
        scale_b = std / math.sqrt(2.0)
        dist = torch.distributions.Laplace(0.0, scale_b)
        return [g + dist.sample(g.shape).to(g.device) for g in out]

    if defense == "fp16":
        return [g.to(torch.float16).to(torch.float32) for g in out]

    if defense == "bf16":
        return [g.to(torch.bfloat16).to(torch.float32) for g in out]

    if defense == "int8":
        q_grads = []
        for g in out:
            max_abs = g.abs().max().clamp(min=1e-12)
            scale = max_abs / 127.0
            q_grads.append(torch.round(g / scale).clamp(-127, 127) * scale)
        return q_grads

    if defense == "pruning":
        ratio = float(param)
        return [prune_tensor_ratio(g, ratio) for g in out]

    if defense == "conv1_protect":
        names = param_names or [f"p{i}" for i in range(len(out))]
        all_sq = sum(float((g ** 2).sum().item()) for g in out)
        all_n = sum(g.numel() for g in out)
        rms = math.sqrt(max(all_sq / max(all_n, 1), 1e-12))
        std_early = math.sqrt(1e-2) * rms * 4.0
        protected = []
        for name, g in zip(names, out):
            if name.startswith("conv1") or name.startswith("bn1") or name.startswith("layer1.0"):
                g_p = prune_tensor_ratio(g, 0.50)
                g_p = g_p + torch.randn_like(g_p) * std_early
                protected.append(g_p)
            else:
                protected.append(g)
        return protected

    if defense == "hybrid_grad":
        names = param_names or [f"p{i}" for i in range(len(out))]
        all_sq = sum(float((g ** 2).sum().item()) for g in out)
        all_n = sum(g.numel() for g in out)
        rms = math.sqrt(max(all_sq / max(all_n, 1), 1e-12))
        clip_c = 1.0
        std_mild = math.sqrt(1e-3) * rms * 2.5
        std_early = math.sqrt(1e-2) * rms * 3.5
        protected = []
        for name, g in zip(names, out):
            norm = g.norm().clamp(min=1e-12)
            scale = min(1.0, clip_c / float(norm.item()))
            g_c = g * scale
            if name.startswith("conv1") or name.startswith("bn1") or name.startswith("layer1.0"):
                g_p = prune_tensor_ratio(g_c, 0.45)
                g_p = g_p + torch.randn_like(g_p) * std_early
            else:
                g_p = prune_tensor_ratio(g_c, 0.25)
                g_p = g_p + torch.randn_like(g_p) * std_mild
            protected.append(g_p)
        return protected

    raise ValueError(f"Cơ chế phòng thủ không hỗ trợ: {defense}")


def cross_entropy_soft(pred: torch.Tensor, target_probs: torch.Tensor) -> torch.Tensor:
    return -torch.mean(torch.sum(target_probs * F.log_softmax(pred, dim=-1), dim=-1))


def match_batch(rec_batch: torch.Tensor, gt_batch: torch.Tensor) -> Tuple[torch.Tensor, float, float, float]:
    bs = gt_batch.size(0)
    r = rec_batch.detach().cpu().clamp(0.0, 1.0)
    g = gt_batch.detach().cpu().clamp(0.0, 1.0)
    cost = np.zeros((bs, bs), dtype=np.float64)
    for i in range(bs):
        for j in range(bs):
            cost[i, j] = F.mse_loss(r[j], g[i]).item()

    try:
        from scipy.optimize import linear_sum_assignment
        ri, ci = linear_sum_assignment(cost)
        order = [int(c) for _, c in sorted(zip(ri, ci))]
    except Exception:
        used, order = set(), []
        for i in range(bs):
            best_j = min((j for j in range(bs) if j not in used), key=lambda j: cost[i, j])
            used.add(best_j)
            order.append(best_j)

    aligned = torch.stack([r[j] for j in order], dim=0)
    mses, psnrs, ssims = [], [], []
    for i in range(bs):
        m, p = compute_mse_psnr(aligned[i], g[i])
        s = compute_ssim(aligned[i], g[i])
        mses.append(m)
        psnrs.append(p)
        ssims.append(s)
    return aligned, float(np.mean(mses)), float(np.mean(psnrs)), float(np.mean(ssims))


def run_dlg_paper(
    net: nn.Module,
    orig_grads: List[torch.Tensor],
    batch_size: int,
    num_classes: int,
    iters: int,
    device: torch.device,
    gt_for_log: Optional[torch.Tensor] = None,
    seed: int = 1234,
    batch_mode: str = "joint",
    lbfgs_max_iter: int = 20,
    snapshots: Tuple[int, ...] = (),
    track_layers: Tuple[int, ...] = (),
    stop_layer_rel: float = 1e-10,
    use_strong_wolfe: bool = True,
    log_every: int = 10,
    ref_grads: Optional[List[torch.Tensor]] = None,
    precond_mode: str = "layer",
    bounded_img: bool = False,
) -> Dict:
    set_seed(seed + 1000)
    ls_fn = "strong_wolfe" if use_strong_wolfe else None

    norm_src = ref_grads if ref_grads is not None else orig_grads
    layer_norms = [max(float((g ** 2).sum().item()), 1e-12) for g in norm_src]
    n_layers = len(orig_grads)
    scale_factor = 1e4
    if precond_mode == "global":
        total_norm = max(sum(layer_norms), 1e-12)
        layer_weights = [scale_factor / total_norm for _ in layer_norms]
    else:
        layer_weights = [
            (scale_factor / (n_layers * nrm)) if nrm > 1e-15 else 0.0
            for nrm in layer_norms
        ]

    if batch_size == 1 or batch_mode == "joint":
        if bounded_img:
            dummy_data = (0.5 * torch.randn((batch_size, 3, 32, 32), device=device)).detach().requires_grad_(True)
        else:
            dummy_data = (0.5 + 0.15 * torch.randn((batch_size, 3, 32, 32), device=device)).detach().requires_grad_(True)
        dummy_label = torch.randn((batch_size, num_classes), device=device, requires_grad=True)
        optimizer = torch.optim.LBFGS(
            [dummy_data, dummy_label],
            lr=1.0,
            history_size=100,
            max_iter=lbfgs_max_iter,
            tolerance_grad=1e-14,
            tolerance_change=1e-14,
            line_search_fn=ls_fn,
        )
        x_list, y_list, opt_list = None, None, None
    else:
        x_list = [
            (0.5 + 0.15 * torch.randn((1, 3, 32, 32), device=device)).detach().requires_grad_(True)
            for _ in range(batch_size)
        ]
        y_list = [torch.randn((1, num_classes), device=device, requires_grad=True) for _ in range(batch_size)]
        opt_list = [
            torch.optim.LBFGS(
                [x_list[k], y_list[k]],
                lr=1.0,
                history_size=100,
                max_iter=min(lbfgs_max_iter, 5),
                tolerance_grad=1e-14,
                tolerance_change=1e-14,
                line_search_fn=ls_fn,
            )
            for k in range(batch_size)
        ]
        dummy_data, dummy_label, optimizer = None, None, None

    saved_snaps: Dict[int, torch.Tensor] = {}
    loss_history: List[float] = []
    layer_history: Dict[int, List[float]] = {idx: [] for idx in track_layers}

    def get_current_batch() -> Tuple[torch.Tensor, torch.Tensor]:
        if x_list is None:
            x_cur = torch.sigmoid(dummy_data) if bounded_img else dummy_data
            return x_cur.detach().cpu().clone(), dummy_label.detach().cpu().clone()
        return (
            torch.cat([t.detach().cpu() for t in x_list], dim=0),
            torch.cat([t.detach().cpu() for t in y_list], dim=0),
        )

    if 0 in snapshots:
        saved_snaps[0], _ = get_current_batch()

    sync_device(device)
    t0 = time.perf_counter()
    last_mean_rel = float("inf")
    last_conv1_rel = float("inf")
    last_raw_loss = float("inf")
    actual_iters = 0

    for it in range(1, iters + 1):
        actual_iters = it
        state = {"raw": float("inf"), "conv1_rel": float("inf"), "layers": {}}

        if x_list is None:
            def closure():
                optimizer.zero_grad()
                x_in = torch.sigmoid(dummy_data) if bounded_img else dummy_data
                pred = net(x_in)
                dummy_loss = cross_entropy_soft(pred, F.softmax(dummy_label, dim=-1))
                dummy_grads = torch.autograd.grad(dummy_loss, net.parameters(), create_graph=True)
                precond_loss = torch.zeros((), device=device)
                raw_sum = 0.0
                for idx, (gx, gy, w_k, nrm_k) in enumerate(zip(dummy_grads, orig_grads, layer_weights, layer_norms)):
                    sq = ((gx - gy) ** 2).sum()
                    if w_k > 0.0:
                        precond_loss = precond_loss + w_k * sq
                    sq_val = float(sq.item())
                    raw_sum += sq_val
                    if idx == 0:
                        state["conv1_rel"] = sq_val / nrm_k
                    if idx in track_layers:
                        state["layers"][idx] = float(torch.mean((gx - gy) ** 2).item())
                state["raw"] = raw_sum
                precond_loss.backward()
                return precond_loss

            val = optimizer.step(closure)
        else:
            k = (it - 1) % batch_size
            opt_k = opt_list[k]

            def closure():
                opt_k.zero_grad()
                bx = torch.cat([x_list[j] if j == k else x_list[j].detach() for j in range(batch_size)], dim=0)
                by = torch.cat([y_list[j] if j == k else y_list[j].detach() for j in range(batch_size)], dim=0)
                pred = net(bx)
                dummy_loss = cross_entropy_soft(pred, F.softmax(by, dim=-1))
                dummy_grads = torch.autograd.grad(dummy_loss, net.parameters(), create_graph=True)
                precond_loss = torch.zeros((), device=device)
                raw_sum = 0.0
                for idx, (gx, gy, w_k, nrm_k) in enumerate(zip(dummy_grads, orig_grads, layer_weights, layer_norms)):
                    sq = ((gx - gy) ** 2).sum()
                    if w_k > 0.0:
                        precond_loss = precond_loss + w_k * sq
                    sq_val = float(sq.item())
                    raw_sum += sq_val
                    if idx == 0:
                        state["conv1_rel"] = sq_val / nrm_k
                state["raw"] = raw_sum
                precond_loss.backward()
                return precond_loss

            val = opt_k.step(closure)

        if val is not None and math.isfinite(float(val.item())):
            last_mean_rel = float(val.item()) / scale_factor
        last_raw_loss = state["raw"]
        last_conv1_rel = state["conv1_rel"]

        loss_history.append(last_mean_rel)
        for li in track_layers:
            if li in state["layers"]:
                layer_history[li].append(state["layers"][li])

        if it in snapshots:
            saved_snaps[it], _ = get_current_batch()

        should_stop = (
            stop_layer_rel > 0.0
            and last_mean_rel < stop_layer_rel
            and last_conv1_rel < stop_layer_rel * 10.0
            and (not snapshots or it >= max(snapshots))
        )

        if log_every > 0 and (it % log_every == 0 or it == 1 or it == iters or should_stop):
            cur_x, _ = get_current_batch()
            el = time.perf_counter() - t0
            if gt_for_log is not None:
                _, _, p_now, s_now = match_batch(cur_x, gt_for_log)
                print(
                    f"    [Lần lặp {it:4d}/{iters}] RelLoss={last_mean_rel:.2e} | PSNR={p_now:5.1f} dB | SSIM={s_now:.2f} | {el:.1f}s",
                    flush=True,
                )

        if should_stop:
            break

    cur_x, cur_y = get_current_batch()
    for sp in snapshots:
        if sp not in saved_snaps:
            saved_snaps[sp] = cur_x.clone()

    sync_device(device)
    elapsed = time.perf_counter() - t0
    return {
        "dummy_data": cur_x,
        "dummy_label": cur_y,
        "grad_loss": last_raw_loss,
        "rel_loss": last_mean_rel,
        "conv1_rel": last_conv1_rel,
        "loss_history": loss_history,
        "layer_history": layer_history,
        "iters_run": actual_iters,
        "elapsed": elapsed,
        "snapshots": saved_snaps,
    }
