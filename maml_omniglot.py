#!/usr/bin/env python
"""
Fast MAML on Omniglot (5-way 5-shot), following Ortner et al. 2025 (Nat. Commun. 16:1243).

Design (matches the paper):
  * 4 conv blocks (3x3, stride 2, 56 ch, ReLU -> BatchNorm) -> maxpool(2, stride 1) -> Dense(56 -> 5)
  * Inner loop adapts ONLY the dense layer (delta rule, Eq. 3) -> 280 weights = 1120 PCM devices
  * Outer loop: Adam on ALL parameters, 30,000 iterations, 40 tasks per iteration

Speed tricks:
  * whole dataset lives on the GPU as one tensor; tasks are sampled on the GPU
  * all tasks of a meta-batch go through the CNN in ONE forward pass (BatchNorm
    statistics are still computed per task, per set)
  * the inner loop is the closed-form delta rule on the 56 pooled features: no autograd
    tape inside the loop, yet it stays differentiable for the outer (meta) gradient

Optional quantization (--wbits 4): conv kernels and dense kernel are quantized with
stochastic rounding + straight-through estimator ("4 bit setting" of the paper). Updated
dense weights are re-quantized after every inner step (= re-programming the PCM devices).
Stochastic rounding matters: with deterministic rounding, small updates are rounded away.

Usage:
  python maml_omniglot.py --out runs/fp32                       # FP32 meta-training
  python maml_omniglot.py --out runs/w4 --wbits 4               # 4-bit meta-training
  python maml_omniglot.py --out runs/fp32 --eval_only --eval_wbits 4   # post-training 4-bit eval
Requires: torch, torchvision, numpy, pillow
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- data
def load_omniglot(root, background, img=28):
    """Returns float32 array [num_classes, 20, img, img]; strokes = 1, background = 0."""
    os.makedirs(root, exist_ok=True)
    cache = os.path.join(root, f"omniglot_{'bg' if background else 'eval'}_{img}.npz")
    if os.path.exists(cache):
        return np.load(cache)["x"]
    from PIL import Image
    from torchvision.datasets import Omniglot

    ds = Omniglot(root, background=background, download=True)
    by_class = {}
    for i in range(len(ds)):
        im, label = ds[i]
        im = im.convert("L").resize((img, img), Image.LANCZOS)
        by_class.setdefault(label, []).append(1.0 - np.asarray(im, dtype=np.float32) / 255.0)
    x = np.stack([np.stack(by_class[k]) for k in sorted(by_class)])
    assert x.shape[1] == 20, "every Omniglot character should have 20 drawings"
    np.savez_compressed(cache, x=x)
    return x


def sample_tasks(data, B, n_way, k_shot, q_query, gen):
    """data: [C, M, H, W] on device. Returns support/query images [B, N, 1, H, W] and labels [B, N]."""
    C, M, H, W = data.shape
    dev = data.device
    cls = torch.rand(B, C, device=dev, generator=gen).argsort(1)[:, :n_way]                  # [B, n]
    idx = torch.rand(B, n_way, M, device=dev, generator=gen).argsort(2)[:, :, : k_shot + q_query]
    x = data[cls[:, :, None], idx].unsqueeze(3)                                              # [B, n, k+q, 1, H, W]
    sx = x[:, :, :k_shot].reshape(B, n_way * k_shot, 1, H, W)
    qx = x[:, :, k_shot:].reshape(B, n_way * q_query, 1, H, W)
    lab = torch.arange(n_way, device=dev)[None, :, None]
    sy = lab.expand(B, n_way, k_shot).reshape(B, -1)
    qy = lab.expand(B, n_way, q_query).reshape(B, -1)
    return sx, sy, qx, qy


# ----------------------------------------------------------------------------- quantization
def quant(w, bits, stochastic, dims=None):
    """Symmetric signed quantization to `bits` bits (levels -2^(b-1) .. 2^(b-1)-1), STE gradient."""
    if bits >= 32:
        return w
    qmax = 2 ** (bits - 1) - 1
    with torch.no_grad():
        amax = w.abs().amax() if dims is None else w.abs().amax(dim=dims, keepdim=True)
        scale = amax.clamp_min(1e-8) / qmax
        x = w / scale
        x = torch.floor(x + torch.rand_like(x)) if stochastic else torch.round(x)
        wq = x.clamp(-qmax - 1, qmax) * scale
    return w + (wq - w).detach()


# ----------------------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, ch=56, n_way=5, blocks=4):
        super().__init__()
        self.ch, self.n_way = ch, n_way
        self.conv_w, self.conv_b = nn.ParameterList(), nn.ParameterList()
        self.bn_g, self.bn_b = nn.ParameterList(), nn.ParameterList()
        cin = 1
        for _ in range(blocks):
            w = torch.empty(ch, cin, 3, 3)
            nn.init.kaiming_normal_(w, nonlinearity="relu")
            self.conv_w.append(nn.Parameter(w))
            self.conv_b.append(nn.Parameter(torch.zeros(ch)))
            self.bn_g.append(nn.Parameter(torch.ones(ch)))
            self.bn_b.append(nn.Parameter(torch.zeros(ch)))
            cin = ch
        self.head_w = nn.Parameter(torch.empty(ch, n_way))
        nn.init.xavier_uniform_(self.head_w)
        self.head_b = nn.Parameter(torch.zeros(n_way))
        self.set_quant(32, False, False)

    def set_quant(self, bits, conv_stochastic, head_stochastic):
        self.wbits, self.conv_stoch, self.head_stoch = bits, conv_stochastic, head_stochastic

    def features(self, x):
        """x: [B, N, 1, H, W] -> [B, N, ch]. BatchNorm uses per-task batch statistics (as in original MAML)."""
        B, N = x.shape[:2]
        h = x.flatten(0, 1)
        for w, b, g, be in zip(self.conv_w, self.conv_b, self.bn_g, self.bn_b):
            h = F.conv2d(h, quant(w, self.wbits, self.conv_stoch), b, stride=2, padding=1)
            h = F.relu(h)
            C, H, W = h.shape[1:]
            h = h.view(B, N, C, H, W)
            mean = h.mean(dim=(1, 3, 4), keepdim=True)
            var = h.var(dim=(1, 3, 4), unbiased=False, keepdim=True)
            h = (h - mean) / torch.sqrt(var + 1e-5)
            h = h * g.view(1, 1, -1, 1, 1) + be.view(1, 1, -1, 1, 1)
            h = h.view(B * N, C, H, W)
        h = F.max_pool2d(h, 2, stride=1)          # 28 -> 14 -> 7 -> 4 -> 2 -> 1
        return h.flatten(1).view(B, N, -1)


def adapt(net, fs, sy, fq, qy, alpha, steps, record):
    """Inner loop on the dense layer only (delta rule). Returns list of (per-task loss, per-task acc)
    on the query set: [after 0 steps, ..., after `steps` steps] if record, else just the last one."""
    B, Ns, _ = fs.shape
    n = net.n_way
    y1h = F.one_hot(sy, n).float()
    W = quant(net.head_w, net.wbits, net.head_stoch).unsqueeze(0).expand(B, -1, -1)
    b = net.head_b.view(1, 1, n).expand(B, 1, n)

    def query_stats(W, b):
        lg = fq @ W + b
        loss = F.cross_entropy(lg.reshape(-1, n), qy.reshape(-1), reduction="none").view(B, -1).mean(1)
        acc = (lg.argmax(-1) == qy).float().mean(1)
        return loss, acc

    stats = [query_stats(W, b)] if record else []
    for _ in range(steps):
        p = torch.softmax(fs @ W + b, dim=-1)
        g = (p - y1h) / Ns                                   # dL/dlogits for mean cross-entropy
        W = W - alpha * (fs.transpose(1, 2) @ g)             # delta rule, Eq. (3)
        b = b - alpha * g.sum(1, keepdim=True)               # Eq. (11)
        W = quant(W, net.wbits, net.head_stoch, dims=(-2, -1))   # re-program devices at `wbits`
        if record:
            stats.append(query_stats(W, b))
    if not record:
        stats.append(query_stats(W, b))
    return stats


@torch.no_grad()
def evaluate(net, tasks, alpha, steps, chunk=50):
    sx, sy, qx, qy = tasks
    accs, losses = [], []
    for i in range(0, sx.shape[0], chunk):
        sl = slice(i, i + chunk)
        st = adapt(net, net.features(sx[sl]), sy[sl], net.features(qx[sl]), qy[sl], alpha, steps, True)
        losses.append(torch.stack([l for l, _ in st], 1))
        accs.append(torch.stack([a for _, a in st], 1))
    return torch.cat(accs).cpu().numpy(), torch.cat(losses).cpu().numpy()   # [tasks, steps+1]


def summarize(accs, losses):
    n = accs.shape[0]
    return {
        "steps": list(range(accs.shape[1])),
        "acc_mean": accs.mean(0).tolist(),
        "acc_std": accs.std(0).tolist(),
        "acc_ci95": (1.96 * accs.std(0) / np.sqrt(n)).tolist(),
        "loss_mean": losses.mean(0).tolist(),
        "n_tasks": int(n),
    }


def print_summary(title, s):
    print(f"\n{title}  ({s['n_tasks']} unseen tasks)")
    for k, m, sd, ci in zip(s["steps"], s["acc_mean"], s["acc_std"], s["acc_ci95"]):
        print(f"  {k:2d} updates: {100*m:6.2f}% +/- {100*sd:5.2f} (95% CI +/-{100*ci:.2f})")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/fp32")
    ap.add_argument("--data", default="data")
    ap.add_argument("--channels", type=int, default=56)
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--meta_batch", type=int, default=40)
    ap.add_argument("--inner_steps", type=int, default=4)
    ap.add_argument("--inner_lr", type=float, default=0.1)
    ap.add_argument("--outer_lr", type=float, default=1e-3)
    ap.add_argument("--n_way", type=int, default=5)
    ap.add_argument("--k_shot", type=int, default=5)
    ap.add_argument("--q_query", type=int, default=5)
    ap.add_argument("--wbits", type=int, default=32, help="quantization during meta-training (32 = off)")
    ap.add_argument("--eval_wbits", type=int, default=None, help="override bits at evaluation (post-training quantization)")
    ap.add_argument("--eval_tasks", type=int, default=100)
    ap.add_argument("--eval_steps", type=int, default=10)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--ckpt_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_seed", type=int, default=2026)
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    print(f"device: {dev}")

    train_data = torch.from_numpy(load_omniglot(args.data, True)).to(dev)
    test_data = torch.from_numpy(load_omniglot(args.data, False)).to(dev)
    print(f"train classes: {train_data.shape[0]}  test classes: {test_data.shape[0]}")

    # Fixed unseen test tasks (same for every model / run -> fair comparison)
    eval_gen = torch.Generator(device=dev).manual_seed(args.eval_seed)
    test_tasks = sample_tasks(test_data, args.eval_tasks, args.n_way, args.k_shot, args.q_query, eval_gen)

    net = Net(args.channels, args.n_way).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.outer_lr)
    ckpt_path = os.path.join(args.out, "ckpt.pt")
    hist, start = [], 1
    if os.path.exists(ckpt_path) and not args.fresh:
        ck = torch.load(ckpt_path, map_location=dev)
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"])
        hist, start = ck["hist"], ck["it"] + 1
        print(f"resumed from iteration {ck['it']}")
    print(f"parameters: {sum(p.numel() for p in net.parameters()):,}  (adapted dense weights: {net.head_w.numel()})")

    if not args.eval_only:
        train_gen = torch.Generator(device=dev).manual_seed(args.seed + start)
        t0 = time.time()
        for it in range(start, args.iters + 1):
            net.train()
            net.set_quant(args.wbits, True, True)
            sx, sy, qx, qy = sample_tasks(train_data, args.meta_batch, args.n_way, args.k_shot, args.q_query, train_gen)
            loss_t, acc_t = adapt(net, net.features(sx), sy, net.features(qx), qy,
                                  args.inner_lr, args.inner_steps, record=False)[-1]
            loss = loss_t.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            hist.append({"it": it, "loss": loss.item(), "acc": acc_t.mean().item()})

            if it % 100 == 0 or it == 1:
                r = hist[-100:]
                print(f"it {it:6d}/{args.iters} | meta-loss {np.mean([h['loss'] for h in r]):.4f} | "
                      f"meta-acc {np.mean([h['acc'] for h in r]):.4f} | {(time.time()-t0)/60:.1f} min")
            if it % args.eval_every == 0 or it == args.iters:
                # monitoring only: we always use the FINAL weights, no checkpoint selection on test tasks
                net.eval(); net.set_quant(args.wbits, False, True)
                a, l = evaluate(net, test_tasks, args.inner_lr, args.inner_steps)
                hist[-1]["test_acc_final_step"] = float(a[:, -1].mean())
                print(f"   [monitor] unseen-task acc after {args.inner_steps} updates: {100*a[:, -1].mean():.2f}%")
            if it % args.ckpt_every == 0 or it == args.iters:
                torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "it": it, "hist": hist}, ckpt_path)
        with open(os.path.join(args.out, "history.json"), "w") as f:
            json.dump(hist, f)

    # ---- final evaluation on the fixed unseen tasks
    net.eval()
    bits = args.eval_wbits if args.eval_wbits is not None else args.wbits
    net.set_quant(bits, False, True)           # conv weights programmed once (deterministic), dense updates stochastic
    accs, losses = evaluate(net, test_tasks, args.inner_lr, args.eval_steps)
    s = summarize(accs, losses)
    print_summary(f"FINAL: weights {bits}-bit, {args.eval_steps} inner steps", s)
    tag = f"eval_w{bits}"
    with open(os.path.join(args.out, f"{tag}.json"), "w") as f:
        json.dump(s, f, indent=1)


if __name__ == "__main__":
    main()
