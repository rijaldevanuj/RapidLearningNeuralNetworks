#!/usr/bin/env python
"""
Evaluate a trained MAML checkpoint under a PCM statistical noise model.
Needs maml_omniglot.py in the same folder (it imports Net, sample_tasks, ...).

The noise model re-implements the PCM inference noise model of IBM's Analog Hardware
Acceleration Kit (aihwkit.inference.noise.pcm.PCMLikeNoiseModel, MIT licence), which was
fitted to measured PCM devices:
  * programming noise : additive Gaussian, std = 0.26348 + 1.9650*r - 1.1731*r^2  [uS],  r = g_target/25uS
  * drift             : g(t) = g_prog * (t/t0)^(-nu),  t0 = 20 s, nu ~ |N(mu(g), sigma(g))|
  * read (1/f) noise  : relative Gaussian noise that grows with log(t)
  * weights are mapped to a differential pair of devices (G+ - G-), g_max = 25 uS
  * optional global drift compensation (per layer scalar, from the summed conductance)

What is on the "chip": all 4 conv kernels and the dense layer. BatchNorm, biases, ReLU and
max-pool are digital (as on the paper's hardware).
  * conv kernels: programmed ONCE per simulated chip, then drifted to time t_inf.
  * dense layer : re-programmed for EVERY task (initial weights) and after EVERY inner update
    (new target = current read-out weights - lr * delta-rule step), each time with fresh programming noise.

Not modelled (v1): 8-bit DAC/ADC input/output quantization, IR drop, device failures.
Treat results as "PCM-like noise-model emulation", not as measured hardware results.

Examples:
  python pcm_eval.py --ckpt runs/fp32 --bits 32 --t_inf 0,3600,86400,2592000,31536000
  python pcm_eval.py --ckpt runs/fp32 --bits 4  --t_inf 0,86400,31536000          # post-training 4-bit
  python pcm_eval.py --ckpt runs/w4   --bits 4  --t_inf 0,86400,31536000          # 4-bit meta-trained
  python pcm_eval.py --ckpt runs/fp32 --bits 32 --t_inf 0 --prog_scale 1,2,4,8    # noise-level sweep
"""
import argparse
import copy
import itertools
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from maml_omniglot import Net, load_omniglot, quant, sample_tasks

G_MAX = 25.0                                   # uS
PROG_COEFF = (0.26348, 1.9650, -1.1731)        # aihwkit defaults (fitted for g_max = 25 uS)
T_READ = 250e-9                                # s
T0 = 20.0                                      # s, reference time of the drift fit


# ----------------------------------------------------------------------------- PCM noise model
def _prog(g_t, scale):
    r = g_t / G_MAX
    sig = PROG_COEFF[0] + PROG_COEFF[1] * r + PROG_COEFF[2] * r * r
    return (g_t + scale * sig * torch.randn_like(g_t)).clamp_min(0.0)


def _nu(g_t, scale):
    r = (g_t / G_MAX).abs().clamp_min(1e-7)
    mu = (-0.0155 * torch.log(r) + 0.0244).clamp(0.049, 0.1)
    sg = (-0.0125 * torch.log(r) - 0.0059).clamp(0.008, 0.045)
    return (mu + sg * torch.randn_like(r)).abs() * scale


def _drift_read(g_p, nu, t_inf, read_scale):
    t = t_inf + T0
    g_d = g_p * torch.exp(-nu * float(np.log(t / T0))) if t > T0 else g_p
    q = (0.0088 / ((g_p.abs() / G_MAX) ** 0.65).clamp_min(1e-3)).clamp_max(0.2)
    sig = q * float(np.sqrt(np.log((t + T_READ) / (2 * T_READ))))
    return (g_d + g_d.abs() * read_scale * sig * torch.randn_like(g_p)).clamp_min(0.0)


@torch.no_grad()
def pcm_weight(w, cfg, t_inf, dims=None):
    """Program weights `w` onto differential PCM pairs, let them drift to t_inf, read them out.
    dims=None -> one scale for the whole tensor; dims=(-2,-1) -> one scale per task (batched dense layer)."""
    amax = w.abs().amax() if dims is None else w.abs().amax(dim=dims, keepdim=True)
    wmax = amax.clamp_min(1e-8)
    gp_t = w.clamp_min(0.0) / wmax * G_MAX
    gn_t = (-w).clamp_min(0.0) / wmax * G_MAX
    gp0, gn0 = _prog(gp_t, cfg.prog_scale), _prog(gn_t, cfg.prog_scale)
    gp = _drift_read(gp0, _nu(gp_t, cfg.drift_scale), t_inf, cfg.read_scale)
    gn = _drift_read(gn0, _nu(gn_t, cfg.drift_scale), t_inf, cfg.read_scale)
    w_eff = (gp - gn) / G_MAX * wmax
    if cfg.drift_comp:
        if dims is None:
            s0, s1 = (gp0 + gn0).sum(), (gp + gn).sum()
        else:
            s0, s1 = (gp0 + gn0).sum(dim=dims, keepdim=True), (gp + gn).sum(dim=dims, keepdim=True)
        w_eff = w_eff * (s0 / s1.clamp_min(1e-8))
    return w_eff


# ----------------------------------------------------------------------------- chip + adaptation
@torch.no_grad()
def make_chip(net, cfg, t_inf, bits):
    chip = copy.deepcopy(net)
    chip.set_quant(32, False, False)
    for p in chip.conv_w:
        p.copy_(pcm_weight(quant(p, bits, False), cfg, t_inf))
    return chip


@torch.no_grad()
def adapt_noisy(chip, head_w, fs, sy, fq, qy, alpha, steps, cfg):
    B, Ns, _ = fs.shape
    n = chip.n_way
    y1h = F.one_hot(sy, n).float()
    b = chip.head_b.view(1, 1, n).expand(B, 1, n)
    prog = lambda target: pcm_weight(target, cfg, cfg.head_t, dims=(-2, -1))
    W = prog(head_w.unsqueeze(0).expand(B, -1, -1))            # fresh programming per task
    accs = [((fq @ W + b).argmax(-1) == qy).float().mean(1)]
    for _ in range(steps):
        p = torch.softmax(fs @ W + b, dim=-1)
        g = (p - y1h) / Ns
        W = prog(W - alpha * (fs.transpose(1, 2) @ g))         # re-program the updated weights
        b = b - alpha * g.sum(1, keepdim=True)                 # bias is digital
        accs.append(((fq @ W + b).argmax(-1) == qy).float().mean(1))
    return torch.stack(accs, 1)                                # [B, steps+1]


@torch.no_grad()
def run_config(net, tasks, cfg, t_inf, bits, alpha, steps, n_chips, chunk=50):
    sx, sy, qx, qy = tasks
    head_w = quant(net.head_w, bits, False).detach()
    out = []
    for c in range(n_chips):
        torch.manual_seed(cfg.seed0 + c)                       # one reproducible "chip instance"
        chip = make_chip(net, cfg, t_inf, bits)
        accs = []
        for i in range(0, sx.shape[0], chunk):
            sl = slice(i, i + chunk)
            accs.append(adapt_noisy(chip, head_w, chip.features(sx[sl]), sy[sl], chip.features(qx[sl]),
                                    qy[sl], alpha, steps, cfg))
        out.append(torch.cat(accs).cpu().numpy())
    return np.stack(out)                                       # [chips, tasks, steps+1]


# ----------------------------------------------------------------------------- main
def human_time(t):
    for name, sec in (("y", 31536000), ("mo", 2592000), ("d", 86400), ("h", 3600), ("min", 60)):
        if t >= sec:
            return f"{t / sec:g}{name}"
    return f"{t:g}s"


def flist(s):
    return [float(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="run folder containing ckpt.pt, e.g. runs/fp32")
    ap.add_argument("--data", default="data")
    ap.add_argument("--bits", type=int, default=32, help="ideal quantization of weights BEFORE programming (32 = none)")
    ap.add_argument("--channels", type=int, default=56)
    ap.add_argument("--t_inf", type=flist, default=[0.0], help="seconds after programming (relative to t0=20s), comma list")
    ap.add_argument("--prog_scale", type=flist, default=[1.0])
    ap.add_argument("--read_scale", type=flist, default=[1.0])
    ap.add_argument("--drift_scale", type=flist, default=[1.0])
    ap.add_argument("--head_t", type=float, default=0.0, help="t_inf used for the re-programmed dense layer")
    ap.add_argument("--no_drift_comp", action="store_true")
    ap.add_argument("--n_chips", type=int, default=5)
    ap.add_argument("--eval_tasks", type=int, default=600)
    ap.add_argument("--eval_seed", type=int, default=2026)
    ap.add_argument("--inner_lr", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--report_step", type=int, default=4)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--out", default=None, help="json file (default: <ckpt>/pcm_eval_w<bits>.json)")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_data = torch.from_numpy(load_omniglot(args.data, False)).to(dev)
    gen = torch.Generator(device=dev).manual_seed(args.eval_seed)
    tasks = sample_tasks(test_data, args.eval_tasks, 5, 5, 5, gen)      # same tasks as maml_omniglot.py

    net = Net(args.channels).to(dev)
    net.load_state_dict(torch.load(os.path.join(args.ckpt, "ckpt.pt"), map_location=dev)["net"])
    net.eval()
    print(f"device {dev} | checkpoint {args.ckpt} | pre-quantization {args.bits} bit | "
          f"{args.eval_tasks} tasks | {args.n_chips} simulated chips per setting")

    results = []
    R = args.report_step

    def add(label, cfg, t_inf, n_chips):
        accs = run_config(net, tasks, cfg, t_inf, args.bits, args.inner_lr, args.steps, n_chips)
        per_chip = accs.mean(1)                                # [chips, steps+1]
        r = {"label": label, "t_inf": t_inf, "prog_scale": cfg.prog_scale, "read_scale": cfg.read_scale,
             "drift_scale": cfg.drift_scale, "n_chips": n_chips,
             "acc_mean_per_step": per_chip.mean(0).tolist(),
             "acc_chip_std_per_step": per_chip.std(0, ddof=1).tolist() if n_chips > 1 else [0.0] * per_chip.shape[1],
             "acc_worst_chip_per_step": per_chip.min(0).tolist()}
        results.append(r)
        sd = r["acc_chip_std_per_step"][R]
        print(f"{label:46s} acc@{R}: {100*per_chip[:, R].mean():6.2f}%  chip-std {100*sd:5.2f}  "
              f"worst chip {100*per_chip[:, R].min():6.2f}%")

    zero = argparse.Namespace(prog_scale=0.0, read_scale=0.0, drift_scale=0.0, drift_comp=False,
                              head_t=0.0, seed0=args.seed0)
    print("\n--- sanity check: noise switched off (must equal the ideal result of maml_omniglot.py) ---")
    add("noise-free reference", zero, 0.0, 1)

    print("\n--- PCM-like noise ---")
    for t, ps, rs, ds in itertools.product(args.t_inf, args.prog_scale, args.read_scale, args.drift_scale):
        cfg = argparse.Namespace(prog_scale=ps, read_scale=rs, drift_scale=ds, drift_comp=not args.no_drift_comp,
                                 head_t=args.head_t, seed0=args.seed0)
        add(f"t={human_time(t)} prog x{ps:g} read x{rs:g} drift x{ds:g}", cfg, t, args.n_chips)

    out = args.out or os.path.join(args.ckpt, f"pcm_eval_w{args.bits}.json")
    with open(out, "w") as f:
        json.dump({"args": vars(args), "results": results}, f, indent=1)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
