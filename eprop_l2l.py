#!/usr/bin/env python
"""
Experiment 2 of Ortner et al. 2025: one-shot learning of robot-arm motor commands with spiking
networks, via learning-to-learn + natural e-prop.  Software-simulated arm (no real robot).

  * Trainee SNN : LIF neurons, input = clock signal (5 neurons), output = 2 joint angular velocities
  * LSG SNN     : LIF + ALIF neurons (30 % ALIF), input = clock + target trajectory (48 position neurons),
                  its spikes are mapped to one learning signal per trainee neuron
  * Inner loop  : ONE update  theta1 = theta - alpha * sum_t L_j^t * e_ji^t   (Eqs. 14-16), applied to the
                  trainee's input + recurrent weights only
  * Outer loop  : Adam + BPTT (surrogate gradients) on ALL parameters, loss = trajectory error + velocity error
                  + firing-rate regularization (Eqs. 19-20)

Evaluation (--eval_only): software 32-bit, 4-bit post-training quantization, and PCM-like noise
(uses pcm_weight from pcm_eval.py). On "chip": trainee input + recurrent weights. LSG, readout,
BatchNorm-free: everything else stays digital.

Things I had to choose because the paper does not state them (all are flags / constants below):
  - simplified 2-joint forward kinematics (paper uses a full Denavit-Hartenberg model of the ED-Scorbot)
  - target velocity scale (--vel_rms), readout filter, learning-signal decay, weight initialisation
  - inner learning rate: default 0.01 instead of the paper's 1e-4 (alpha is redundant with the scale of the LSG
    output weights; a larger value just makes a short training run converge faster)

Usage:
  python eprop_l2l.py --out runs/eprop --iters 6000
  python eprop_l2l.py --out runs/eprop --eval_only
Smoke test (CPU ok):  python eprop_l2l.py --out runs/smoke --iters 3 --batch 4 --n_trainee 50 --n_lsg 100 --eval_n 8 --fresh
"""
import argparse
import json
import math
import os
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------------------------------------------ constants (paper values where given)
T_STEPS = 250                 # ms, 1 ms time step
TAU_M, REF, LAM = 20.0, 5, 0.3        # membrane time constant, refractory period, pseudo-derivative dampening
TAU_A, BETA = 600.0, 1.6              # ALIF adaptation
VTH_T, VTH_L = 0.6, 1.3               # thresholds: trainee, LSG
F_T, F_L = 0.020, 0.010               # target firing rates in kHz (= spikes / ms): 20 Hz trainee, 10 Hz LSG
REG_EPS = 0.25
KAPPA = 0.95                          # readout low-pass (assumption)
ALPHA_E = math.exp(-1 / TAU_M)        # learning-signal decay (assumption)
TH0 = (0.0, 0.8)                      # initial joint angles of base / shoulder [rad] (assumption)
N_BINS = 16


# ------------------------------------------------------------------ spiking neuron utilities
class SpikeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.save_for_backward(x)
        ctx.lam = lam
        return (x >= 0).float()

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g * ctx.lam * torch.clamp(1 - x.abs(), min=0), None


spike = SpikeFn.apply


def mv(W, x):
    """x: [B, n]; W: [N, n] (shared) or [B, N, n] (one weight matrix per trajectory)."""
    return x @ W.t() if W.dim() == 2 else torch.bmm(W, x.unsqueeze(-1)).squeeze(-1)


def run_snn(w_in, w_rec, x_seq, vth, alif=None):
    """Simulate LIF (+ALIF where alif==1) neurons. x_seq: [T, B, n_in]. Returns spikes and
    pseudo-derivatives, both [T, B, N]. w_rec must already have a zero diagonal."""
    T, B, _ = x_seq.shape
    N = w_rec.shape[-1]
    gam, rho = math.exp(-1 / TAU_M), math.exp(-1 / TAU_A)
    v = x_seq.new_zeros(B, N)
    z, a, refc = v.clone(), v.clone(), v.clone()
    zs, hs = [], []
    for t in range(T):
        v = gam * v + mv(w_rec, z) + mv(w_in, x_seq[t]) - z * vth          # Eq. (12)
        thr = vth if alif is None else vth + BETA * a * alif                # Eqs. (17)
        pre = (v - thr) / vth
        z = spike(pre, LAM) * (refc <= 0).float()                            # Eq. (13) + refractory period
        h = LAM * torch.clamp(1 - pre.abs(), min=0)                          # pseudo-derivative
        if alif is not None:
            a = rho * a + z                                                  # Eq. (18)
        refc = torch.where(z > 0, torch.full_like(refc, float(REF)), (refc - 1).clamp(min=0))
        zs.append(z)
        hs.append(h)
    return torch.stack(zs), torch.stack(hs)


_G = {}


def lowpass(seq, gam):
    """Causal exponential filter along time: out[t] = sum_{s<=t} gam^(t-s) seq[s].  seq: [T, B, n]."""
    T = seq.shape[0]
    key = (T, round(gam, 8), seq.device)
    if key not in _G:
        i = torch.arange(T, device=seq.device)
        d = (i[:, None] - i[None, :])
        _G[key] = torch.where(d >= 0, gam ** d.clamp(min=0).float(), torch.zeros(()).to(seq.device))
    return torch.einsum("ts,sbn->tbn", _G[key], seq)


# ------------------------------------------------------------------ robot arm + tasks
def fk(ang, a1=0.05, L=0.65, d1=0.36):
    """Simplified forward kinematics (metres). ang[...,0]=base, ang[...,1]=shoulder.  ASSUMPTION: not the
    paper's Denavit-Hartenberg model; the wrist/elbow joints are treated as one rigid link of length L."""
    th1, th2 = ang[..., 0], ang[..., 1]
    rho = a1 + L * torch.cos(th2)
    return torch.stack([rho * torch.cos(th1), rho * torch.sin(th1), d1 + L * torch.sin(th2)], -1)


def trajectory(phi):
    """phi: angular velocities [T, B, 2] in rad/s -> end-effector positions [T, B, 3] in metres."""
    th0 = torch.tensor(TH0, device=phi.device)
    return fk(th0 + torch.cumsum(phi, 0) * 1e-3)


class TaskGen:
    """Target velocities = smoothed Wiener process (Hann window, M=120), rescaled to a fixed RMS."""

    def __init__(self, dev, vel_rms, M=120, sigma=0.3):
        self.dev, self.M, self.sigma = dev, M, sigma
        n = torch.arange(M, device=dev).float()
        w = 0.5 - 0.5 * torch.cos(2 * math.pi * n / (M - 1))
        self.win = (w / w.sum())[None, None, :]
        raw = self._raw(2048, None)
        self.scale = vel_rms / raw.pow(2).mean().sqrt()
        pos = trajectory((raw * self.scale).permute(2, 0, 1)).reshape(-1, 3)
        q = torch.tensor([0.001, 0.999], device=dev)
        self.lo = torch.quantile(pos, q[0], dim=0)
        self.hi = torch.quantile(pos, q[1], dim=0)
        clock = torch.zeros(T_STEPS, 5, device=dev)
        for k in range(5):
            for t in range(50 * k, 50 * (k + 1), 10):          # 100 Hz regular firing, 50 ms per neuron
                clock[t, k] = 1.0
        self.clock = clock

    def _raw(self, B, gen):
        inc = torch.randn(B * 2, T_STEPS, device=self.dev, generator=gen) * self.sigma
        W = torch.cumsum(inc, -1)
        sm = F.conv1d(W[:, None, :], self.win, padding=self.M // 2)[:, 0, :T_STEPS]
        return sm.reshape(B, 2, T_STEPS)

    def sample(self, B, gen=None):
        vel = (self._raw(B, gen) * self.scale).permute(2, 0, 1).contiguous()           # [T, B, 2]
        pos = trajectory(vel)                                                          # [T, B, 3]
        idx = ((pos - self.lo) / (self.hi - self.lo) * N_BINS).floor().clamp(0, N_BINS - 1).long()
        onehot = F.one_hot(idx, N_BINS).float().reshape(T_STEPS, B, 3 * N_BINS)
        spikes = (torch.rand(T_STEPS, B, 3 * N_BINS, device=self.dev, generator=gen) < 0.1).float()   # 100 Hz
        return vel, pos, onehot * spikes


# ------------------------------------------------------------------ model
class Model(nn.Module):
    def __init__(self, nt=250, nl=800, g_in=1.0, g_rec=1.0):
        super().__init__()
        self.nt, self.nl = nt, nl
        self.t_in = nn.Parameter(torch.randn(nt, 5) / math.sqrt(5) * g_in)
        self.t_rec = nn.Parameter(torch.randn(nt, nt) / math.sqrt(nt) * g_rec)
        self.t_out = nn.Parameter(torch.randn(2, nt) / math.sqrt(nt) * 0.1)
        self.l_in = nn.Parameter(torch.randn(nl, 5 + 3 * N_BINS) / math.sqrt(5 + 3 * N_BINS) * g_in)
        self.l_rec = nn.Parameter(torch.randn(nl, nl) / math.sqrt(nl) * g_rec)
        self.l_out = nn.Parameter(torch.randn(nt, nl) / math.sqrt(nl))
        self.register_buffer("alif", (torch.arange(nl) < int(0.3 * nl)).float())
        self.register_buffer("mask_t", 1 - torch.eye(nt))
        self.register_buffer("mask_l", 1 - torch.eye(nl))


def one_shot(m, clock, x_tgt, inner_lr, prog=None):
    """One-shot adaptation. clock [T,5], x_tgt [T,B,48] (target-trajectory spikes for the LSG).
    prog(w, per_sample) = how a weight tensor looks after being programmed on hardware (None = ideal)."""
    T, B, _ = x_tgt.shape
    t_in, t_rec = m.t_in, m.t_rec
    if prog is not None:
        t_in, t_rec = prog(t_in, False), prog(t_rec, False)
    g_m, g_k, g_e = math.exp(-1 / TAU_M), KAPPA, ALPHA_E

    # pass 1: trainee with the shared initial weights (the clock input is the same for every trajectory)
    xc1 = clock[:, None, :]
    z1, h1 = run_snn(t_in, t_rec * m.mask_t, xc1, VTH_T)
    eps_rec = lowpass(z1, g_m)[:, 0]                       # eligibility-trace presynaptic part [T, N]
    eps_in = lowpass(xc1, g_m)[:, 0]                       # [T, 5]
    phi_pre = lowpass(z1, g_k)[:, 0] @ m.t_out.t()         # output before the update [T, 2]

    # LSG: sees clock + target trajectory, emits learning signals
    xl = torch.cat([clock[:, None, :].expand(T, B, 5), x_tgt], -1)
    zl, _ = run_snn(m.l_in, m.l_rec * m.mask_l, xl, VTH_L, alif=m.alif)
    Lsig = lowpass(zl @ m.l_out.t(), g_e)                  # [T, B, N_trainee]   (Eq. 16)
    A = Lsig * h1                                          # L_j^t * h_j^t
    d_rec = torch.einsum("tbj,ti->bji", A, eps_rec)        # sum_t L e   (Eq. 14)
    d_in = torch.einsum("tbj,ti->bji", A, eps_in)          # (Eq. 15)
    rec_t = t_rec.unsqueeze(0) - inner_lr * d_rec          # target weights of the single update
    in_t = t_in.unsqueeze(0) - inner_lr * d_in
    if prog is not None:
        rec_t, in_t = prog(rec_t, True), prog(in_t, True)  # re-programmed with fresh noise / quantization

    # pass 2: trainee with the updated weights, one weight set per trajectory
    xc = clock[:, None, :].expand(T, B, 5)
    z2, _ = run_snn(in_t, rec_t * m.mask_t, xc, VTH_T)
    phi = lowpass(z2, g_k) @ m.t_out.t()                   # [T, B, 2]
    return phi, phi_pre, z1, z2, zl


def compute_loss(phi, z1, z2, zl, vel, pos, w_pos):
    pos_hat = trajectory(phi)
    l_pos = 0.5 * (((pos_hat - pos) * 10) ** 2).sum(-1).mean()        # positions in units of 10 cm
    l_vel = 0.5 * ((phi - vel) ** 2).sum(-1).mean()
    reg = lambda z, f: REG_EPS * ((z.mean(0) - f) ** 2).sum(-1).mean()
    l_reg = reg(z2, F_T) + reg(z1, F_T) + reg(zl, F_L)
    return w_pos * l_pos + l_vel + l_reg, (l_pos.item(), l_vel.item(), l_reg.item())


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def evaluate(m, test, inner_lr, clock, prog_factory=None, chunk=1000):
    # chunk >= number of test trajectories, so one simulated chip = one static weight programming
    vel, pos, xt = test
    B = vel.shape[1]
    rv, rp, rpre = [], [], []
    for i in range(0, B, chunk):
        sl = slice(i, i + chunk)
        prog = prog_factory() if prog_factory is not None else None
        phi, phi_pre, *_ = one_shot(m, clock, xt[:, sl], inner_lr, prog)
        rv.append(((phi - vel[:, sl]) ** 2).mean(0).sqrt())                           # [b, 2] rad/s
        rp.append(((trajectory(phi) - pos[:, sl]) ** 2).sum(-1).mean(0).sqrt() * 100)  # [b]  cm
        rpre.append(((phi_pre[:, None, :] - vel[:, sl]) ** 2).mean(0).sqrt())
    return torch.cat(rv).cpu().numpy(), torch.cat(rp).cpu().numpy(), torch.cat(rpre).cpu().numpy()


def fmt(a):
    return f"{a.mean():.4f} +/- {a.std():.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/eprop")
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=90)
    ap.add_argument("--n_trainee", type=int, default=250)
    ap.add_argument("--n_lsg", type=int, default=800)
    ap.add_argument("--inner_lr", type=float, default=0.01)
    ap.add_argument("--lr", type=float, default=0.0015)
    ap.add_argument("--w_pos", type=float, default=1.0)
    ap.add_argument("--vel_rms", type=float, default=0.5, help="RMS of target angular velocities [rad/s]")
    ap.add_argument("--clip", type=float, default=5.0)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--eval_n", type=int, default=200)
    ap.add_argument("--ckpt_every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--t_inf", default="0,86400,31536000", help="seconds, comma list (PCM drift time)")
    ap.add_argument("--prog_scale", type=float, default=1.0)
    ap.add_argument("--n_chips", type=int, default=5)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    print(f"device {dev}")

    gen_task = TaskGen(dev, args.vel_rms)
    clock = gen_task.clock
    test_gen = torch.Generator(device=dev).manual_seed(1234)
    test = gen_task.sample(args.eval_n, test_gen)                      # fixed test trajectories
    base_rms = test[0].pow(2).mean(0).sqrt().cpu().numpy()             # RMSE of the trivial "do nothing" output

    m = Model(args.n_trainee, args.n_lsg).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, 500, 0.99)
    ck_path = os.path.join(args.out, "ckpt.pt")
    hist, start = [], 1
    if os.path.exists(ck_path) and not args.fresh:
        ck = torch.load(ck_path, map_location=dev)
        m.load_state_dict(ck["m"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        hist, start = ck["hist"], ck["it"] + 1
        print(f"resumed from iteration {ck['it']}")

    if not args.eval_only:
        t0 = time.time()
        for it in range(start, args.iters + 1):
            vel, pos, xt = gen_task.sample(args.batch)
            phi, phi_pre, z1, z2, zl = one_shot(m, clock, xt, args.inner_lr)
            loss, parts = compute_loss(phi, z1, z2, zl, vel, pos, args.w_pos)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(m.parameters(), args.clip)
            opt.step(); sched.step()
            hist.append({"it": it, "loss": loss.item(), "pos": parts[0], "vel": parts[1], "reg": parts[2]})
            if it % 50 == 0 or it == 1:
                print(f"it {it:6d}/{args.iters} | loss {loss.item():.4f} (pos {parts[0]:.4f} vel {parts[1]:.4f} "
                      f"reg {parts[2]:.4f}) | rate trainee {1000*z2.mean().item():.1f} Hz lsg {1000*zl.mean().item():.1f} Hz "
                      f"| gnorm {gn:.2f} | {(time.time()-t0)/60:.1f} min")
            if it % args.eval_every == 0 or it == args.iters:
                m.eval()
                rv, rp, rpre = evaluate(m, test, args.inner_lr, clock)
                print(f"   [monitor] velocity RMSE after one-shot update {rv.mean():.4f} rad/s "
                      f"(before update {rpre.mean():.4f}, do-nothing baseline {base_rms.mean():.4f}) | "
                      f"trajectory RMSE {rp.mean():.2f} cm")
                hist[-1]["test_vel_rmse"] = float(rv.mean())
            if it % args.ckpt_every == 0 or it == args.iters:
                torch.save({"m": m.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "it": it, "hist": hist}, ck_path)
        json.dump(hist, open(os.path.join(args.out, "history.json"), "w"))

    # ---------------------------------------------------------------- final evaluation suite
    from maml_omniglot import quant
    from pcm_eval import pcm_weight
    m.eval()
    rows = {}

    def report(name, runs):
        rv = np.stack([r[0] for r in runs]); rp = np.stack([r[1] for r in runs])        # [chips, B, 2], [chips, B]
        chip_v = rv.mean(1)                                                              # [chips, 2]
        row = {"vel_rmse_base_rad_s": chip_v[:, 0].mean().item(), "vel_rmse_shoulder_rad_s": chip_v[:, 1].mean().item(),
               "traj_rmse_cm": rp.mean().item(), "traj_rmse_cm_chip_std": rp.mean(1).std().item() if len(runs) > 1 else 0.0,
               "vel_rmse_chip_std": chip_v.mean(1).std().item() if len(runs) > 1 else 0.0}
        rows[name] = row
        print(f"{name:42s} vel RMSE base {row['vel_rmse_base_rad_s']:.4f} | shoulder {row['vel_rmse_shoulder_rad_s']:.4f} rad/s"
              f" (chip-std {row['vel_rmse_chip_std']:.4f}) | trajectory {row['traj_rmse_cm']:.2f} cm")

    print("\nreference: 'do nothing' (zero output) velocity RMSE = "
          f"base {base_rms[:, 0].mean():.4f} | shoulder {base_rms[:, 1].mean():.4f} rad/s")
    rv, rp, rpre = evaluate(m, test, args.inner_lr, clock)
    print(f"before the update (no adaptation):          velocity RMSE {rpre.mean():.4f} rad/s")
    print(f"\n--- one-shot adaptation, {args.eval_n} unseen target trajectories ---")
    report("software 32-bit", [(rv, rp)])

    def q_factory():
        return lambda w, ps: quant(w, args.bits, stochastic=ps, dims=(-2, -1) if ps else None)
    rv, rp, _ = evaluate(m, test, args.inner_lr, clock, q_factory)
    report(f"{args.bits}-bit post-training quantization", [(rv, rp)])

    for t in [float(x) for x in args.t_inf.split(",")]:
        cfg = SimpleNamespace(prog_scale=args.prog_scale, read_scale=1.0, drift_scale=1.0, drift_comp=True)
        runs = []
        for c in range(args.n_chips):
            torch.manual_seed(1000 + c)
            fac = lambda: (lambda w, ps: pcm_weight(w, cfg, 0.0 if ps else t, dims=(-2, -1) if ps else None))
            r = evaluate(m, test, args.inner_lr, clock, fac)
            runs.append((r[0], r[1]))
        report(f"PCM-like noise x{args.prog_scale:g}, t={t:g}s ({args.n_chips} chips)", runs)
    json.dump({"args": vars(args), "rows": rows, "do_nothing_vel_rmse": base_rms.mean(0).tolist()},
              open(os.path.join(args.out, "eval.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
