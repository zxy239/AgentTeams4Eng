"""Plain parametric PINN baseline for the circular tunnel lining problem, with the task's given preprocessing and
output scaling and nothing else (no task-specific tricks beyond those).

One MLP maps (cos 2theta, six parameters scaled to [-1, 1], E_s on a log scale) to (z1..z4); the outputs are
u_r = s_u z1, u_t = sin(2 theta) s_u z2, N = s_N z3, M = s_M z4 with the task's per-case linear-spring scales (per metre,
times B for ring-width totals). Loss: the two ring equilibrium residuals divided by B p0, plus the two section laws
(N = E_l A eps, M = E_l I kappa) divided by the output scales, on fresh uniform random collocation points every step.
Units inside: m, MPa, MN (ring-width totals); outputs per metre of tunnel width.
Training: Adam, float64, until the step budget or the time cap of the job's GPU (config.yaml minutes).

Contract: python main.py --seed S --fidelity full [--dry-run]
  reads the evaluation points from $RSI_DATA_VIEW/points/ (cases.csv, angles.csv), writes $RSI_OUTPUTS/pred/
  pred_seed{S}.csv and run_info_seed{S}.json, the trained weights to $RSI_OUTPUTS/model/, the loss curve to
  $RSI_OUTPUTS/metrics.jsonl; stops cleanly when $RSI_OUTPUTS/STOP appears. Every knob is in config.yaml.
python main.py --predict-only
  loads the trained model from $RSI_TRAIN_OUTPUTS/model/ (else $RSI_OUTPUTS/model/) and writes the prediction CSV to
  $RSI_OUTPUTS/pred/ (the cost meter times this pass).
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402
import torch                  # noqa: E402
import torch.nn as nn         # noqa: E402
import yaml                   # noqa: E402

HERE = Path(__file__).resolve().parent
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DT = torch.float64

# problem data (task brief); units m, MPa, MN
B, NU_S, C_COH, PHI, BETA = 2.0, 0.30, 0.005, 37 / 57.297, 2.0
NAMES = ["E_s", "sigma_v", "K0", "R_o", "t", "E_l"]
RANGES = {"E_s": (75.0, 300.0), "sigma_v": (0.25, 0.45), "K0": (0.40, 0.90), "R_o": (3.0, 6.0), "t": (0.30, 0.60),
          "E_l": (25.0, 40.0)}           # MPa, MPa, -, m, m, GPa


def data_view():
    return Path(os.environ.get("RSI_DATA_VIEW") or "data_view")


def outputs_dir():
    out = Path(os.environ.get("RSI_OUTPUTS") or "outputs")
    out.mkdir(parents=True, exist_ok=True)
    return out


def grad(f, x):
    return torch.autograd.grad(f, x, torch.ones_like(f), create_graph=True)[0]


def unit(n, v):
    lo, hi = RANGES[n]
    if n == "E_s":
        return 2 * (torch.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)) - 1
    return 2 * (v - lo) / (hi - lo) - 1


class Net(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        layers, d = [], 1 + len(NAMES)
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.Tanh()]
            d = width
        layers.append(nn.Linear(d, 4))
        self.f = nn.Sequential(*layers)

    def forward(self, th, P):
        z = self.f(torch.cat([torch.cos(2 * th)] + [unit(n, P[n]) for n in NAMES], 1))
        su, sN, sM = scales(P)
        return (su * z[:, :1], torch.sin(2 * th) * su * z[:, 1:2], B * sN * z[:, 2:3], B * sM * z[:, 3:4])


def springs(P):
    sv = P["sigma_v"]
    sh = P["K0"] * sv
    dconf = 0.5 * (sh + sv) * NU_S / (1 - NU_S)
    pn = 2 * C_COH * math.cos(PHI) / (1 - math.sin(PHI)) + (1 + math.sin(PHI)) / (1 - math.sin(PHI)) * dconf
    ps = 0.5 * (sh + sv) * math.tan(PHI)
    hn = BETA * P["E_s"] / ((1 + NU_S) * P["R_o"])
    f = torch.sqrt(sv**2 + sh**2)
    chi = f / (pn * torch.log(pn**2 / (pn - f)))
    return sh, pn, ps, hn, hn / 3, chi


def scales(P):
    """The task's per-case output scales (per metre): closed-form ring solution on linear springs k = chi h."""
    sh, pn, ps, hn, hs, chi = springs(P)
    R, El, t = P["R_o"], P["E_l"] * 1e3, P["t"]
    EA, EI = El * t, El * t**3 / 12
    kn, ks = chi * hn, chi * hs
    p0, p2 = 0.5 * (P["sigma_v"] + sh), 0.5 * (P["sigma_v"] - sh)
    a0 = -p0 / (EA / R**2 + kn)
    A11 = EA / R**2 + 16 * EI / R**4 + kn
    A12 = 2 * EA / R**2 + 8 * EI / R**4
    A22 = 4 * EA / R**2 + 4 * EI / R**4 + ks
    det = A11 * A22 - A12 * A12
    a2 = (-A22 * p2 - A12 * p2) / det
    b2 = (A12 * p2 + A11 * p2) / det
    su = a0.abs() + a2.abs()
    sN = EA / R * (a0.abs() + (a2 + 2 * b2).abs())
    sM = torch.maximum(EI / R**2 * (2 * b2 + 4 * a2).abs(), 1e-3 * sN * t)
    return su, sN, sM


def fields(net, th, P, residuals=True):
    """u_r, u_t (m), N, M (ring-width totals, MN, MN m), the two equilibrium residuals (MN/m) and the two section-law
    residuals scaled by the output scales."""
    ur, ut, N, M = net(th, P)
    if not residuals:
        return ur, ut, N, M, None, None, None, None
    R, El = P["R_o"], P["E_l"] * 1e3
    A, I = B * P["t"], B * P["t"] ** 3 / 12
    ur1, ut1 = grad(ur, th), grad(ut, th)
    ur2 = grad(ur1, th)
    _, sN, sM = scales(P)
    cn = (N - El * A * (ut1 + ur) / R) / (B * sN)
    cm = (M - El * I * (ut1 - ur2) / R**2) / (B * sM)
    sh, pn, ps, hn, hs, chi = springs(P)
    rn = chi * pn * torch.log(1 + hn * torch.clamp(ur, min=0) / pn)
    rs = chi * ps * torch.sign(ut) * torch.log(1 + hs * torch.abs(ut) / ps)
    s, c = torch.sin(th), torch.cos(th)
    qr = B * (-sh * s**2 - P["sigma_v"] * c**2 - rn)
    qt = B * ((P["sigma_v"] - sh) * s * c - rs)
    N1, M1 = grad(N, th), grad(M, th)
    M2 = grad(M1, th)
    q0 = B * 0.5 * (P["sigma_v"] + sh)
    return ur, ut, N, M, (N / R - M2 / R**2 - qr) / q0, (-N1 / R - M1 / R**2 - qt) / q0, cn, cm


def sample(n_p, n_th, gen):
    P = {}
    rows = []
    while sum(len(r[0]) for r in rows) < n_p:
        u = torch.rand(4 * n_p, len(NAMES), generator=gen, dtype=DT)
        vals = {n: RANGES[n][0] + u[:, j] * (RANGES[n][1] - RANGES[n][0]) for j, n in enumerate(NAMES)}
        ok = vals["t"] / (vals["R_o"] - vals["t"] / 2) <= 0.15
        rows.append([vals[n][ok] for n in NAMES])
    cols = [torch.cat([r[j] for r in rows])[:n_p] for j in range(len(NAMES))]
    th = (2 * math.pi * torch.rand(n_p, n_th, generator=gen, dtype=DT)).reshape(-1, 1).to(DEV).requires_grad_(True)
    for j, n in enumerate(NAMES):
        P[n] = cols[j].repeat_interleave(n_th).reshape(-1, 1).to(DEV)
    return th, P


def write_predictions(net, seed, out):
    pts = data_view() / "points"
    cases = pd.read_csv(pts / "cases.csv")
    ang = pd.read_csv(pts / "angles.csv").theta_deg.to_numpy()
    rows = []
    for _, c in cases.iterrows():
        th = torch.tensor(np.radians(ang), dtype=DT, device=DEV).reshape(-1, 1).requires_grad_(True)
        P = {n: torch.full_like(th, float(c[n])).detach() for n in NAMES}
        ur, ut, N, M, _, _, _, _ = fields(net, th, P, residuals=False)
        rows.append(pd.DataFrame({"case": c.case, "theta_deg": ang, "u_r": ur.detach().cpu().numpy().ravel() * 1e3,
                                  "u_t": ut.detach().cpu().numpy().ravel() * 1e3,
                                  "N": N.detach().cpu().numpy().ravel() / B, "M": M.detach().cpu().numpy().ravel() / B}))
    (out / "pred").mkdir(exist_ok=True)
    pd.concat(rows).to_csv(out / "pred" / f"pred_seed{seed}.csv", index=False, float_format="%.10e")


def predict_only():
    out = outputs_dir()
    src = Path(os.environ.get("RSI_TRAIN_OUTPUTS") or out) / "model"
    meta = json.load(open(src / "meta.json"))
    net = Net(meta["width"], meta["depth"]).to(DEV).to(DT)
    net.load_state_dict(torch.load(src / "net.pt", map_location=DEV))
    write_predictions(net, meta["seed"], out)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fidelity", choices=["full"], default="full")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--predict-only", action="store_true")
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    a = ap.parse_args()
    torch.set_default_dtype(DT)
    if a.predict_only:
        return predict_only()
    cfg = yaml.safe_load(open(a.config))
    seed = int(cfg["base_seed"]) + a.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    out = outputs_dir()
    (out / "model").mkdir(exist_ok=True)
    dry = a.dry_run
    steps = cfg["dry_run"]["steps"] if dry else cfg["adam_steps"]
    n_p = cfg["dry_run"]["n_params"] if dry else cfg["n_params"]
    n_th = cfg["dry_run"]["n_theta"] if dry else cfg["n_theta"]
    name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    kind = "v100" if "V100" in name else "mig" if "MIG" in name else "other"
    cap = (cfg["dry_run"]["minutes"] if dry else cfg["minutes"][kind]) * 60
    net = Net(cfg["width"], cfg["depth"]).to(DEV).to(DT)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], foreach=False)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=cfg["lr_final_factor"] ** (1 / max(steps, 1)))
    gen = torch.Generator().manual_seed(seed)
    t0, it, last = time.time(), 0, float("nan")
    for it in range(steps):
        th, P = sample(n_p, n_th, gen)
        _, _, _, _, rr, rt, cn, cm = fields(net, th, P)
        loss = (rr**2).mean() + (rt**2).mean() + (cn**2).mean() + (cm**2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        last = loss.item()
        if it % cfg["log_every"] == 0:
            with open(out / "metrics.jsonl", "a") as f:
                f.write(json.dumps({"step": it, "split": "train", "metric": "loss", "value": last}) + "\n")
            print(f"it {it} loss {last:.3e} {(time.time() - t0) / 60:.1f} min", flush=True)
            if (out / "STOP").exists() or time.time() - t0 > cap:
                break
    minutes = (time.time() - t0) / 60
    torch.save(net.state_dict(), out / "model" / "net.pt")
    json.dump({"seed": a.seed, "width": cfg["width"], "depth": cfg["depth"]},
              open(out / "model" / "meta.json", "w"))
    write_predictions(net, a.seed, out)
    th, P = sample(256, 64, torch.Generator().manual_seed(12345))
    _, _, _, _, rr, rt, _, _ = fields(net, th, P)
    info = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "seed": a.seed,
            "torch": torch.__version__, "iterations": it + 1, "final_loss": last, "train_minutes": round(minutes, 2),
            "residual_rms_new_points_over_B_p0": [float(rr.detach().pow(2).mean().sqrt()),
                                                  float(rt.detach().pow(2).mean().sqrt())]}
    json.dump(info, open(out / "pred" / f"run_info_seed{a.seed}.json", "w"), indent=1)
    print("done", json.dumps(info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
