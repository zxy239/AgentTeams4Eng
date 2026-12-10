"""Plain baseline for the GPR forward surrogate (no task-specific tricks): geometry (eps_r, sigma) -> B-scan.

A standard 4-level U-Net (two 3x3 conv + BatchNorm + ReLU per level, max-pool down, transposed-conv up, skip
connections, sigmoid output) on the two input channels standardised with the training-set mean and std. MSE loss,
Adam, batch size 16, until the val SSIM (the task's metric, computed here only to pick the epoch and to stop) has not
improved for `patience` epochs, or a safety time cap inside the job limit. The checkpoint with the best val SSIM is
kept.

Contract: python main.py --seed S --fidelity full [--dry-run]
  reads $RSI_DATA_VIEW/{train,val,test}/geometry/<sid>.npy, $RSI_DATA_VIEW/{train,val}/bscan/<sid>.npy and
  $RSI_DATA_VIEW/splits.json; writes $RSI_OUTPUTS/pred/val.npy and pred/test.npy ((N,256,256) float32, rows in the
  splits.json order), run_info_seed{S}.json, the model to $RSI_OUTPUTS/model/ (weights + forward.pt, the TorchScript
  export raw [eps_r, sigma] (B,2,256,256) -> B-scan (B,256,256) that the cost meter times), the learning curve to
  $RSI_OUTPUTS/metrics.jsonl; stops cleanly when $RSI_OUTPUTS/STOP appears. Every knob is in config.yaml.
python main.py --predict-only
  loads the model from $RSI_TRAIN_OUTPUTS/model/ (else $RSI_OUTPUTS/model/) and writes pred/val.npy, pred/test.npy.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np            # noqa: E402
import torch                  # noqa: E402
import torch.nn as nn         # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml                   # noqa: E402

HERE = Path(__file__).resolve().parent
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T0 = time.time()


def view():
    return Path(os.environ.get("RSI_DATA_VIEW") or "data_view")


def outputs():
    out = Path(os.environ.get("RSI_OUTPUTS") or "outputs")
    out.mkdir(parents=True, exist_ok=True)
    return out


def load_split(split, with_target):
    ids = json.load(open(view() / "splits.json"))[split]
    x = np.stack([np.load(view() / split / "geometry" / f"{s}.npy") for s in ids]).astype(np.float32)
    y = np.stack([np.load(view() / split / "bscan" / f"{s}.npy") for s in ids]).astype(np.float32) \
        if with_target else None
    return ids, x, y


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, cin=2, width=32, levels=4):
        super().__init__()
        ch = [width * 2 ** k for k in range(levels + 1)]
        self.down = nn.ModuleList([block(cin, ch[0])] + [block(ch[k], ch[k + 1]) for k in range(levels)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[k + 1], ch[k], 2, stride=2) for k in reversed(range(levels))])
        self.dec = nn.ModuleList([block(2 * ch[k], ch[k]) for k in reversed(range(levels))])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for k, d in enumerate(self.down):
            x = d(x if k == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], 1))
        return torch.sigmoid(self.head(x))[:, 0]


def ssim(p, t, win=11):
    """Mean SSIM, 11x11 uniform window, K1 0.01, K2 0.03, L 1 (used only to pick the epoch)."""
    p, t = p[:, None], t[:, None]
    C1, C2, pad = 0.01 ** 2, 0.03 ** 2, win // 2
    mp, mt = F.avg_pool2d(p, win, 1, pad), F.avg_pool2d(t, win, 1, pad)
    sp = F.avg_pool2d(p * p, win, 1, pad) - mp ** 2
    st = F.avg_pool2d(t * t, win, 1, pad) - mt ** 2
    spt = F.avg_pool2d(p * t, win, 1, pad) - mp * mt
    return ((2 * mp * mt + C1) * (2 * spt + C2) / ((mp ** 2 + mt ** 2 + C1) * (sp + st + C2))).mean()


@torch.no_grad()
def predict(model, x, norm, bs=32):
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        xb = (torch.from_numpy(x[i:i + bs]).to(DEV) - norm[0]) / norm[1]
        out.append(model(xb).float().cpu().numpy())
    return np.concatenate(out).astype(np.float32)


class Forward(nn.Module):
    """Raw input -> B-scan, normalisation included (the exported, timed model)."""
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x):
        return self.model((x - self.mean) / self.std)


def export_forward(model, norm, out):
    fw = Forward(model, norm[0], norm[1]).to(DEV).eval()
    with torch.no_grad():
        ts = torch.jit.trace(fw, torch.zeros(1, 2, 256, 256, device=DEV))
    ts.save(str(out / "model" / "forward.pt"))


def save_preds(model, norm, out):
    (out / "pred").mkdir(parents=True, exist_ok=True)
    for split in ("val", "test"):
        _, x, _ = load_split(split, False)
        np.save(out / "pred" / f"{split}.npy", predict(model, x, norm))


def train(a, cfg):
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = outputs()
    _, xtr, ytr = load_split("train", True)
    _, xva, yva = load_split("val", True)
    if a.dry_run:
        xtr, ytr, xva, yva = xtr[:64], ytr[:64], xva[:32], yva[:32]
    mean = torch.tensor(xtr.mean((0, 2, 3)), device=DEV)[None, :, None, None]
    std = torch.tensor(xtr.std((0, 2, 3)) + 1e-12, device=DEV)[None, :, None, None]
    norm = (mean, std)
    model = UNet(2, cfg["width"], cfg["levels"]).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    cap_s = 60 * (2 if a.dry_run else cfg["time_cap_min"])
    best, best_ep, step = -1.0, -1, 0
    yva_t = torch.from_numpy(yva)
    (out / "model").mkdir(parents=True, exist_ok=True)
    ep = -1
    while True:
        ep += 1
        model.train()
        perm = np.random.permutation(len(xtr))
        for i in range(0, len(perm), cfg["batch_size"]):
            j = perm[i:i + cfg["batch_size"]]
            xb = (torch.from_numpy(xtr[j]).to(DEV) - mean) / std
            loss = F.mse_loss(model(xb), torch.from_numpy(ytr[j]).to(DEV))
            opt.zero_grad(); loss.backward(); opt.step()
            step += 1
        v = ssim(torch.from_numpy(predict(model, xva, norm)), yva_t).item()
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps({"step": ep, "split": "train", "metric": "loss", "value": loss.item()}) + "\n")
        if v > best:
            best, best_ep = v, ep
            torch.save({"state": model.state_dict(), "mean": mean.cpu(), "std": std.cpu()}, out / "model" / "model.pt")
        stop = (out / "STOP").exists() or time.time() - T0 > cap_s or a.dry_run or ep - best_ep >= cfg["patience"]
        print(f"epoch {ep} loss {loss.item():.5f} val_ssim {v:.4f} best {best:.4f}@{best_ep} "
              f"{(time.time() - T0) / 60:.1f} min", flush=True)
        if stop:
            break
    json.dump({"width": cfg["width"], "levels": cfg["levels"]}, open(out / "model" / "meta.json", "w"))
    model, norm = load_model(out / "model")
    export_forward(model, norm, out)
    save_preds(model, norm, out)
    json.dump({"gpu": torch.cuda.get_device_name(0) if DEV.type == "cuda" else "cpu", "seed": a.seed,
               "epochs_run": ep + 1, "best_epoch": best_ep, "best_val_ssim_own": best,
               "train_minutes": (time.time() - T0) / 60,
               "params": sum(p.numel() for p in model.parameters())},
              open(out / "pred" / f"run_info_seed{a.seed}.json", "w"), indent=1)


def load_model(src):
    meta = json.load(open(src / "meta.json"))
    ck = torch.load(src / "model.pt", map_location=DEV)
    model = UNet(2, meta["width"], meta["levels"]).to(DEV)
    model.load_state_dict(ck["state"])
    return model, (ck["mean"].to(DEV), ck["std"].to(DEV))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fidelity", default="full")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--predict-only", action="store_true")
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    a = ap.parse_args()
    if a.predict_only:
        src = Path(os.environ.get("RSI_TRAIN_OUTPUTS") or os.environ.get("RSI_OUTPUTS") or "outputs") / "model"
        model, norm = load_model(src)
        save_preds(model, norm, outputs())
        return
    train(a, yaml.safe_load(open(a.config)))


if __name__ == "__main__":
    main()
