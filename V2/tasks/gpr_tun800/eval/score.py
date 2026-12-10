"""GPR Tun-800 scoring, exactly as the benchmark author's code (reproduce/evaluate_from_raw.py, train_d1b1.py):
SSIM with an 11 x 11 uniform window (avg_pool2d, zero padding), K1 = 0.01, K2 = 0.03, L = 1, on the 256 x 256
B-scans in [0, 1]; MSE. Both averaged over batches of 32 in the split-file order (the paper's numbers), plus the
per-sample SSIM (paired checks)."""
import numpy as np
import torch
import torch.nn.functional as F


def ssim_map(p, t, win=11):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    pad = win // 2
    mp, mt = F.avg_pool2d(p, win, 1, pad), F.avg_pool2d(t, win, 1, pad)
    sp = F.avg_pool2d(p ** 2, win, 1, pad) - mp ** 2
    st = F.avg_pool2d(t ** 2, win, 1, pad) - mt ** 2
    spt = F.avg_pool2d(p * t, win, 1, pad) - mp * mt
    return (2 * mp * mt + C1) * (2 * spt + C2) / ((mp ** 2 + mt ** 2 + C1) * (sp + st + C2))


def score(pred: np.ndarray, target: np.ndarray, bs: int = 32) -> dict:
    """pred, target: (N, 256, 256) float arrays in the split order."""
    p = torch.from_numpy(np.asarray(pred, dtype=np.float32))[:, None]
    t = torch.from_numpy(np.asarray(target, dtype=np.float32))[:, None]
    s_b, m_b, per = [], [], []
    with torch.no_grad():
        for i in range(0, len(p), bs):
            sm = ssim_map(p[i:i + bs], t[i:i + bs])
            s_b.append(sm.mean().item())
            m_b.append(F.mse_loss(p[i:i + bs], t[i:i + bs]).item())
            per += sm.mean((1, 2, 3)).tolist()
    return {"ssim": float(np.mean(s_b)), "mse": float(np.mean(m_b)), "ssim_per_sample": per}
