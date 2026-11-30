"""Trusted cost meter of the GPR Tun-800 task (task package, hidden; runs outside the candidate sandbox).

Inference cost as in the GPR4Net paper (user 2026-11-18): forward pass only, batch size 1, per case.
1. Runs the candidate's predict entry once (``bash -c "$RSI_PREDICT_CMD"``, sandboxed by the orchestrator) and requires
   pred/val.npy and pred/test.npy as regular files in ``--pred-dir`` (a working predict entry).
2. Loads the trained model's TorchScript export $RSI_TRAIN_OUTPUTS/model/forward.pt (torch.jit.load: TorchScript, no
   Python code of the candidate runs here). Input (B, 2, 256, 256) float32 raw [eps_r, sigma] on the GPU, output
   (B, 256, 256). It must reproduce the scored predictions ($RSI_TRAIN_OUTPUTS/pred/val.npy) on every val case
   within MAX_DIFF (max) and MEAN_DIFF (mean absolute difference); otherwise no cost.json is written (exit 4), so the timed model is the scored model.
3. Times forward-only passes at batch size 1 on the GPU-resident val inputs: WARMUP untimed passes, then PASSES timed
   passes over every val case (torch.cuda.synchronize before and after each). infer_s_per_img_mean = the median of the
   PASSES pass means (seconds per case).
Writes {infer_s_per_img_mean, infer_s_per_img_median, infer_s_per_img_std, device, n_images, max_abs_diff, ...}
atomically to ``--out``.
"""
import argparse
import json
import os
import resource
import shutil
import stat
import statistics
import subprocess
import sys
import tempfile
import time


def device() -> str:
    if shutil.which("nvidia-smi") and os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1"):
        p = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                           text=True)
        if p.returncode == 0 and p.stdout.strip():
            name = p.stdout.strip().splitlines()[0]
            q = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)   # MIG slice: name the profile
            mig = [ln.split()[1] for ln in q.stdout.splitlines() if ln.strip().startswith("MIG ")]
            return f"{name} MIG {mig[0]}" if mig else name
    return "cpu"


def read_list(path: str) -> list[str]:
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip()]


def prewarm(paths: list[str]) -> None:
    for p in paths:
        try:
            with open(p, "rb") as f:
                while f.read(64 << 20):
                    pass
        except OSError:
            pass


def clear_dir(path: str) -> None:
    """Remove ``path`` if it exists (a symlink is unlinked, never followed)."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(st.st_mode):
        shutil.rmtree(path)
    else:
        os.unlink(path)


def count_csv(pred_dir: str) -> int:
    """Number of the two scored prediction files present as regular, singly-linked, non-empty files."""
    try:
        fd = os.open(pred_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        return 0
    n = 0
    try:
        names = set(os.listdir(fd))
        for fn in ("val.npy", "test.npy"):
            if fn in names:
                st = os.stat(fn, dir_fd=fd, follow_symlinks=False)
                if stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_size > 0:
                    n += 1
    finally:
        os.close(fd)
    return n


MAX_DIFF = 1e-2      # B-scans in [0,1]; batch-1 vs batched TF32 convolutions differ by ~2e-3 (GPR4Net, smoke 2)
MEAN_DIFF = 1e-3
WARMUP = 20
PASSES = 3          # timed passes over the val cases; the cost is the median of the pass means (MIG timings vary)


def forward_timing(view: str, train_out: str) -> dict:
    import json as _json
    import numpy as np
    import torch
    ids = _json.load(open(os.path.join(view, "splits.json")))["val"]
    x = np.stack([np.load(os.path.join(view, "val", "geometry", f"{s}.npy"), allow_pickle=False) for s in ids])
    ref = np.load(os.path.join(train_out, "pred", "val.npy"), allow_pickle=False)
    dev = torch.device("cuda")
    m = torch.jit.load(os.path.join(train_out, "model", "forward.pt"), map_location=dev).eval()
    xs = [torch.from_numpy(x[i:i + 1].astype(np.float32)).to(dev) for i in range(len(x))]
    times, diff, adiff = [], 0.0, 0.0
    with torch.inference_mode():
        for i in range(WARMUP):
            m(xs[i % len(xs)])
        torch.cuda.synchronize()
        pass_means = []
        for k in range(PASSES):
            tk = []
            for i, xi in enumerate(xs):
                t0 = time.perf_counter()
                y = m(xi)
                torch.cuda.synchronize()
                tk.append(time.perf_counter() - t0)
                if k == 0:
                    d = (y.float().reshape(256, 256).cpu() - torch.from_numpy(ref[i])).abs()
                    diff, adiff = max(diff, float(d.max())), adiff + float(d.mean()) / len(xs)
            times += tk
            pass_means.append(sum(tk) / len(tk))
    return {"times": times, "pass_means": pass_means, "max_abs_diff": diff, "mean_abs_diff": adiff}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-dir", required=True)
    ap.add_argument("--pred-dir", required=True, help="where the predict entry writes the prediction CSVs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=0, help="untimed full passes before timing")
    ap.add_argument("--prewarm", nargs="*", default=[], help="files read once before timing (e.g. weights)")
    a = ap.parse_args()
    cmd = os.environ.get("RSI_PREDICT_CMD")
    if not cmd:
        print("cost_meter: RSI_PREDICT_CMD is not set", file=sys.stderr)
        return 2
    view = os.environ.get("RSI_DATA_VIEW") or os.path.join(a.task_dir, "data_view")
    train_out = os.environ.get("RSI_TRAIN_OUTPUTS")
    if not train_out:
        print("cost_meter: RSI_TRAIN_OUTPUTS is not set", file=sys.stderr)
        return 2
    prewarm([os.path.join(view, "val", "geometry", f) for f in sorted(os.listdir(os.path.join(view, "val", "geometry")))]
            + list(a.prewarm))
    clear_dir(a.pred_dir)
    t0 = time.perf_counter()
    subprocess.run(["bash", "-c", cmd], check=True)
    pass_s = round(time.perf_counter() - t0, 2)
    got = count_csv(a.pred_dir)
    if got < 2:
        print(f"cost_meter: the predict entry wrote {got}/2 prediction files to {a.pred_dir}; refusing to report a cost",
              file=sys.stderr)
        return 4
    try:
        ft = forward_timing(view, train_out)
    except Exception as e:
        print(f"cost_meter: model/forward.pt could not be timed: {type(e).__name__}: {str(e)[:300]}", file=sys.stderr)
        return 4
    if not (ft["max_abs_diff"] <= MAX_DIFF and ft["mean_abs_diff"] <= MEAN_DIFF):
        print(f"cost_meter: model/forward.pt differs from the scored val predictions (max {ft['max_abs_diff']:.3g} > "
              f"{MAX_DIFF} or mean {ft['mean_abs_diff']:.3g} > {MEAN_DIFF}); refusing to report a cost", file=sys.stderr)
        return 4
    per_img, n = ft["times"], len(ft["times"])
    peak_gb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / (1024.0 ** 2)   # ru_maxrss is in KiB
    res = {"infer_s_per_img_mean": statistics.median(ft["pass_means"]), "infer_s_per_img_median": statistics.median(per_img),
           "pass_means_s": [round(v, 6) for v in ft["pass_means"]],
           "infer_s_per_img_std": statistics.pstdev(per_img), "peak_mem_gb": round(peak_gb, 4), "device": device(),
           "n_images": n, "batch_size": 1, "warmup": WARMUP, "max_abs_diff": ft["max_abs_diff"], "mean_abs_diff": ft["mean_abs_diff"],
           "predict_pass_s": pass_s}
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(a.out)), prefix=".cost.", suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(res, f)
    os.replace(tmp, a.out)
    print("cost_meter:", json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
