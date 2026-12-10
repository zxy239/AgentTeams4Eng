"""Trusted toy cost meter (task package; runs outside the candidate sandbox on the fixed cost hardware).

Times the candidate's predict entry end to end: ``bash -c "$RSI_PREDICT_CMD"`` (the orchestrator builds that command
and wraps it in the sandbox), ``--warmup`` + ``--repeats`` times, over the images in ``--images``. Writes
``{infer_s_per_img_mean, infer_s_per_img_median, peak_mem_gb, device, n_images, repeats}`` atomically to ``--out``.
"""
import argparse
import json
import os
import resource
import shutil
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
            return p.stdout.strip().splitlines()[0]
    return "cpu"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    a = ap.parse_args()
    cmd = os.environ.get("RSI_PREDICT_CMD")
    if not cmd:
        print("cost_meter: RSI_PREDICT_CMD is not set", file=sys.stderr)
        return 2
    n = len([f for f in os.listdir(a.images) if f.endswith(".txt")]) if os.path.isdir(a.images) else 0
    if n == 0:
        print(f"cost_meter: no images in {a.images}", file=sys.stderr)
        return 2
    per_img = []
    for i in range(a.warmup + a.repeats):
        t0 = time.perf_counter()
        subprocess.run(["bash", "-c", cmd], check=True)
        dt = time.perf_counter() - t0
        if i >= a.warmup:
            per_img.append(dt / n)
    peak_gb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / (1024.0 ** 2)   # ru_maxrss is in KiB
    res = {"infer_s_per_img_mean": statistics.fmean(per_img), "infer_s_per_img_median": statistics.median(per_img),
           "peak_mem_gb": round(peak_gb, 4), "device": device(), "n_images": n, "repeats": a.repeats}
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(a.out)), prefix=".cost.", suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(res, f)
    os.replace(tmp, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
