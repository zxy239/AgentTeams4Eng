"""Trusted cost meter of the VHRM forward task (task package, hidden; runs outside the candidate sandbox).

Times the candidate's predict entry end to end: ``bash -c "$RSI_PREDICT_CMD"`` (built and sandboxed by the
orchestrator; it runs ``commands.predict`` with RSI_OUTPUTS=$RSI_PREDICT_OUT and the trained model in
$RSI_TRAIN_OUTPUTS). One pass = predicting every evaluation point of the task (45 cases x 400 angles) and writing the
prediction CSV, so the reported "per image" cost is the wall time of one full prediction pass (n_images = 1),
including process start and model loading. The pass must leave the regular CSV file in ``--pred-dir``; otherwise no
cost.json is written (exit 4). The pred dir is emptied (without following
symlinks) before every pass. Writes {infer_s_per_img_mean, infer_s_per_img_median, peak_mem_gb, device, n_images,
repeats, pass_s} atomically to ``--out``.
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
    """Number of distinct scored prediction files (one seed) present as regular, singly-linked, non-empty files."""
    try:
        fd = os.open(pred_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        return 0
    n = 0
    try:
        for kind in ("pred_seed",):
            for fn in os.listdir(fd):
                if fn.startswith(kind) and fn.endswith(".csv"):
                    st = os.stat(fn, dir_fd=fd, follow_symlinks=False)
                    if stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_size > 0:
                        n += 1
                        break
    finally:
        os.close(fd)
    return n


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
    n = 1
    pts = os.path.join(a.task_dir, "data_view", "points")
    prewarm([os.path.join(pts, f) for f in sorted(os.listdir(pts))] + list(a.prewarm))
    per_img, pass_s = [], []
    for i in range(a.warmup + a.repeats):
        clear_dir(a.pred_dir)
        t0 = time.perf_counter()
        subprocess.run(["bash", "-c", cmd], check=True)
        dt = time.perf_counter() - t0
        got = count_csv(a.pred_dir)
        if got < 1:
            print(f"cost_meter: pass {i} wrote {got}/1 prediction files to {a.pred_dir}; refusing to report a cost",
                  file=sys.stderr)
            return 4
        if i >= a.warmup:
            per_img.append(dt / n)
            pass_s.append(round(dt, 2))
    peak_gb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / (1024.0 ** 2)   # ru_maxrss is in KiB
    res = {"infer_s_per_img_mean": statistics.fmean(per_img), "infer_s_per_img_median": statistics.median(per_img),
           "peak_mem_gb": round(peak_gb, 4), "device": device(), "n_images": n, "repeats": a.repeats,
           "pass_s": pass_s}
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(a.out)), prefix=".cost.", suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(res, f)
    os.replace(tmp, a.out)
    print("cost_meter:", json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
