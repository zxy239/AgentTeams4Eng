"""Trusted evaluator of the GPR Tun-800 task (task package, hidden from agents; phase 2 of every train / dry-run job,
run outside the candidate sandbox).

Reads the candidate's predictions <outputs>/pred/val.npy and <outputs>/pred/test.npy: float arrays of shape
(N, 256, 256), rows in the order of the data view's splits.json. Scores them with score.py (the benchmark author's
SSIM and MSE, averaged over batches of 32 in that order) against the target B-scans.

Only val is scored (split "val": ssim = selection and reported metric, mse; per-sample SSIM as items), for every job,
as in the other tasks. Test is the paper's reporting split and is NOT scored here (user 2026-11-18: test is run once,
for the final model, after the run): the job only has to leave a well-formed test.npy, which eval/score_test.py
scores post hoc.
A missing, unreadable, wrongly shaped or non-finite array gives no score. For purpose "dryrun" the program only has
to finish; whatever is scored is reported, exit 0.
Prediction files are untrusted input: opened with O_NOFOLLOW, must be regular, singly linked files of at most
MAX_BYTES each, loaded with allow_pickle=False.

Output (atomic): {"scores": [{"split": "val", "metric": "ssim", "value": ...}, {... "mse" ...}],
                  "items": [{"split": "val", "metric": "ssim", "values": {sid: ssim}}],
                  "details": {"val": {"n_predicted": N|0, ...}}}
"""
from pathlib import Path
import argparse
import io
import json
import math
import os
import stat
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import score as SC  # noqa: E402

DATA = str(Path(__file__).resolve().parents[3] / "dataset" / "gpr_tun800")
SPLITS = os.path.join(DATA, "dataset_splits.json")
MAX_BYTES = 128 << 20


def safe_load(dir_fd, name):
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_size > MAX_BYTES:
            return None
        with os.fdopen(fd, "rb") as f:
            fd = None
            return np.load(io.BytesIO(f.read()), allow_pickle=False)
    except Exception:
        return None
    finally:
        if fd is not None:
            os.close(fd)


def targets(ids):
    return np.stack([np.load(os.path.join(DATA, "bscans", f"{s}.npy")) for s in ids])


def check(arr, n):
    return (isinstance(arr, np.ndarray) and arr.shape == (n, 256, 256) and arr.dtype.kind == "f"
            and bool(np.isfinite(arr).all()))


def evaluate(outputs):
    sp = json.load(open(SPLITS))
    try:
        dfd = os.open(os.path.join(outputs, "pred"), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        return None, None, {"n_predicted": 0, "reason": "no pred/ directory"}
    try:
        val, test = safe_load(dfd, "val.npy"), safe_load(dfd, "test.npy")
    finally:
        os.close(dfd)
    if not check(val, len(sp["val"])):
        why = "val.npy missing or unreadable" if val is None else \
            f"val.npy must be a finite float array of shape ({len(sp['val'])}, 256, 256)"
        return None, None, {"n_predicted": 0, "reason": why}
    r = SC.score(val, targets(sp["val"]))
    det = {"n_predicted": len(sp["val"]), "ssim_per_sample_mean": float(np.mean(r["ssim_per_sample"])),
           "test_predicted": bool(check(test, len(sp["test"])))}
    items = {str(s): float(v) for s, v in zip(sp["val"], r["ssim_per_sample"]) if math.isfinite(v)}
    return {"ssim": r["ssim"], "mse": r["mse"]}, items, det


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-dir", required=True)
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fidelity", default="full", choices=["full"])
    ap.add_argument("--purpose", default="train")
    a = ap.parse_args()
    vals, items, det = evaluate(a.outputs)
    scores = [{"split": "val", "metric": k, "value": round(v, 6) if k == "ssim" else v} for k, v in vals.items()] \
        if vals else []
    obj = {"scores": scores, "details": {"val": det}}
    if items:
        obj["items"] = [{"split": "val", "metric": "ssim", "values": items}]
    d = os.path.dirname(os.path.abspath(a.out))
    fd, tmpf = tempfile.mkstemp(dir=d, prefix=".trusted_")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmpf, a.out)
    print("evaluate:", json.dumps({s["metric"]: s["value"] for s in scores}), json.dumps(det))
    return 0


if __name__ == "__main__":
    sys.exit(main())
