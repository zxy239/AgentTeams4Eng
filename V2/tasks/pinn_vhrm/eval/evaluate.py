"""Trusted evaluator of the VHRM forward task (task package, hidden from agents; phase 2 of every train / dry-run
job, run outside the candidate sandbox). Reads <outputs>/pred/pred_seed{k}.csv (exactly one seed), scores it with
score.py against the hidden Kratos reference (45 cases x 400 angles) and writes the result JSON atomically:
{"scores": [{"split": "ref", "metric": "score" | "nl_u_r" | "nl_u_t" | "nl_N" | "nl_M", "value": ...}],
 "details": {"ref": {"n_predicted": 0|1, "seed": k, "median_err_pct": {...}, "max_err_pct": {...}}}}
The prediction file is untrusted input: opened with O_NOFOLLOW, must be a regular file of at most MAX_BYTES."""
import argparse
import io
import json
import os
import re
import stat
import sys
import tempfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import score as SC  # noqa: E402

MAX_BYTES = 64 << 20


def safe_read(dir_fd, name):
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
            return pd.read_csv(io.BytesIO(f.read()))
    except Exception:
        return None
    finally:
        if fd is not None:
            os.close(fd)


def evaluate(outputs):
    try:
        dfd = os.open(os.path.join(outputs, "pred"), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        return None, {"n_predicted": 0, "reason": "no pred/ directory"}
    try:
        seeds = sorted({int(m.group(1)) for n in os.listdir(dfd) for m in [re.fullmatch(r"pred_seed(\d+)\.csv", n)] if m})
        if len(seeds) != 1:
            return None, {"n_predicted": 0, "reason": f"expected the file of exactly one seed, found {seeds}"}
        k = seeds[0]
        pred = safe_read(dfd, f"pred_seed{k}.csv")
    finally:
        os.close(dfd)
    sc, det, _ = SC.score_pred(SC.load_ref(), pred)
    det = {"n_predicted": 1 if sc else 0, "seed": k, **det}
    return sc, det


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-dir", required=True)
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fidelity", default="full", choices=["full"])
    ap.add_argument("--purpose", default="train")
    a = ap.parse_args()
    vals, det = evaluate(a.outputs)
    scores = [{"split": "ref", "metric": k, "value": round(v, 6)} for k, v in vals.items()] if vals else []
    obj = {"scores": scores, "details": {"ref": det}}
    fd, tmpf = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(a.out)), prefix=".trusted_")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmpf, a.out)
    print("evaluate:", json.dumps({s["metric"]: s["value"] for s in scores}), json.dumps(det.get("median_err_pct")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
