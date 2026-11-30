"""Trusted toy evaluator (task package, hidden from agents; runs in phase 2 of a job, outside the candidate sandbox).

Scores ``predictions.txt`` (lines ``<image id> <p(label = 1)>``, written by candidate code) against the hidden labels
(``<image id> <0|1>``): score = mean over labelled images of the probability given to the true label; a missing or
malformed prediction counts as 0. The predictions are untrusted input: the file must be a regular file (opened with
O_NOFOLLOW, size-capped), and the result is written atomically to a fresh temp file (never through a pre-existing
path the candidate could have planted).
"""
import argparse
import json
import math
import os
import stat
import sys
import tempfile

MAX_BYTES = 16 << 20


def read_predictions(path: str) -> dict[str, float]:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            raise ValueError("predictions must be a regular, singly-linked file")
        data = f.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("predictions file too large")
    out: dict[str, float] = {}
    for line in data.decode("utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) != 2 or parts[0] in out:
            continue
        try:
            p = float(parts[1])
        except ValueError:
            continue
        if math.isfinite(p):
            out[parts[0]] = min(1.0, max(0.0, p))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--metric", default="score")
    a = ap.parse_args()
    labels = {}
    with open(a.labels) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2:
                labels[parts[0]] = int(parts[1])
    try:
        preds = read_predictions(a.predictions)
    except (OSError, ValueError) as e:
        print(f"evaluate: cannot read predictions: {e}", file=sys.stderr)
        return 2
    total = sum((preds.get(k, 1.0 - y) if y == 1 else 1.0 - preds.get(k, 1.0)) for k, y in labels.items())
    value = total / max(1, len(labels))
    res = {"split": a.split, "metric": a.metric, "value": round(value, 6), "n": len(labels),
           "n_predicted": sum(k in preds for k in labels)}
    out_dir = os.path.dirname(os.path.abspath(a.out))
    fd, tmp = tempfile.mkstemp(dir=out_dir, prefix=".trusted.", suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(res, f)
    os.replace(tmp, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
