"""Toy seed program: a synthetic learning curve towards the value in quality.txt (no learning, no GPU).

Training appends the curve to $RSI_OUTPUTS/metrics.jsonl (used for early stopping only) and finally writes
$RSI_OUTPUTS/predictions.txt for the validation images of the data view ($RSI_DATA_VIEW/val_images). The toy 'model'
knows the rule (an image is positive when its text says 'bright') and predicts it with confidence = its final curve
value, so the trusted evaluator's score equals that value. ``--predict-only`` writes the predictions of the 'trained'
model (confidence = quality) without training (the predict entry timed by the cost meter).
"""
import argparse
import json
import math
import os
import random
from pathlib import Path


def predict(out: Path, value: float) -> None:
    images = Path(os.environ.get("RSI_DATA_VIEW") or "data_view") / "val_images"
    p1 = min(1.0, max(0.0, value))
    lines = []
    for f in sorted(images.glob("*.txt")) if images.is_dir() else []:
        p = p1 if "bright" in f.read_text() else 1.0 - p1
        lines.append(f"{f.stem} {p:.6f}")
    tmp = out / "predictions.txt.tmp"
    tmp.write_text("".join(line + "\n" for line in lines))
    os.replace(tmp, out / "predictions.txt")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--predict-only", action="store_true")
    a = ap.parse_args()
    out = Path(os.environ.get("RSI_OUTPUTS") or os.environ.get("RSI_OUTPUTS_DIR") or "outputs")
    out.mkdir(parents=True, exist_ok=True)
    q = float(Path(__file__).with_name("quality.txt").read_text().strip())
    if a.predict_only:
        predict(out, q)
        return
    rng = random.Random(a.seed)
    value = 0.0
    stopped = "converged"
    with open(out / "metrics.jsonl", "a") as f:
        for step in range(100, a.steps + 1, 100) if a.steps >= 100 else [a.steps]:
            if (out / "STOP").exists():
                stopped = "stop_file"
                break
            value = q * (1 - math.exp(-5.0 * step / a.steps)) + rng.gauss(0.0, 0.001)
            f.write(json.dumps({"step": step, "split": "val", "metric": "score", "value": value}) + "\n")
            f.flush()
    predict(out, value)
    # the framework's training report (training rule): a fixed number of passes is this toy's criterion
    (out / "train_report.json").write_text(json.dumps({
        "converged": stopped == "converged", "criterion": f"{a.steps} steps", "achieved": f"value {value:.4f}",
        "stopped_by": stopped, "iterations": a.steps}))


if __name__ == "__main__":
    main()
