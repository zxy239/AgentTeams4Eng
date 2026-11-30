"""Regenerate the DOWSER task splits and the symlink directories of the task's data view (deterministic).

Splits (all image names are file names in dataset/seepage/{train,val}):
  support     H4_38.jpg only (the paper's 1-shot support; labels from annotations/train1.json, 5 classes)
  unlabelled  every other train image (570); no labels
  val         the 194 val images (reported split; labels annotations/val.json, hidden)
Candidates are selected and reported on val (task.yaml metric.selection_split: val, as in the DOWSER paper); the
framework writes the low-fidelity subset val_low.txt into each run's data view.

Outputs (under this task directory):
  data_view/splits/{support,unlabelled,val}.txt   one file name per line
  data_view/{support,unlabelled}/<file>           symlinks to the dataset images
  data_view/support/train1.json                               symlink to the 1-shot support annotations

Usage:  python make_splits.py            (write / refresh)
        python make_splits.py --check    (verify the files on disk match; no writes; exit 1 on mismatch)
"""
import argparse
import json
import os
import sys
from pathlib import Path

SUPPORT = "H4_38.jpg"
NEAR_DUPLICATES = ("H1_125.jpg", "H2_83.jpg")   # H1_125 ~ H2_83 rotated by 90 degrees (dataset README)
DATASET = Path(__file__).resolve().parents[2] / "dataset" / "seepage"
TASK_DIR = Path(__file__).resolve().parent
VIEW = TASK_DIR / "data_view"


def make() -> dict[str, list[str]]:
    train = sorted(p.name for p in (DATASET / "train").iterdir() if p.suffix.lower() == ".jpg")
    val = sorted(p.name for p in (DATASET / "val").iterdir() if p.suffix.lower() == ".jpg")
    assert len(train) == 571 and len(val) == 194, (len(train), len(val))
    assert SUPPORT in train and all(d in train for d in NEAR_DUPLICATES)
    unlabelled = [f for f in train if f != SUPPORT]
    # consistency with the annotation files (read here only to check coverage, never copied into the view)
    tr = {i["file_name"] for i in json.loads((DATASET / "annotations/train.json").read_text())["images"]}
    va = {i["file_name"] for i in json.loads((DATASET / "annotations/val.json").read_text())["images"]}
    sup = [i["file_name"] for i in json.loads((DATASET / "annotations/train1.json").read_text())["images"]]
    assert set(unlabelled) <= tr and set(val) == va and sup == [SUPPORT]   # the scorer can label any carved image
    return {"support": [SUPPORT], "unlabelled": unlabelled, "val": val}


def link_targets(splits: dict[str, list[str]]) -> dict[str, str]:
    """{path relative to data_view: absolute symlink target}."""
    out = {f"support/{SUPPORT}": str(DATASET / "train" / SUPPORT),
           "support/train1.json": str(DATASET / "annotations" / "train1.json")}
    for name in ("unlabelled",):
        for f in splits[name]:
            out[f"{name}/{f}"] = str(DATASET / "train" / f)
    return out


def split_text(lst: list[str]) -> str:
    return "".join(f + "\n" for f in lst)


def check(splits: dict[str, list[str]]) -> list[str]:
    problems = []
    for name, lst in splits.items():
        p = VIEW / "splits" / f"{name}.txt"
        if not p.is_file() or p.read_text() != split_text(lst):
            problems.append(f"{p} differs")
    want = link_targets(splits)
    for rel, target in want.items():
        p = VIEW / rel
        if not p.is_symlink() or os.readlink(p) != target:
            problems.append(f"{p} is not a symlink to {target}")
    for d in ("support", "unlabelled"):
        for p in (VIEW / d).iterdir() if (VIEW / d).is_dir() else []:
            if f"{d}/{p.name}" not in want:
                problems.append(f"unexpected entry {p}")
    return problems


def write(splits: dict[str, list[str]]) -> None:
    (VIEW / "splits").mkdir(parents=True, exist_ok=True)
    for name, lst in splits.items():
        p = VIEW / "splits" / f"{name}.txt"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(split_text(lst))
        os.replace(tmp, p)
    # nothing is deleted: files of earlier protocols (splits/sel*.txt, sel/) are not listed in task.yaml data_view
    want = link_targets(splits)
    for d in ("support", "unlabelled"):
        (VIEW / d).mkdir(parents=True, exist_ok=True)
    for rel, target in want.items():
        p = VIEW / rel
        if p.is_symlink():
            if os.readlink(p) == target:
                continue
            p.unlink()
        os.symlink(target, p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    splits = make()
    if a.check:
        problems = check(splits)
        for p in problems[:20]:
            print("MISMATCH", p)
        print("ok" if not problems else f"{len(problems)} problems")
        return 1 if problems else 0
    write(splits)
    print({k: len(v) for k, v in splits.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
