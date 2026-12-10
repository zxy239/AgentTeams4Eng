"""Inventory of a training job's saved model (``$RSI_OUTPUTS/model``), written by the job's trusted phase.

Run with the task's Python (stand-alone: no import of ``rsi``)::

    python model_manifest.py <model dir> <out json>

It lists every file (path, bytes) and, where it can read them safely, the tensor keys and shapes: ``.safetensors``
(header only), ``.npz`` / ``.npy`` (no pickles) and ``torch.save`` files (``weights_only=True``: no code runs). An
developer who loads this model in a later node sees its saved format instead of guessing it. Best effort: an
unreadable file is listed without keys, and the script never fails the job.
"""
from __future__ import annotations

import json
import os
import struct
import sys

MAX_FILES = 200
MAX_KEYS = 400
MAX_LOAD_BYTES = 4 << 30      # larger torch files are listed without keys


def _shape(x) -> list | None:
    s = getattr(x, "shape", None)
    try:
        return [int(d) for d in s] if s is not None else None
    except (TypeError, ValueError):
        return None


def _flatten(obj, prefix: str, out: dict) -> None:
    """Tensor-like leaves of nested dicts / lists / tuples as {dotted key: [shape, dtype]}."""
    if len(out) >= MAX_KEYS:
        return
    sh = _shape(obj)
    if sh is not None:
        out[prefix or "<root>"] = [sh, str(getattr(obj, "dtype", ""))]
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _flatten(v, f"{prefix}.{k}" if prefix else str(k), out)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _flatten(v, f"{prefix}[{i}]", out)
    elif isinstance(obj, (int, float, str, bool)) and prefix:
        out[prefix] = [type(obj).__name__, str(obj)[:60]]


def _safetensors(path: str) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
    return {k: [v.get("shape"), v.get("dtype")] for k, v in head.items() if k != "__metadata__"}


def _numpy(path: str) -> dict:
    import numpy as np
    obj = np.load(path, allow_pickle=False, mmap_mode="r" if path.endswith(".npy") else None)
    if path.endswith(".npy"):
        return {"<array>": [list(obj.shape), str(obj.dtype)]}
    with obj as z:
        return {k: [list(z[k].shape), str(z[k].dtype)] for k in list(z.files)[:MAX_KEYS]}


def _torch(path: str) -> dict:
    import torch
    obj = torch.load(path, map_location="cpu", weights_only=True)
    out: dict = {}
    _flatten(obj, "", out)
    return out


def describe(path: str) -> dict:
    rec: dict = {"bytes": os.path.getsize(path)}
    low = path.lower()
    try:
        if low.endswith(".safetensors"):
            rec["keys"] = _safetensors(path)
        elif low.endswith((".npz", ".npy")):
            rec["keys"] = _numpy(path)
        elif low.endswith((".pt", ".pth", ".ckpt", ".bin")) and rec["bytes"] <= MAX_LOAD_BYTES:
            rec["keys"] = _torch(path)
    except Exception as e:   # noqa: BLE001 - best effort: list the file without keys
        rec["unreadable"] = f"{type(e).__name__}: {str(e)[:160]}"
    return rec


def manifest(model_dir: str) -> dict:
    files: dict = {}
    for root, dirs, names in os.walk(model_dir):
        dirs.sort()
        for name in sorted(names):
            if len(files) >= MAX_FILES:
                break
            p = os.path.join(root, name)
            if os.path.isfile(p) and not os.path.islink(p):
                files[os.path.relpath(p, model_dir)] = describe(p)
    return {"model_dir": "model/", "files": files, "truncated": len(files) >= MAX_FILES}


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: model_manifest.py <model dir> <out json>", file=sys.stderr)
        return 0
    if not os.path.isdir(argv[1]):
        return 0
    try:
        with open(argv[2], "w") as f:
            json.dump(manifest(argv[1]), f, indent=1, sort_keys=True)
    except Exception as e:   # noqa: BLE001 - never fail the job over the inventory
        print(f"rsi: model manifest not written: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
