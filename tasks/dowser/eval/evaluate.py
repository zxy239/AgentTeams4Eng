"""Trusted DOWSER evaluator (task package, hidden from agents; phase 2 of every train / dry-run job, run outside the
candidate sandbox).

Scores the binary seepage masks a candidate wrote to ``<outputs>/pred/<split>/<image id>.png`` against the hidden
COCO annotations, with exactly the per-image protocol of the DOWSER notebook (jobs/cost_dowser.py ``compute_iou``):
for every image, at native resolution,
    IoU_fg = |P & G| / (|P | G| + 1e-6),  IoU_bg = |~P & ~G| / (|~P | ~G| + 1e-6),  mIoU = (IoU_fg + IoU_bg) / 2
(so an image with empty prediction and empty ground truth gets IoU_fg = 0), then the macro average over the images
of the split. Values are reported in percent.

Split scored: val, the selection and reported split (as in the DOWSER paper; labels annotations/val.json): all 194
images of splits/val.txt.
A missing, unreadable or wrong-size mask counts as all-background. For purpose ``dryrun`` only the images that have
a readable mask are scored (a smoke number, never used for selection).

Predictions are untrusted input: every directory on the way (pred/, pred/<split>/) is opened with O_NOFOLLOW |
O_DIRECTORY relative to the outputs dir, and every mask with O_NOFOLLOW relative to that directory; it must be a
regular, singly-linked file of at most MAX_BYTES; it is decoded by PIL only after its PNG header has been checked to
give exactly the native image size. A mask pixel is foreground if its value is > 0 when the mask's maximum is <= 1,
else if it is >= 128 (so 0/1 and 0/255 masks both work).

Output (written atomically through a fresh mkstemp file, then os.replace onto --out):
  {"scores": [{"split": "val", "metric": "miou", "value": ...}, {"split": "val", "metric": "iou_fg", ...},
              {"split": "val", "metric": "iou_bg", ...}],
   "items": [{"split": "val", "metric": "miou", "values": {<image id>: <per-image mIoU>, ...}}],
   "split": "val", "metric": "miou", "value": <val/miou>,  "details": {...}}
The per-image values feed the framework's paired image-resampling check and its common-items comparison.
"""
import argparse
import io
import json
import os
import stat
import sys
import tempfile
import time

import numpy as np
from PIL import Image

MAX_BYTES = 32 << 20          # per mask PNG
MAX_PIXELS = 4000 * 3000      # largest native image in the dataset
Image.MAX_IMAGE_PIXELS = MAX_PIXELS + 1
# labels: <rsi root>/dataset/seepage/annotations, found relative to this task package so the same file works wherever the
# repository is copied; --ann-dir overrides
ANN_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                                        "dataset", "seepage", "annotations"))
SPLIT = "val"
LABELS = "val.json"
TARGET_ID = 1


def compute_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float, float]:
    """(mIoU, IoU_fg, IoU_bg) of one image; identical arithmetic to cost_dowser.py compute_iou."""
    i_fg = ((pred == 1) & (gt == 1)).sum()
    u_fg = ((pred == 1) | (gt == 1)).sum()
    fg_iou = i_fg / (u_fg + 1e-6)
    i_bg = ((pred == 0) & (gt == 0)).sum()
    u_bg = ((pred == 0) | (gt == 0)).sum()
    bg_iou = i_bg / (u_bg + 1e-6)
    return float((fg_iou + bg_iou) / 2.0), float(fg_iou), float(bg_iou)


class GroundTruth:
    """Seepage masks (category 1) from a COCO json, at the json's native width/height (= raw pixels, no EXIF)."""

    def __init__(self, path: str):
        from pycocotools import mask as mask_utils
        self._mu = mask_utils
        d = json.load(open(path))
        self.images = {im["file_name"]: im for im in d["images"]}
        self.anns: dict[int, list] = {}
        for a in d["annotations"]:
            if a.get("category_id") == TARGET_ID:
                self.anns.setdefault(a["image_id"], []).append(a)

    def size(self, file_name: str) -> tuple[int, int]:
        im = self.images[file_name]
        return int(im["height"]), int(im["width"])

    def mask(self, file_name: str) -> np.ndarray:
        im = self.images[file_name]
        h, w = int(im["height"]), int(im["width"])
        out = np.zeros((h, w), dtype=np.uint8)
        for a in self.anns.get(im["id"], []):
            seg = a["segmentation"]   # pycocotools annToMask, inlined
            if isinstance(seg, list):
                rle = self._mu.merge(self._mu.frPyObjects(seg, h, w))
            elif isinstance(seg["counts"], list):
                rle = self._mu.frPyObjects(seg, h, w)
            else:
                rle = seg
            out = np.maximum(out, self._mu.decode(rle))
        return out


def open_dir(parent_fd: int | None, name: str) -> int | None:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        return os.open(name, flags, dir_fd=parent_fd) if parent_fd is not None else os.open(name, flags)
    except OSError:
        return None


def read_mask(dir_fd: int, name: str, hw: tuple[int, int]) -> tuple[np.ndarray | None, str]:
    """Binary uint8 mask (0/1) or (None, reason)."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    except FileNotFoundError:
        return None, "missing"
    except OSError:
        return None, "unopenable"
    try:
        with os.fdopen(fd, "rb") as f:
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
                return None, "not_regular"
            if st.st_size > MAX_BYTES:
                return None, "too_large"
            data = f.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            return None, "too_large"
        with Image.open(io.BytesIO(data)) as img:
            if img.format != "PNG":
                return None, "not_png"
            h, w = hw
            if img.size != (w, h):
                return None, "wrong_size"
            img.load()
            arr = np.asarray(img)
        if arr.ndim == 3:
            arr = arr[..., :3].max(axis=2) if arr.shape[2] >= 3 else arr[..., 0]
        if arr.shape != (h, w):
            return None, "wrong_size"
        if arr.dtype == bool:
            return arr.astype(np.uint8), "ok"
        mx = int(arr.max()) if arr.size else 0
        fg = arr > 0 if mx <= 1 else arr >= 128
        return fg.astype(np.uint8), "ok"
    except Exception as e:   # any decoding problem: the mask counts as missing
        return None, f"bad:{type(e).__name__}"


def read_list(path: str) -> list[str]:
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip()]


DIAG_LONG_SIDE = 1024   # the error profile is computed at this long side (the scores stay at native resolution): it
                        # runs inside the GPU job, and at 4000 x 3000 it took ~95 s per job


def _downscale(m: np.ndarray, long_side: int) -> np.ndarray:
    h, w = m.shape
    if max(h, w) <= long_side:
        return m
    s_ = long_side / float(max(h, w))
    size = (max(1, int(round(w * s_))), max(1, int(round(h * s_))))
    return (np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 127).astype(np.uint8)


def _diag_image(pred: np.ndarray, g: np.ndarray) -> dict:
    """Error structure of one image (seepage = 1): boundary band vs interior, FP / FN rates, ground-truth regions by
    size and how much of each was found. The band is the ground-truth boundary dilated by ~0.5% of the short side."""
    from scipy import ndimage as ndi
    h, w = g.shape
    r = max(2, int(round(0.005 * min(h, w))))
    gb, pb = g.astype(bool), pred.astype(bool)
    edge = gb ^ ndi.binary_erosion(gb, iterations=1)
    # distances to the contours, once (a distance transform is linear in the pixels; iterated dilation by ~25 px at
    # 4000 x 3000 made the scorer, which runs inside the GPU job, 2.5 min per job)
    dist_g = ndi.distance_transform_edt(~edge) if edge.any() else None
    band = dist_g <= r if dist_g is not None else np.zeros_like(gb)
    inner = ~band

    def iou(m):
        i = np.logical_and(pb, gb)[m].sum()
        u = np.logical_or(pb, gb)[m].sum()
        return None if u == 0 else float(i) / float(u)
    tp = np.logical_and(pb, gb).sum()
    fp = np.logical_and(pb, ~gb).sum()
    fn = np.logical_and(~pb, gb).sum()
    # Boundary IoU (Cheng et al., CVPR 2021): IoU of the parts of prediction and ground truth within d pixels of their
    # own contours, d = 0.5% of the image diagonal (the 2% of the paper is ~100 px here, wider than most seepage).
    # Boundary F (Csurka et al. 2013): precision / recall of contour pixels within the same tolerance.
    d = max(2, int(round(0.005 * (h * h + w * w) ** 0.5)))
    pedge = pb ^ ndi.binary_erosion(pb, iterations=1)
    near_g = dist_g <= d if dist_g is not None else np.zeros_like(gb)
    near_p = ndi.distance_transform_edt(~pedge) <= d if pedge.any() else np.zeros_like(pb)
    gi, pi = gb & near_g, pb & near_p
    bu = np.logical_or(gi, pi).sum()
    biou = None if bu == 0 else float(np.logical_and(gi, pi).sum()) / float(bu)
    if edge.any() or pedge.any():
        prec = float((pedge & near_g).sum()) / max(1.0, float(pedge.sum())) if pedge.any() else 0.0
        rec = float((edge & near_p).sum()) / max(1.0, float(edge.sum())) if edge.any() else 0.0
        bf = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    else:
        prec = rec = bf = None
    lab, n = ndi.label(gb)
    regions = {"small": [0, 0], "medium": [0, 0], "large": [0, 0]}   # [found, total], found = >= 50 % of its pixels
    if n:
        area = ndi.sum(np.ones_like(lab), lab, index=range(1, n + 1))
        hit = ndi.sum(pb.astype(np.uint8), lab, index=range(1, n + 1))
        for a, h_ in zip(area, hit):
            frac = a / float(h * w)
            k = "small" if frac < 0.001 else ("medium" if frac < 0.01 else "large")
            regions[k][1] += 1
            regions[k][0] += int(h_ >= 0.5 * a)
    return {"band_iou_fg": iou(band), "inner_iou_fg": iou(inner), "boundary_iou": biou, "boundary_f": bf,
            "boundary_precision": prec, "boundary_recall": rec,
            "fp_rate": float(fp) / max(1.0, float((~gb).sum())), "fn_rate": float(fn) / max(1.0, float(gb.sum())),
            "fp_px": int(fp), "fn_px": int(fn), "tp_px": int(tp), "gt_fg_frac": float(gb.mean()),
            "pred_fg_frac": float(pb.mean()), "regions": regions}


def _error_map(pred: np.ndarray, g: np.ndarray, image_path: str | None, dest: str, long_side: int = 640) -> None:
    """Overlay of hits (green), false positives (red) and misses (blue) on the image (grey), downscaled."""
    h, w = g.shape
    scale = min(1.0, long_side / float(max(h, w)))
    size = (max(1, int(w * scale)), max(1, int(h * scale)))
    base = None
    if image_path and os.path.isfile(image_path):
        try:
            with Image.open(image_path) as im:
                im.draft("L", size)          # JPEG: decode at a reduced scale (full decode dominated the time)
                base = np.asarray(im.convert("L").resize(size, Image.BILINEAR), dtype=np.float32)
        except Exception:
            base = None
    if base is None:
        base = np.full((size[1], size[0]), 96.0, dtype=np.float32)
    small = lambda m: np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 127
    p, t = small(pred), small(g)
    rgb = np.repeat((0.6 * base)[..., None], 3, axis=2)
    rgb[p & t] = [0, 200, 0]
    rgb[p & ~t] = [230, 30, 30]
    rgb[~p & t] = [40, 90, 255]
    buf = io.BytesIO()   # one write of a JPEG (PNG encoding and many small writes to a network disk took ~0.1 s each)
    Image.fromarray(rgb.clip(0, 255).astype(np.uint8)).save(buf, format="JPEG", quality=88)
    with open(dest, "wb") as f:
        f.write(buf.getvalue())


def _summarise(diag: dict, per: dict) -> dict:
    """Aggregate of the per-image error structure (means over images; regions pooled)."""
    def mean(k):
        v = [d[k] for d in diag.values() if d.get(k) is not None]
        return None if not v else round(100.0 * float(np.mean(v)), 3)
    regions = {k: [0, 0] for k in ("small", "medium", "large")}
    for d in diag.values():
        for k, (f, t) in d["regions"].items():
            regions[k][0] += f
            regions[k][1] += t
    worst = sorted(per, key=lambda s: per[s])[:12]
    return {"band_iou_fg": mean("band_iou_fg"), "inner_iou_fg": mean("inner_iou_fg"),
            "boundary_iou": mean("boundary_iou"), "boundary_f": mean("boundary_f"),
            "boundary_precision": mean("boundary_precision"), "boundary_recall": mean("boundary_recall"),
            "fp_rate": mean("fp_rate"), "fn_rate": mean("fn_rate"),
            "fp_share_of_errors": round(100.0 * sum(d["fp_px"] for d in diag.values())
                                        / max(1, sum(d["fp_px"] + d["fn_px"] for d in diag.values())), 2),
            "region_recall": {k: {"found": f, "total": t, "recall": round(100.0 * f / t, 2) if t else None}
                              for k, (f, t) in regions.items()},
            "worst_images": [{"image": s, "miou": per[s], "fp_rate": round(100 * diag[s]["fp_rate"], 3),
                              "fn_rate": round(100 * diag[s]["fn_rate"], 3),
                              "gt_fg_frac": round(100 * diag[s]["gt_fg_frac"], 3),
                              "pred_fg_frac": round(100 * diag[s]["pred_fg_frac"], 3)} for s in worst],
            "definitions": "computed on masks scaled to a long side of 1024 px (scores at native resolution); means over images, in percent. band/inner_iou_fg: seepage IoU inside / outside the ground-"
                           "truth boundary dilated by ~0.5% of the short side. boundary_iou (Cheng et al. 2021) and "
                           "boundary_f / precision / recall: contours within 0.5% of the image diagonal. fp_rate: "
                           "predicted seepage on true background / background; fn_rate: missed seepage / seepage. "
                           "region_recall: a ground-truth region is found when >= 50% of its pixels are predicted "
                           "(small < 0.1%, medium < 1% of the image). Error maps: green hit, red false positive, blue "
                           "miss, in diagnostics/errmap/<image>.jpg; per-image values in diagnostics/per_image.json."}


def score_split(split: str, files: list[str], gt: GroundTruth, out_fd: int | None, only_predicted: bool,
                diag_dir: str | None = None, image_dir: str | None = None) -> dict | None:
    pred_fd = open_dir(out_fd, "pred") if out_fd is not None else None
    split_fd = open_dir(pred_fd, split) if pred_fd is not None else None
    try:
        m, fg, bg, reasons, per, diag, diag_err = [], [], [], {}, {}, {}, {}
        if diag_dir is not None:
            os.makedirs(os.path.join(diag_dir, "errmap"), exist_ok=True)
        for fn in files:
            hw = gt.size(fn)
            stem = os.path.splitext(fn)[0]
            if split_fd is not None:
                pred, why = read_mask(split_fd, stem + ".png", hw)
            else:
                pred, why = None, "missing"
            reasons[why] = reasons.get(why, 0) + 1
            if pred is None:
                if only_predicted:
                    continue
                pred = np.zeros(hw, dtype=np.uint8)
            g = gt.mask(fn)
            a, b, c = compute_iou(pred, g)
            per[stem] = round(100.0 * a, 4)
            if diag_dir is not None:
                try:
                    ps, gs = _downscale(pred, DIAG_LONG_SIDE), _downscale(g, DIAG_LONG_SIDE)
                    diag[stem] = _diag_image(ps, gs)
                    _error_map(ps, gs, os.path.join(image_dir, fn) if image_dir else None,
                               os.path.join(diag_dir, "errmap", stem + ".jpg"))
                except Exception as e:   # diagnostics never change the score
                    diag_err[type(e).__name__] = diag_err.get(type(e).__name__, 0) + 1
            m.append(a)
            fg.append(b)
            bg.append(c)
        if not m:
            return None
        out = {"miou": 100.0 * float(np.mean(m)), "iou_fg": 100.0 * float(np.mean(fg)),
               "iou_bg": 100.0 * float(np.mean(bg)), "n": len(files), "n_scored": len(m),
               "n_predicted": reasons.get("ok", 0), "mask_status": reasons, "per_image": per}
        if diag:
            summary = _summarise(diag, per)
            if diag_err:
                summary["errors"] = diag_err
            with open(os.path.join(diag_dir, "per_image.json"), "w") as f:
                json.dump({s: {k: v for k, v in d.items()} for s, d in diag.items()}, f)
            out["diagnostics"] = summary
        return out
    finally:
        for fd in (split_fd, pred_fd):
            if fd is not None:
                os.close(fd)


def write_atomic(path: str, obj: dict) -> None:
    out_dir = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=out_dir, prefix=".trusted.", suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-dir", required=True)
    ap.add_argument("--outputs", required=True, help="candidate outputs dir (contains pred/)")
    ap.add_argument("--out", required=True, help="trusted_result.json path")
    ap.add_argument("--fidelity", default="full", choices=["full"])
    ap.add_argument("--purpose", default="train")
    ap.add_argument("--ann-dir", default=ANN_DIR)
    ap.add_argument("--splits-dir", default="", help="the run's splits; empty: the task's")
    a = ap.parse_args()
    t0 = time.time()
    splits_dir = a.splits_dir or os.path.join(a.task_dir, "data_view", "splits")
    files = read_list(os.path.join(splits_dir, "val.txt"))
    out_fd = open_dir(None, a.outputs)
    # error structure for the researcher (val is the selection split; user 2026-11-12: show everything about it):
    # training runs only, written next to the trusted result and outside pred/ (the candidate cannot read it during
    # its own run: the scorer runs after the candidate has exited)
    diag_dir = os.path.join(os.path.dirname(os.path.abspath(a.out)), "diagnostics") if a.purpose == "train" else None
    image_dir = next((d for d in (os.path.join(os.environ.get("RSI_DATA_VIEW", ""), "val"),
                                  os.path.join(a.task_dir, "..", "..", "dataset", "seepage", "val"))
                      if d and os.path.isdir(d)), None)
    try:
        r = score_split(SPLIT, files, GroundTruth(os.path.join(a.ann_dir, LABELS)), out_fd, a.purpose == "dryrun",
                        diag_dir=diag_dir, image_dir=image_dir)
    finally:
        if out_fd is not None:
            os.close(out_fd)
    scores = [{"split": SPLIT, "metric": k, "value": round(r[k], 4)} for k in ("miou", "iou_fg", "iou_bg")] if r else []
    res: dict = {"scores": scores, "items": [{"split": SPLIT, "metric": "miou", "values": r["per_image"]}] if r else [],
                 "fidelity": a.fidelity, "purpose": a.purpose,
                 "details": {SPLIT: {k: v for k, v in r.items() if k not in ("per_image", "diagnostics")} if r else r},
                 "diagnostics": {SPLIT: r.get("diagnostics")} if r and r.get("diagnostics") else {},
                 "eval_s": round(time.time() - t0, 1)}
    if r is not None:
        res.update({"split": SPLIT, "metric": "miou", "value": round(r["miou"], 4)})
    write_atomic(a.out, res)
    print("evaluate:", json.dumps({f"{s['split']}/{s['metric']}": s["value"] for s in scores}),
          (r or {}).get("mask_status"), f"{res['eval_s']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
