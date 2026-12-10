"""Minimal 1-shot seepage segmentation baseline (no task-specific prior).

Build: frozen DINOv3 ViT-L/16 last-layer patch features of the support image; a patch is FG when its seepage
fraction (support/train1.json, category 1) is >= fg_min_frac, else BG; FG and BG prototypes are the normalised means.
Predict: per query patch, cosine similarity to both prototypes, p_fg = softmax(sims / T)[FG] (so p_fg > 0.5 means the
nearest prototype is FG), bilinear upsampling to native resolution, threshold.

Contract (see the task's contract):
  python main.py --seed S --fidelity full [--dry-run]
      builds the model into $RSI_OUTPUTS/model/, writes masks $RSI_OUTPUTS/pred/val/<id>.png for the
      images of splits/val.txt; learning curve in $RSI_OUTPUTS/metrics.jsonl;
      stops cleanly when $RSI_OUTPUTS/STOP appears.
  python main.py --predict-only
      loads the model from $RSI_TRAIN_OUTPUTS/model (else $RSI_OUTPUTS/model) and writes $RSI_OUTPUTS/pred/val/.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402
import torch.nn.functional as F                       # noqa: E402
import torchvision.transforms.functional as TF       # noqa: E402
import yaml                                           # noqa: E402
from PIL import Image, ImageOps                       # noqa: E402

HERE = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def data_view() -> Path:
    return Path(os.environ.get("RSI_DATA_VIEW") or "data_view")


def outputs_dir() -> Path:
    out = Path(os.environ.get("RSI_OUTPUTS") or os.environ.get("RSI_OUTPUTS_DIR") or "outputs")
    out.mkdir(parents=True, exist_ok=True)
    return out


def read_split(name: str) -> list[str]:
    return [ln.strip() for ln in (data_view() / "splits" / f"{name}.txt").read_text().splitlines() if ln.strip()]


def stopped(out: Path) -> bool:
    return (out / "STOP").exists()


def log_curve(out: Path, step: int, value: float) -> None:
    """Learning curve (the method's own support-based estimate; used for early stopping only)."""
    with open(out / "metrics.jsonl", "a") as f:
        f.write(json.dumps({"step": int(step), "split": "val", "metric": "miou", "value": round(float(value), 4)})
                + "\n")


def write_mask(path: Path, pred: np.ndarray, level: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    Image.fromarray((pred > 0).astype(np.uint8) * 255, mode="L").save(tmp, format="PNG", compress_level=level)
    os.replace(tmp, path)


class Backbone:
    def __init__(self, cfg: dict):
        repo = str(data_view() / cfg["backbone"]["repo"])
        if repo not in sys.path:
            sys.path.insert(0, repo)
        self.cfg = cfg
        self.model = torch.hub.load(repo, cfg["backbone"]["hub_entry"], source="local", pretrained=False)
        sd = torch.load(str(data_view() / cfg["backbone"]["weights"]), map_location="cpu", weights_only=True)
        sd = sd["model"] if "model" in sd else sd
        sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}
        r = self.model.load_state_dict(sd, strict=False)
        print(f"backbone: missing {len(r.missing_keys)} unexpected {len(r.unexpected_keys)}", flush=True)
        self.model.eval().to(DEVICE)

    def input_size(self, w: int, h: int) -> tuple[int, int]:
        p, s = int(self.cfg["patch_size"]), int(self.cfg["short_side"])
        scale = s / min(w, h)
        return max(p, int(round(w * scale)) // p * p), max(p, int(round(h * scale)) // p * p)

    @torch.no_grad()
    def features(self, img: Image.Image) -> tuple[torch.Tensor, tuple[int, int]]:
        """(H*W, D) L2-normalised patch features and the patch grid (H, W)."""
        w, h = self.input_size(*img.size)
        x = TF.to_tensor(img.resize((w, h), Image.BICUBIC))
        x = TF.normalize(x, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)).unsqueeze(0).to(DEVICE)
        out = self.model.get_intermediate_layers(x, n=1, reshape=True, norm=True)[0]
        _, d, hf, wf = out.shape
        return F.normalize(out.squeeze(0).permute(1, 2, 0).reshape(hf * wf, d), dim=1), (hf, wf)


def support_fg_mask(cfg: dict) -> tuple[Image.Image, np.ndarray]:
    from pycocotools.coco import COCO
    sup = data_view() / "support"
    coco = COCO(str(sup / "train1.json"))
    img_id = coco.getImgIds()[0]
    info = coco.loadImgs(img_id)[0]
    img = ImageOps.exif_transpose(Image.open(sup / info["file_name"]).convert("RGB"))
    w, h = img.size
    mask = np.zeros((h, w), dtype=np.uint8)
    for ann in coco.loadAnns(coco.getAnnIds(imgIds=img_id)):
        if ann["category_id"] == cfg["target_category"]:
            m = coco.annToMask(ann)
            if m.shape != (h, w):
                m = np.array(Image.fromarray(m).resize((w, h), Image.NEAREST))
            mask = np.maximum(mask, m)
    return img, mask


def fg_prob(feat: torch.Tensor, protos: torch.Tensor, temperature: float) -> torch.Tensor:
    sims = feat @ protos.t()                     # (N, 2): [FG, BG]
    return F.softmax(sims / temperature, dim=1)[:, 0]


def build(bb: Backbone, cfg: dict, out: Path) -> dict:
    img, mask = support_fg_mask(cfg)
    feat, (hf, wf) = bb.features(img)
    frac = F.adaptive_avg_pool2d(torch.from_numpy(mask.astype(np.float32))[None, None].to(DEVICE), (hf, wf))
    is_fg = frac.flatten() >= cfg["fg_min_frac"]
    protos = F.normalize(torch.stack([feat[is_fg].mean(0), feat[~is_fg].mean(0)]), dim=1)
    pred = (fg_prob(feat, protos, cfg["temperature"]) > 0.5).cpu().numpy()
    gt = is_fg.cpu().numpy()
    fg_iou = (pred & gt).sum() / ((pred | gt).sum() + 1e-6)
    bg_iou = (~pred & ~gt).sum() / ((~pred | ~gt).sum() + 1e-6)
    log_curve(out, cfg["steps"], 100.0 * (fg_iou + bg_iou) / 2.0)   # support (resubstitution) patch mIoU
    print(f"support patches: FG {int(is_fg.sum())} BG {int((~is_fg).sum())}", flush=True)
    model = {"protos": protos.cpu()}
    md = out / "model"
    md.mkdir(parents=True, exist_ok=True)
    torch.save(model, md / "model.pt.tmp")
    os.replace(md / "model.pt.tmp", md / "model.pt")
    return model


@torch.no_grad()
def predict_split(bb: Backbone, model: dict, cfg: dict, split: str, files: list[str], out: Path) -> bool:
    protos = model["protos"].to(DEVICE)
    t0 = time.perf_counter()
    for fn in files:
        if stopped(out):
            return False
        img = ImageOps.exif_transpose(Image.open(data_view() / split / fn).convert("RGB"))
        w, h = img.size
        feat, (hf, wf) = bb.features(img)
        p = fg_prob(feat, protos, cfg["temperature"]).view(1, 1, hf, wf)
        p = F.interpolate(p, size=(h, w), mode="bilinear", align_corners=False).squeeze()
        pred = (p > cfg["threshold"]).cpu().numpy()
        write_mask(out / "pred" / split / (Path(fn).stem + ".png"), pred, cfg["png_compress_level"])
    dt = time.perf_counter() - t0
    print(f"predicted {len(files)} {split} images in {dt:.1f}s ({dt / max(1, len(files)):.3f} s/img)", flush=True)
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fidelity", choices=["full"], default="full")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--predict-only", action="store_true")
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    seed = int(cfg["base_seed"]) + a.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    out = outputs_dir()
    t_start = time.perf_counter()
    bb = Backbone(cfg)
    print(f"backbone loaded in {time.perf_counter() - t_start:.1f}s on {DEVICE}", flush=True)
    if a.predict_only:
        src = Path(os.environ.get("RSI_TRAIN_OUTPUTS") or out) / "model" / "model.pt"
        model = torch.load(src, map_location="cpu", weights_only=True)
        predict_split(bb, model, cfg, "val", read_split("val"), out)
        return 0
    model = build(bb, cfg, out)
    jobs = [("val", read_split("val"))]
    for split, files in jobs:
        if a.dry_run:
            files = files[:cfg["dry_run"]["n_images"]]
        if not predict_split(bb, model, cfg, split, files, out):
            print("STOP: exiting during prediction", flush=True)
            return 0
    print(f"total wall {time.perf_counter() - t_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
