"""DOWSER seed program (with the human prior): 1-shot seepage segmentation from the single support image.

Method (paper notebook, converted from the reference script): a frozen DINOv3 ViT-L/16 backbone feeds two heads
built from the support image H4_38 (5-class annotation: seepage, joint, bracket/pipe/cable):
  * prototype branch: augmented support views at native resolution -> patch features split into FG / joint /
    structure / normal by mask fractions -> K-Means prototypes (FG and BG, K chosen by an elbow search) ->
    per query patch: top-k cosine similarities to FG and BG prototypes, softmax with temperature, FG mass;
  * MLP branch: augmented support views at 768^2 -> patch classifier (1024-512-256-2) trained on FG vs the rest;
  * fusion: alpha * proto + (1 - alpha) * mlp, threshold; optional boosters (config.yaml: boosters):
    hflip TTA, morphology, DenseCRF. All boosters are OFF by default.

Contract (see the task's contract):
  python main.py --seed S --fidelity full [--dry-run]
      builds the model into $RSI_OUTPUTS/model/, writes masks $RSI_OUTPUTS/pred/val/<id>.png for the
      images of splits/val.txt; learning curve in $RSI_OUTPUTS/metrics.jsonl;
      stops cleanly when $RSI_OUTPUTS/STOP appears.
  python main.py --predict-only
      loads the model from $RSI_TRAIN_OUTPUTS/model (else $RSI_OUTPUTS/model) and writes $RSI_OUTPUTS/pred/val/.
"""
import argparse
import gc
import json
import os
import random
import sys
import time
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64")
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402
import torch.nn as nn                                 # noqa: E402
import torch.nn.functional as F                       # noqa: E402
import torch.optim as optim                           # noqa: E402
import torchvision.transforms.functional as TF       # noqa: E402
import yaml                                           # noqa: E402
from PIL import Image, ImageOps                       # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

HERE = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------------------------------- utilities
def now() -> float:
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


def compute_iou(pred, gt):
    i_fg = ((pred == 1) & (gt == 1)).sum()
    u_fg = ((pred == 1) | (gt == 1)).sum()
    fg_iou = i_fg / (u_fg + 1e-6)
    i_bg = ((pred == 0) & (gt == 0)).sum()
    u_bg = ((pred == 0) | (gt == 0)).sum()
    return float((fg_iou + i_bg / (u_bg + 1e-6)) / 2.0)


# ---------------------------------------------------------------------------------------------------- backbone
class DINOv3Extractor:
    def __init__(self, cfg: dict):
        repo = str(data_view() / cfg["backbone"]["repo"])
        if repo not in sys.path:
            sys.path.insert(0, repo)
        self.patch = int(cfg["patch_size"])
        self.model = torch.hub.load(repo, cfg["backbone"]["hub_entry"], source="local", pretrained=False)
        sd = torch.load(str(data_view() / cfg["backbone"]["weights"]), map_location="cpu", weights_only=True)
        sd = sd["model"] if "model" in sd else sd
        sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}
        r = self.model.load_state_dict(sd, strict=False)
        print(f"backbone: missing {len(r.missing_keys)} unexpected {len(r.unexpected_keys)}", flush=True)
        self.model.eval().to(DEVICE)

    def preprocess(self, img_pil, size):
        w, h = img_pil.size
        if size is not None:
            img = TF.resize(img_pil, (size, size), interpolation=TF.InterpolationMode.BICUBIC)
        else:
            nh, nw = (h // self.patch) * self.patch, (w // self.patch) * self.patch
            img = TF.resize(img_pil, (nh, nw), interpolation=TF.InterpolationMode.BICUBIC) if (
                nh != h or nw != w) else img_pil
        img = TF.normalize(TF.to_tensor(img), mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        return img.unsqueeze(0).to(DEVICE)

    @torch.no_grad()
    def tokens(self, x):
        return self.model.get_intermediate_layers(x, n=1, reshape=True, norm=True)[0]

    @torch.no_grad()
    def get_patch_features(self, img_pil, size=None):
        out = self.tokens(self.preprocess(img_pil, size))
        _, d, h, w = out.shape
        return F.normalize(out.squeeze(0).permute(1, 2, 0).reshape(h * w, d), dim=1), (h, w)


class PatchClassifier(nn.Module):
    def __init__(self, input_dim=1024, hidden=(512, 256), dropout=(0.4, 0.3)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden[0]), nn.BatchNorm1d(hidden[0]), nn.ReLU(), nn.Dropout(dropout[0]),
            nn.Linear(hidden[0], hidden[1]), nn.BatchNorm1d(hidden[1]), nn.ReLU(), nn.Dropout(dropout[1]),
            nn.Linear(hidden[1], 2))

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------------------------------- build
def get_prob_map(mask, val_id, hf, wf):
    t = torch.from_numpy((mask == val_id).astype(np.float32)).unsqueeze(0).unsqueeze(0).to(DEVICE)
    return F.interpolate(t, size=(hf, wf), mode="bilinear", align_corners=False).flatten().cpu()


def support_mask(coco, img_id, h, w, resize, cls):
    mask = np.zeros((h, w), dtype=np.uint8)
    for ann in coco.loadAnns(coco.getAnnIds(imgIds=img_id)):
        m = coco.annToMask(ann)
        if resize and m.shape != (h, w):
            m = np.array(Image.fromarray(m).resize((w, h), Image.NEAREST))
        cid = ann["category_id"]
        if cid == cls["target"]:
            mask[m > 0] = 1
        elif cid == cls["joint"]:
            mask[m > 0] = 2
        elif cid in cls["structure"]:
            mask[m > 0] = 3
    return mask


def augment_pair_proto(img, mask, c, patch):
    w, h = img.size
    scale = random.uniform(*c["scale_range"])
    new_h = (int(h * scale) // patch) * patch
    new_w = (int(w * scale) // patch) * patch
    if new_h < 512 or new_w < 512:
        new_h, new_w = h, w
    img = img.resize((new_w, new_h), Image.BICUBIC)
    mask = Image.fromarray(mask).resize((new_w, new_h), Image.NEAREST)
    if new_w * new_h > c["max_pixels"] or random.random() > 0.3:
        crop_h = min(new_h, random.choice(c["crop_sizes"]))
        crop_w = min(new_w, random.choice(c["crop_sizes"]))
        if new_h > crop_h and new_w > crop_w:
            top = random.randint(0, new_h - crop_h)
            left = random.randint(0, new_w - crop_w)
            img = img.crop((left, top, left + crop_w, top + crop_h))
            mask = mask.crop((left, top, left + crop_w, top + crop_h))
    if random.random() > 0.5:
        img, mask = TF.hflip(img), TF.hflip(mask)
    if random.random() > 0.5:
        img, mask = TF.vflip(img), TF.vflip(mask)
    if random.random() > 0.3:
        angle = random.choice([90, 180, 270])
        img, mask = TF.rotate(img, angle), TF.rotate(mask, angle)
    return img, np.array(mask)


def augment_pair_mlp(img, mask, c):
    if random.random() > 0.3:
        w, h = img.size
        scale = random.uniform(*c["crop_scale"])
        nh, nw = int(h * scale), int(w * scale)
        top = random.randint(0, h - nh)
        left = random.randint(0, w - nw)
        img = TF.crop(img, top, left, nh, nw)
        mask = np.array(TF.crop(Image.fromarray(mask), top, left, nh, nw))
    if random.random() > 0.5:
        img, mask = TF.hflip(img), np.fliplr(mask)
    if random.random() > 0.5:
        img, mask = TF.vflip(img), np.flipud(mask)
    if random.random() > 0.125:
        angle = random.choice(c["angles"])
        img = TF.rotate(img, angle)
        mask = np.array(TF.rotate(Image.fromarray(np.ascontiguousarray(mask)), angle))
    return img, mask


def find_optimal_k(feat_list, k_range, batch, seed):
    from sklearn.cluster import MiniBatchKMeans
    pool = torch.cat(feat_list, dim=0).numpy()
    n = pool.shape[0]
    valid_ks = [k for k in k_range if k < n] or [n]
    if len(valid_ks) == 1:
        return valid_ks[0]
    inertias = [MiniBatchKMeans(n_clusters=k, batch_size=batch, n_init="auto", random_state=seed).fit(pool).inertia_
                for k in valid_ks]
    x = np.arange(len(inertias))
    y = np.array(inertias)
    xn = (x - x.min()) / (x.max() - x.min())
    yn = (y - y.min()) / (y.max() - y.min() + 1e-12)
    coords = np.vstack((xn, yn)).T
    p1, p2 = coords[0], coords[-1]
    vec = p2 - p1
    vn = np.linalg.norm(vec)
    dists = [abs(vec[0] * (p - p1)[1] - vec[1] * (p - p1)[0]) / (vn + 1e-8) for p in coords]
    return valid_ks[int(np.argmax(dists))]


def fast_cluster(feat_list, k, batch, seed):
    from sklearn.cluster import MiniBatchKMeans
    pool = torch.cat(feat_list, dim=0).numpy()
    km = MiniBatchKMeans(n_clusters=min(k, pool.shape[0]), batch_size=batch, n_init="auto",
                         random_state=seed).fit(pool)
    return F.normalize(torch.from_numpy(km.cluster_centers_).float(), dim=1)


def build(ext: DINOv3Extractor, cfg: dict, seed: int, out: Path, dry: bool) -> dict | None:
    """Prototypes + MLP from the support image. Returns the model dict, or None when stopped."""
    from pycocotools.coco import COCO
    pc, mc, cls = cfg["proto"], cfg["mlp"], cfg["support_classes"]
    patch = int(cfg["patch_size"])
    rounds_p = cfg["dry_run"]["aug_rounds"] if dry else pc["aug_rounds"]
    rounds_m = cfg["dry_run"]["aug_rounds"] if dry else mc["aug_rounds"]
    epochs = cfg["dry_run"]["epochs"] if dry else mc["epochs"]
    t = {}
    sup_dir = data_view() / "support"
    coco = COCO(str(sup_dir / "train1.json"))
    sup_ids = coco.getImgIds()

    # ---- 1. prototype-branch features (native resolution, EXIF-transposed)
    t0 = now()
    set_seed(seed)
    pf = {"fg": [], "joint": [], "struct": [], "normal": []}
    for img_id in sup_ids:
        info = coco.loadImgs(img_id)[0]
        img_orig = ImageOps.exif_transpose(Image.open(sup_dir / info["file_name"]).convert("RGB"))
        w, h = img_orig.size
        mask_orig = support_mask(coco, img_id, h, w, True, cls)
        for r in range(rounds_p + 1):
            if r == 0:
                cur_img, cur_mask = img_orig, mask_orig
            else:
                found = False
                for _ in range(5):
                    ri, rm = augment_pair_proto(img_orig, mask_orig, pc, patch)
                    if 1 in rm or 2 in rm:
                        cur_img, cur_mask, found = ri, rm, True
                        break
                if not found:
                    continue
            feat, (hf, wf) = ext.get_patch_features(cur_img, size=None)
            feat = feat.cpu()
            pfg, pjt, pst = (get_prob_map(cur_mask, v, hf, wf) for v in (1, 2, 3))
            idx_fg = (pfg > pc["fg_min"]) & (pjt < pc["joint_max_for_fg"])
            idx_joint = pjt > pc["joint_min"]
            idx_struct = pst > pc["struct_min"]
            idx_normal = (pfg < pc["normal_max"]) & (pjt < pc["normal_max"]) & (pst < pc["normal_max"])
            for k, idx in (("fg", idx_fg), ("joint", idx_joint), ("struct", idx_struct)):
                if idx.any():
                    pf[k].append(feat[idx])
            cn = feat[idx_normal]
            if cn.shape[0] > pc["normal_cap"]:
                cn = cn[torch.randperm(cn.shape[0])[:pc["normal_cap"]]]
            if cn.shape[0] > 0:
                pf["normal"].append(cn)
        if stopped(out):
            return None
    t["proto_features"] = now() - t0
    print("proto feats", {k: sum(len(x) for x in v) for k, v in pf.items()}, flush=True)

    # ---- 2. K-Means prototypes (elbow search for K)
    t0 = now()
    all_bg = pf["joint"] + pf["struct"] + pf["normal"]
    if dry:
        k_fg, k_bg = pc["dry_run_k"]["fg"], pc["dry_run_k"]["bg"]
    else:
        k_fg = find_optimal_k(pf["fg"], pc["fg_k_range"], pc["kmeans_batch"], seed)
        k_bg = find_optimal_k(all_bg, pc["bg_k_range"], pc["kmeans_batch"], seed)
    p_fg = fast_cluster(pf["fg"], k_fg, pc["kmeans_batch"], seed)
    p_bg = fast_cluster(all_bg, k_bg, pc["kmeans_batch"], seed)
    t["kmeans"] = now() - t0
    print(f"K-Means: FG K={k_fg} BG K={k_bg}", flush=True)
    del pf, all_bg
    if stopped(out):
        return None

    # ---- 3. MLP-branch features (square resize, no EXIF transpose as in the notebook)
    t0 = now()
    set_seed(seed)
    mf = {"fg": [], "joint": [], "struct": [], "normal": []}
    proxy = None   # (features, fg fraction) of the unaugmented support view, for the learning curve
    for img_id in sup_ids:
        info = coco.loadImgs(img_id)[0]
        img_orig = Image.open(sup_dir / info["file_name"]).convert("RGB")
        w, h = img_orig.size
        mask_orig = support_mask(coco, img_id, h, w, False, cls)
        for r in range(rounds_m + 1):
            if r == 0:
                cur_img, cur_mask = img_orig, mask_orig
            else:
                for _ in range(3):
                    cur_img, cur_mask = augment_pair_mlp(img_orig, mask_orig, mc)
                    if 1 in cur_mask or 2 in cur_mask:
                        break
            feat, (hf, wf) = ext.get_patch_features(cur_img, size=mc["size"])
            feat = feat.cpu()
            pfg, pjt, pst = (get_prob_map(cur_mask, v, hf, wf) for v in (1, 2, 3))
            if r == 0 and proxy is None:
                proxy = (feat.clone(), (pfg > 0.5).numpy().astype(np.uint8))
            idx_fg = (pfg > mc["fg_min"]) & (pjt < mc["joint_max_for_fg"])
            idx_joint = pjt > mc["joint_min"]
            idx_struct = pst > mc["struct_min"]
            idx_normal = (pfg < mc["normal_max"]) & (pjt < mc["normal_max"]) & (pst < mc["normal_max"])
            for k, idx in (("fg", idx_fg), ("joint", idx_joint), ("struct", idx_struct)):
                if idx.any():
                    mf[k].append(feat[idx])
            cn = feat[idx_normal]
            if cn.shape[0] > mc["normal_cap"]:
                cn = cn[torch.randperm(cn.shape[0])[:mc["normal_cap"]]]
            if cn.shape[0] > 0:
                mf["normal"].append(cn)
    t["mlp_features"] = now() - t0
    print("MLP feats", {k: sum(len(x) for x in v) for k, v in mf.items()}, flush=True)

    # ---- 4. MLP training
    t0 = now()
    torch.set_grad_enabled(True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    def cat(lst):
        return torch.cat(lst, 0).float().cpu() if lst else torch.zeros((0, 1024))

    t_fg, t_joint, t_struct, t_normal = cat(mf["fg"]), cat(mf["joint"]), cat(mf["struct"]), cat(mf["normal"])
    if len(t_joint) > 0:
        rep = len(t_fg) // len(t_joint)
        if rep > 1:
            t_joint = t_joint.repeat(rep, 1)
    if len(t_normal) > mc["normal_total_cap"]:
        t_normal = t_normal[torch.randperm(len(t_normal))[:mc["normal_total_cap"]]]
    x_all = torch.cat([t_fg, t_joint, t_struct, t_normal], 0)
    y_all = torch.cat([torch.ones(len(t_fg)), torch.zeros(len(t_joint)), torch.zeros(len(t_struct)),
                       torch.zeros(len(t_normal))]).long()
    loader = DataLoader(TensorDataset(x_all, y_all), batch_size=mc["batch_size"], shuffle=True)
    mlp = PatchClassifier(x_all.shape[1], mc["hidden"], mc["dropout"]).to(DEVICE)
    mlp.train()
    crit = nn.CrossEntropyLoss(label_smoothing=mc["label_smoothing"])
    opt = optim.AdamW(mlp.parameters(), lr=mc["lr"], weight_decay=mc["weight_decay"])
    tl = c = n = 0
    for epoch in range(1, epochs + 1):
        tl = c = n = 0
        for bx, by in loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            bx = bx + torch.randn_like(bx) * mc["feature_noise"]
            opt.zero_grad()
            lo = mlp(bx)
            loss = crit(lo, by)
            loss.backward()
            opt.step()
            tl += loss.item()
            c += (lo.argmax(1) == by).sum().item()
            n += by.size(0)
        if epoch % mc["log_every"] == 0 or epoch == epochs:
            mlp.eval()
            with torch.no_grad():
                p = F.softmax(mlp(proxy[0].to(DEVICE)), dim=1)[:, 1].cpu().numpy()
            mlp.train()
            log_curve(out, epoch, 100.0 * compute_iou((p > cfg["fusion"]["threshold"]).astype(np.uint8), proxy[1]))
        if stopped(out):
            return None
    print(f"MLP: {len(x_all)} samples, final loss {tl / max(1, len(loader)):.4f} acc {c / max(1, n):.4f}",
          flush=True)
    mlp.eval()
    torch.set_grad_enabled(False)
    t["mlp_train"] = now() - t0
    print("build times", {k: round(v, 1) for k, v in t.items()}, flush=True)
    model = {"p_fg": p_fg.cpu(), "p_bg": p_bg.cpu(), "mlp": mlp.state_dict(), "k_fg": k_fg, "k_bg": k_bg,
             "input_dim": int(x_all.shape[1])}
    md = out / "model"
    md.mkdir(parents=True, exist_ok=True)
    torch.save(model, md / "model.pt.tmp")
    os.replace(md / "model.pt.tmp", md / "model.pt")
    (md / "build_times.json").write_text(json.dumps(t))
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return model


# ---------------------------------------------------------------------------------------------------- inference
class Segmenter:
    def __init__(self, ext: DINOv3Extractor, model: dict, cfg: dict):
        self.ext, self.cfg = ext, cfg
        self.p_fg = F.normalize(model["p_fg"].to(DEVICE), dim=1)
        self.p_bg = F.normalize(model["p_bg"].to(DEVICE), dim=1)
        mc = cfg["mlp"]
        self.mlp = PatchClassifier(model["input_dim"], mc["hidden"], mc["dropout"]).to(DEVICE)
        self.mlp.load_state_dict(model["mlp"])
        self.mlp.eval()
        self.k_fg = min(cfg["proto"]["topk_fg"], self.p_fg.shape[0])
        self.k_bg = min(cfg["proto"]["topk_bg"], self.p_bg.shape[0])

    @torch.no_grad()
    def proto_single(self, img_pil, flip):
        pc, patch = self.cfg["proto"], int(self.cfg["patch_size"])
        w_o, h_o = img_pil.size
        s, l = (pc["infer_size"][0] // patch) * patch, (pc["infer_size"][1] // patch) * patch
        h_in, w_in = (l, s) if h_o > w_o else (s, l)
        img = ImageOps.mirror(img_pil) if flip else img_pil
        img = img.resize((w_in, h_in), Image.BICUBIC)
        out = self.ext.tokens(self.ext.preprocess(img, size=None))
        _, d, hf, wf = out.shape
        feat = F.normalize(out.squeeze(0).permute(1, 2, 0).reshape(-1, d), dim=1)
        vf, _ = torch.mm(feat, self.p_fg.t()).topk(self.k_fg, dim=1)
        vb, _ = torch.mm(feat, self.p_bg.t()).topk(self.k_bg, dim=1)
        probs = F.softmax(torch.cat([vf, vb], 1) / pc["temperature"], dim=1)
        score = probs[:, :self.k_fg].sum(1).view(1, 1, hf, wf)
        pm = F.interpolate(score, size=(h_o, w_o), mode="bilinear", align_corners=False).squeeze().cpu().numpy()
        return np.fliplr(pm) if flip else pm

    @torch.no_grad()
    def mlp_single(self, img_pil, flip):
        w_o, h_o = img_pil.size
        img = img_pil.transpose(Image.FLIP_LEFT_RIGHT) if flip else img_pil
        feat = F.normalize(self.ext.tokens(self.ext.preprocess(img, size=self.cfg["mlp"]["size"])), dim=1)
        _, d, hf, wf = feat.shape
        score = F.softmax(self.mlp(feat.permute(0, 2, 3, 1).reshape(-1, d)), dim=1)[:, 1].view(1, 1, hf, wf)
        pm = F.interpolate(score, size=(h_o, w_o), mode="bilinear", align_corners=False).squeeze().cpu().numpy()
        return np.fliplr(pm) if flip else pm

    def score(self, img):
        tta = self.cfg["boosters"]["tta"]
        pp = self.proto_single(img, False)
        pm = self.mlp_single(img, False)
        if tta:
            pp = (pp + self.proto_single(img, True)) / 2.0
            pm = (pm + self.mlp_single(img, True)) / 2.0
        a = self.cfg["fusion"]["alpha"]
        return a * pp + (1 - a) * pm

    def predict(self, img):
        b = self.cfg["boosters"]
        s = self.score(img)
        if b["crf"]:
            pred = apply_dense_crf(np.array(img), s, b["crf_params"])
            if pred.sum() > 0:
                import skimage.morphology as morph
                pred = morph.remove_small_objects(pred.astype(bool), min_size=b["min_size"]).astype(np.uint8)
            return pred
        pred = (s > self.cfg["fusion"]["threshold"]).astype(np.uint8)
        if b["morph"] and pred.sum() > 0:
            import skimage.morphology as morph
            pred = morph.binary_opening(pred, morph.disk(1)).astype(np.uint8)
            pred = morph.remove_small_objects(pred.astype(bool), min_size=b["min_size"]).astype(np.uint8)
        return pred


def apply_dense_crf(img_np, prob_map, p):
    import pydensecrf.densecrf as dcrf
    from pydensecrf.utils import unary_from_softmax
    diag = getattr(dcrf, "DIAG_KERNEL", None) or dcrf.KernelType.DIAG_KERNEL
    norm = getattr(dcrf, "NORMALIZE_SYMMETRIC", None) or dcrf.NormalizationType.NORMALIZE_SYMMETRIC
    h, w = prob_map.shape
    ps = np.clip(np.stack([1 - prob_map, prob_map], axis=0), 1e-6, 1.0).astype(np.float32)
    d = dcrf.DenseCRF2D(w, h, 2)
    d.setUnaryEnergy(unary_from_softmax(ps))
    d.addPairwiseGaussian(sxy=(p["pos_xy"], p["pos_xy"]), compat=p["pos_w"], kernel=diag, normalization=norm)
    d.addPairwiseBilateral(sxy=(p["bi_xy"], p["bi_xy"]), srgb=(p["bi_rgb"],) * 3,
                           rgbim=np.ascontiguousarray(img_np), compat=p["bi_w"], kernel=diag, normalization=norm)
    q = d.inference(p["iters"])
    return np.argmax(q, axis=0).reshape((h, w)).astype(np.uint8)


def load_image(path: Path):
    return ImageOps.exif_transpose(Image.open(path).convert("RGB"))


def predict_split(seg: Segmenter, split: str, files: list[str], out: Path, cfg: dict) -> bool:
    """Writes out/pred/<split>/<id>.png for every file; False if stopped."""
    t0 = time.perf_counter()
    for i, fn in enumerate(files):
        if stopped(out):
            return False
        img = load_image(data_view() / split / fn)
        pred = seg.predict(img)
        write_mask(out / "pred" / split / (Path(fn).stem + ".png"), pred, cfg["png_compress_level"])
        if i % 10 == 9 and DEVICE.type == "cuda":
            torch.cuda.empty_cache()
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
    out = outputs_dir()
    t_start = time.perf_counter()
    ext = DINOv3Extractor(cfg)
    print(f"backbone loaded in {time.perf_counter() - t_start:.1f}s on {DEVICE}", flush=True)
    if a.predict_only:
        src = Path(os.environ.get("RSI_TRAIN_OUTPUTS") or out) / "model" / "model.pt"
        model = torch.load(src, map_location="cpu", weights_only=True)
        torch.set_grad_enabled(False)
        predict_split(Segmenter(ext, model, cfg), "val", read_split("val"), out, cfg)
        return 0
    seed = int(cfg["base_seed"]) + a.seed
    model = build(ext, cfg, seed, out, a.dry_run)
    if model is None:
        print("STOP: exiting after build was interrupted", flush=True)
        return 0
    torch.set_grad_enabled(False)
    seg = Segmenter(ext, model, cfg)
    jobs = [("val", read_split("val"))]
    for split, files in jobs:
        if a.dry_run:
            files = files[:cfg["dry_run"]["n_images"]]
        if not predict_split(seg, split, files, out, cfg):
            print("STOP: exiting during prediction", flush=True)
            return 0
    print(f"total wall {time.perf_counter() - t_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
