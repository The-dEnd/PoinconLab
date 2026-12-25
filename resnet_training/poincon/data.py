"""Annotations -> crops -> PyTorch dataset.

Everything here mirrors what Crop-Search-DSP (run_ML.py) does at inference time:
  * non-square pictures are centre-cropped to a square (picCropper.cropToSquare); box coordinates given
    relative to the ORIGINAL picture are converted to that square frame first (to_square_frame);
  * a detected box is turned into pixels with int() truncation and clamped to the picture;
  * the crop is resized to 224x224 (PIL, bilinear) and converted with ToTensor().
No EXIF rotation is applied, on purpose: the app does not apply it either.
"""
from __future__ import annotations

import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms
import torchvision.transforms.functional as TF

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- geometry
def square_box(width: int, height: int):
    """Same as picCropper.cropToSquare (PIL box: left, upper, right, lower)."""
    if width > height:
        return (round((width - height) / 2), 0, round((width + height) / 2), height)
    if height > width:
        return (0, round((height - width) / 2), width, round((height + width) / 2))
    return (0, 0, width, height)


def to_square_frame(cx, cy, w, h, W0, H0, crop_box, W, H):
    """Convert a box (normalised, relative to the original W0 x H0 picture) to the frame of the
    centre-cropped square picture (W x H, cut out with ``crop_box``).

    In pixels this is just "subtract the crop offset" - e.g. (W0 - H0) / 2 on x for a landscape
    picture - followed by re-normalising with the square's size. The box is clipped to the square.
    Returns (cx, cy, w, h, visible_fraction) or None if the box is entirely outside the square.
    ``visible_fraction`` is the share of the box area that survives the clipping.
    """
    x0, y0 = crop_box[0], crop_box[1]
    ax1, ax2 = (cx - w / 2) * W0 - x0, (cx + w / 2) * W0 - x0
    ay1, ay2 = (cy - h / 2) * H0 - y0, (cy + h / 2) * H0 - y0
    area = (ax2 - ax1) * (ay2 - ay1)
    bx1, bx2 = min(max(ax1, 0.0), W), min(max(ax2, 0.0), W)
    by1, by2 = min(max(ay1, 0.0), H), min(max(ay2, 0.0), H)
    inter = max(bx2 - bx1, 0.0) * max(by2 - by1, 0.0)
    if inter <= 0 or area <= 0:
        return None
    return ((bx1 + bx2) / 2 / W, (by1 + by2) / 2 / H, (bx2 - bx1) / W, (by2 - by1) / H, inter / area)


def box_to_pixels(cx: float, cy: float, bw: float, bh: float, W: int, H: int):
    """Normalised YOLO box -> integer pixel box, exactly as run_ML.py computes it."""
    x1 = max(int((cx - bw / 2) * W), 0)
    x2 = min(max(int((cx + bw / 2) * W), 0), W)
    y1 = max(int((cy - bh / 2) * H), 0)
    y2 = min(max(int((cy + bh / 2) * H), 0), H)
    return x1, y1, x2, y2


# --------------------------------------------------------------------------- annotations
def _norm_value(v) -> str:
    v = str(v).strip()
    m = re.fullmatch(r"(-?\d+)\.0+", v)  # "1020.0" -> "1020"
    return m.group(1) if m else v


def _to_float(series: pd.Series, decimal: str) -> pd.Series:
    s = series.astype(str).str.strip()
    if decimal == ",":
        s = s.str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")


def load_annotations(csv_path: Path, d: dict):
    """Read + clean the annotation CSV.

    Returns (kept, dropped). ``kept`` has columns:
    row_id, image, cx, cy, w, h, class_id, group. ``dropped`` lists every rejected
    row with the reason, so the annotation team can fix the source file.
    """
    cols = d["columns"]
    raw = pd.read_csv(csv_path, sep=d["csv_sep"], encoding=d["csv_encoding"],
                      dtype=str, keep_default_na=False)
    needed = [cols[k] for k in ("image", "x_center", "y_center", "width", "height", "class_id")]
    missing = [c for c in needed if c not in raw.columns]
    if missing:
        raise SystemExit(f"Columns {missing} not found in {csv_path}.\n"
                         f"Columns available: {list(raw.columns)}\n"
                         f"Fix 'data.columns' in config.yaml (and check data.csv_sep).")

    df = pd.DataFrame({
        "row_id": np.arange(len(raw)),
        "image": raw[cols["image"]].str.strip(),
        "cx": _to_float(raw[cols["x_center"]], d["csv_decimal"]),
        "cy": _to_float(raw[cols["y_center"]], d["csv_decimal"]),
        "w": _to_float(raw[cols["width"]], d["csv_decimal"]),
        "h": _to_float(raw[cols["height"]], d["csv_decimal"]),
        "class_raw": raw[cols["class_id"]].map(_norm_value),
    })
    gcol = cols.get("group")
    if gcol and gcol in raw.columns:
        ignore = {_norm_value(x) for x in d.get("ignore_groups", [])}
        g = raw[gcol].map(_norm_value)
        df["group"] = np.where(g.isin(ignore), "pic:" + df["image"], g)
    else:
        if gcol:
            print(f"[warn] group column '{gcol}' not found: every picture is treated as its own group")
        df["group"] = "pic:" + df["image"]

    dropped = []

    def drop(mask, reason):
        nonlocal df
        if mask.any():
            part = df[mask][["row_id", "image", "class_raw"]].copy()
            part["reason"] = reason
            dropped.append(part)
            df = df[~mask]

    for col, allowed in (d.get("row_filters") or {}).items():
        if col not in raw.columns:
            raise SystemExit(f"row_filters: column '{col}' not in csv")
        allowed = {_norm_value(a) for a in (allowed if isinstance(allowed, list) else [allowed])}
        ok = raw.loc[df.index, col].map(_norm_value).isin(allowed)
        drop(~ok, f"filtered out by row_filters[{col}]")

    drop(df[["cx", "cy", "w", "h"]].isna().any(axis=1), "missing or non-numeric coordinates")
    df = df.copy()
    x1, x2 = (df.cx - df.w / 2).clip(0, 1), (df.cx + df.w / 2).clip(0, 1)
    y1, y2 = (df.cy - df.h / 2).clip(0, 1), (df.cy + df.h / 2).clip(0, 1)
    drop((df.w <= 0) | (df.h <= 0) | (x2 <= x1) | (y2 <= y1), "invalid box (negative/zero size or outside picture)")
    df = df.copy()
    x1, x2 = (df.cx - df.w / 2).clip(0, 1), (df.cx + df.w / 2).clip(0, 1)
    y1, y2 = (df.cy - df.h / 2).clip(0, 1), (df.cy + df.h / 2).clip(0, 1)
    df["cx"], df["cy"], df["w"], df["h"] = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1

    drop(~df.class_raw.str.fullmatch(d["class_regex"]),
         "class id not a valid die id (family-only or malformed)")
    df = df.rename(columns={"class_raw": "class_id"})
    dropped = pd.concat(dropped) if dropped else pd.DataFrame(columns=["row_id", "image", "class_raw", "reason"])
    return df.reset_index(drop=True), dropped


def index_images(images_dir: Path) -> dict:
    """Map exact name / lower-case name / stem -> path (recursive)."""
    idx = {}
    for p in sorted(Path(images_dir).rglob("*")):
        if p.suffix.lower() in IMAGE_EXTS:
            for key in (p.name, p.name.lower(), p.stem.lower()):
                idx.setdefault(key, p)
    return idx


def find_image(index: dict, name: str):
    p = Path(name)
    return index.get(name) or index.get(name.lower()) or index.get(p.stem.lower())


# --------------------------------------------------------------------------- crops
def build_crops(df: pd.DataFrame, images_dir: Path, out_dir: Path, d: dict, p: dict, progress=True):
    """Cut one padded crop per annotation. Returns (manifest, dropped)."""
    from tqdm import tqdm

    index = index_images(images_dir)
    if not index:
        raise SystemExit(f"No pictures found in {images_dir}")
    margin, cap = float(p["margin"]), int(p["max_crop_side"])
    fmt = p["crop_format"].lower().lstrip(".")
    rows, dropped, n_nonsquare = [], [], 0
    frame = d.get("coordinates_relative_to", "original")
    if frame not in ("original", "square"):
        raise SystemExit("data.coordinates_relative_to must be 'original' or 'square'")

    groups = list(df.groupby("image", sort=False))
    for image, sub in tqdm(groups, desc="cropping", disable=not progress):
        path = find_image(index, image)
        if path is None:
            dropped += [(r.row_id, image, r.class_id, "picture not found in images_dir") for r in sub.itertuples()]
            continue
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:  # corrupt file
            dropped += [(r.row_id, image, r.class_id, f"picture unreadable ({type(e).__name__})") for r in sub.itertuples()]
            continue
        W0, H0 = img.size
        convert = False
        if d["square_crop"] and W0 != H0:
            cbox = square_box(W0, H0)
            img = img.crop(cbox)
            n_nonsquare += 1
            convert = frame == "original"
        W, H = img.size
        for r in sub.itertuples():
            cx, cy, bw, bh, visible = r.cx, r.cy, r.w, r.h, 1.0
            if convert:  # coordinates refer to the original picture -> move them into the square
                res = to_square_frame(cx, cy, bw, bh, W0, H0, cbox, W, H)
                if res is None:
                    dropped.append((r.row_id, image, r.class_id, "box entirely outside the centred square crop"))
                    continue
                cx, cy, bw, bh, visible = res
                if visible < d["min_visible_fraction"]:
                    dropped.append((r.row_id, image, r.class_id,
                                    f"only {visible:.0%} of the box lies inside the centred square crop "
                                    f"(min_visible_fraction={d['min_visible_fraction']})"))
                    continue
            x1, y1, x2, y2 = box_to_pixels(cx, cy, bw, bh, W, H)
            if min(x2 - x1, y2 - y1) < d["min_box_px"]:
                dropped.append((r.row_id, image, r.class_id, f"box smaller than {d['min_box_px']} px"))
                continue
            mx, my = int(round(margin * (x2 - x1))), int(round(margin * (y2 - y1)))
            px1, py1, px2, py2 = max(x1 - mx, 0), max(y1 - my, 0), min(x2 + mx, W), min(y2 + my, H)
            crop = img.crop((px1, py1, px2, py2))
            bx1, by1, bx2, by2 = x1 - px1, y1 - py1, x2 - px1, y2 - py1
            if cap and max(crop.size) > cap:
                s = cap / max(crop.size)
                crop = crop.resize((max(1, round(crop.size[0] * s)), max(1, round(crop.size[1] * s))), Image.LANCZOS)
                bx1, by1, bx2, by2 = bx1 * s, by1 * s, bx2 * s, by2 * s
            rel = Path("crops") / r.class_id / f"{Path(image).stem}_r{r.row_id}.{fmt}"
            (out_dir / rel.parent).mkdir(parents=True, exist_ok=True)
            if fmt in ("jpg", "jpeg"):
                crop.save(out_dir / rel, quality=95)
            else:
                crop.save(out_dir / rel, compress_level=3)
            rows.append({"crop_path": rel.as_posix(), "class_id": r.class_id, "group": r.group,
                         "image": image, "row_id": r.row_id,
                         "bx1": bx1, "by1": by1, "bx2": bx2, "by2": by2,
                         "crop_w": crop.size[0], "crop_h": crop.size[1],
                         "box_w_orig": x2 - x1, "box_h_orig": y2 - y1,
                         "pic_w": W0, "pic_h": H0, "sq_cx": cx, "sq_cy": cy, "sq_w": bw, "sq_h": bh,
                         "visible": visible})
    manifest = pd.DataFrame(rows)
    dropped = pd.DataFrame(dropped, columns=["row_id", "image", "class_raw", "reason"])
    return manifest, dropped, n_nonsquare


# --------------------------------------------------------------------------- transforms / dataset
def make_preprocess(size: int, normalize: bool):
    """The deterministic transform used by the app (plus optional ImageNet normalisation)."""
    tfs = [transforms.Resize((size, size)), transforms.ToTensor()]
    if normalize:
        tfs.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return transforms.Compose(tfs)


def _make_train_post(size: int, normalize: bool, aug: dict):
    tfs = [transforms.Resize((size, size))]
    if aug.get("hflip"):
        tfs.append(transforms.RandomHorizontalFlip())
    if any(aug.get(k, 0) for k in ("brightness", "contrast", "saturation")):
        tfs.append(transforms.ColorJitter(aug.get("brightness", 0), aug.get("contrast", 0), aug.get("saturation", 0)))
    if aug.get("blur_p", 0) > 0:
        tfs.append(transforms.RandomApply([transforms.GaussianBlur(5, (0.1, 1.2))], p=aug["blur_p"]))
    tfs.append(transforms.ToTensor())
    if normalize:
        tfs.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return transforms.Compose(tfs)


class CropDataset(Dataset):
    """Reads padded crops from the manifest.

    eval  : exact annotated box -> resize -> tensor (what the app does with a perfect detection)
    train : rotate around the box centre, jitter box position/size (YOLO boxes are never perfect),
            then photometric augmentation.
    """

    def __init__(self, manifest: pd.DataFrame, root: Path, class_to_idx: dict, train: bool,
                 size: int = 224, normalize: bool = False, aug: dict | None = None):
        self.m = manifest.reset_index(drop=True)
        self.root = Path(root)
        self.train = train
        self.aug = aug or {}
        self.labels = self.m["class_id"].astype(str).map(class_to_idx).to_numpy()
        self.paths = self.m["crop_path"].to_numpy()
        self.boxes = self.m[["bx1", "by1", "bx2", "by2"]].to_numpy(dtype=float)
        self.post = _make_train_post(size, normalize, self.aug) if train else make_preprocess(size, normalize)

    def __len__(self):
        return len(self.m)

    def _window(self, img, box):
        W, H = img.size
        x1, y1, x2, y2 = box
        if self.train:
            cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
            rot = float(self.aug.get("rotate_deg", 0))
            if rot > 0:
                img = TF.rotate(img, random.uniform(-rot, rot), interpolation=TF.InterpolationMode.BILINEAR,
                                center=[cx, cy], fill=0)
            j = float(self.aug.get("box_jitter", 0))
            if j > 0:
                cx += random.uniform(-j, j) * w
                cy += random.uniform(-j, j) * h
                w *= random.uniform(1 - j, 1 + j)
                h *= random.uniform(1 - j, 1 + j)
            nx1, ny1 = max(cx - w / 2, 0), max(cy - h / 2, 0)
            nx2, ny2 = min(cx + w / 2, W), min(cy + h / 2, H)
            if nx2 - nx1 >= 4 and ny2 - ny1 >= 4:
                x1, y1, x2, y2 = nx1, ny1, nx2, ny2
        return img.crop((round(x1), round(y1), round(x2), round(y2)))

    def __getitem__(self, i):
        img = Image.open(self.root / self.paths[i]).convert("RGB")
        crop = self._window(img, self.boxes[i])
        return self.post(crop), int(self.labels[i])


def make_sampler(labels: np.ndarray, mode: str):
    """Over-sample rare classes. sqrt = compromise between none and fully balanced."""
    if mode in (None, "none", False):
        return None
    counts = np.bincount(labels).astype(float)
    power = {"sqrt": 0.5, "inverse": 1.0}[mode]
    w = 1.0 / np.maximum(counts[labels], 1) ** power
    return WeightedRandomSampler(w, num_samples=len(labels), replacement=True)
