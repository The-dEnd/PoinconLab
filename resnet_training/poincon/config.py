"""Configuration: defaults + YAML file + command-line overrides.

All scripts share the same config file. Relative paths in the file are resolved
relative to the folder that contains the config file, so the scripts can be run
from anywhere (or from Colab / Google Drive).
"""
from __future__ import annotations

import argparse
import copy
import datetime
from pathlib import Path

import yaml

DEFAULTS = {
    "run_name": None,  # None -> "resnet34_<timestamp>"
    "data": {
        "images_dir": "data/pictures",
        "csv_path": "data/annotations.csv",
        "csv_sep": ";",
        "csv_encoding": "utf-8",
        "csv_decimal": ".",
        # Column names in YOUR csv. Box coordinates must be YOLO style:
        # normalised (0..1) centre x / centre y / width / height.
        "columns": {
            "image": "Picture name/number",
            "x_center": "x_center",
            "y_center": "y_center",
            "width": "width",
            "height": "height",
            "class_id": "Die Type (clean)",
            "group": "Label",  # sherd identifier; null -> every picture is its own group
        },
        # A class id is kept only if it matches this regex (4 digits, family 1-9).
        # Everything else ("family only" labels such as "1", typos such as "106") is dropped.
        "class_regex": r"^[1-9]\d{3}$",
        # Group values meaning "unknown sherd": the picture itself is then used as group.
        "ignore_groups": ["", "0"],
        "min_box_px": 16,  # boxes smaller than this (in pixels) are dropped
        "square_crop": True,  # centre-crop non-square pictures to min(L, W), as the app does
        # For NON-square pictures, which picture the box coordinates refer to:
        #   original -> the picture as you supply it (default); converted to the square frame automatically
        #   square   -> coordinates were already made on the centred min(L, W) square
        # (identical for square pictures)
        "coordinates_relative_to": "original",
        # After conversion a box may stick out of the square (die in the cropped-away strip). It is clipped
        # to the square; if less than this share of its area remains it is dropped (and reported).
        "min_visible_fraction": 0.7,
        # Keep only rows matching these values, e.g. {"Die visible": [1]}. Empty = keep all.
        "row_filters": {},
    },
    "prepare": {
        "out_dir": "work/dataset",
        "margin": 0.3,  # context kept around each box (fraction of box size), used for augmentation
        "max_crop_side": 640,  # larger crops are downscaled (0 = never)
        "crop_format": "png",  # png | jpg
        "val_fraction": 0.15,
        "test_fraction": 0.15,
        "seed": 42,
        # Classes with fewer samples than this go entirely to train (too rare to evaluate).
        "rare_class_min_samples": 3,
    },
    "preprocess": {
        "input_size": 224,
        # False = exactly what the app does today (Resize + ToTensor).
        # True requires a 2-line change in Crop-Search-DSP/run_ML.py (see README).
        "imagenet_normalize": False,
    },
    "train": {
        "outputs_dir": "outputs",
        "init_from": "imagenet",  # imagenet | none | path/to/weights.pth
        "epochs": 40,
        "batch_size": 32,
        "lr": 1e-3,
        "backbone_lr_mult": 0.2,  # backbone lr = lr * this (use 1.0 with init_from: none)
        "weight_decay": 1e-4,
        "warmup_epochs": 2,
        "label_smoothing": 0.1,
        "class_balance": "sqrt",  # none | sqrt | inverse  (over-sampling of rare classes)
        "select_metric": "top1",  # top1 | top3 | top5 | loss  (on the validation set)
        "patience": 12,  # early stopping, in epochs (0 = off)
        "num_workers": 2,
        "amp": True,  # mixed precision, only used on GPU
        "seed": 42,
        "device": "auto",  # auto | cpu | cuda
        "augment": {
            "rotate_deg": 10,
            "box_jitter": 0.10,  # random shift/scale of the box, mimics YOLO box noise
            "brightness": 0.25,
            "contrast": 0.25,
            "saturation": 0.10,
            "blur_p": 0.2,
            "hflip": False,  # mirrored dies may be different dies: keep False unless an expert says otherwise
        },
    },
}


def deep_update(base: dict, new: dict) -> dict:
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def _apply_override(cfg: dict, assignment: str) -> None:
    if "=" not in assignment:
        raise SystemExit(f"--set expects key=value (got '{assignment}')")
    key, value = assignment.split("=", 1)
    node = cfg
    parts = key.strip().split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = yaml.safe_load(value)


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    path = Path(path).resolve()
    cfg = copy.deepcopy(DEFAULTS)
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            deep_update(cfg, yaml.safe_load(f) or {})
    else:
        raise SystemExit(f"Config file not found: {path}")
    for ov in overrides or []:
        _apply_override(cfg, ov)
    cfg["_base_dir"] = str(path.parent)
    cfg["_config_path"] = str(path)
    if not cfg.get("run_name"):
        cfg["run_name"] = "resnet34_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return cfg


def resolve(cfg: dict, p: str | Path) -> Path:
    p = Path(p).expanduser()
    return p if p.is_absolute() else (Path(cfg["_base_dir"]) / p).resolve()


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    here = Path(__file__).resolve().parent.parent / "config.yaml"
    parser.add_argument("--config", default=str(here), help="path to config.yaml")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE", help="override a config value, e.g. --set train.epochs=5")
    return parser


def config_from_args(args) -> dict:
    return load_config(args.config, args.overrides)
