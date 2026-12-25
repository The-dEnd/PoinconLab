"""ResNet34 construction and the exact save/load contract of Crop-Search-DSP.

The app (run_ML.py) does:
    LE = joblib.load('models/label_encoder.pkl')
    resnet = models.resnet34(weights=None)
    resnet.fc = torch.nn.Linear(resnet.fc.in_features, len(LE.classes_))
    resnet.load_state_dict(torch.load('models/best_resnet34_weights.pth'))
so the weights file MUST be a plain torchvision-resnet34 state_dict and the output
index i MUST correspond to LE.classes_[i].
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder
from torch import nn
from torchvision import models

WEIGHTS_NAME = "best_resnet34_weights.pth"
ENCODER_NAME = "label_encoder.pkl"


def make_label_encoder(classes) -> LabelEncoder:
    le = LabelEncoder()
    le.fit(sorted({str(c) for c in classes}))
    return le


def build_model(num_classes: int, init_from: str = "imagenet") -> nn.Module:
    """init_from: 'imagenet' | 'none' | path to a .pth (backbone is loaded, classifier is re-initialised
    when its size differs)."""
    init = str(init_from)
    if init == "imagenet":
        model = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
    else:
        model = models.resnet34(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    if init not in ("imagenet", "none", "None", ""):
        p = Path(init).expanduser()
        if not p.exists():
            raise SystemExit(f"train.init_from: file not found: {p}")
        sd = torch.load(p, map_location="cpu")
        if "state_dict" in sd:  # tolerate wrapped checkpoints
            sd = sd["state_dict"]
        own = model.state_dict()
        keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        skipped = [k for k in sd if k not in keep]
        model.load_state_dict(keep, strict=False)
        print(f"[init] loaded {len(keep)} tensors from {p.name}; skipped {len(skipped)} "
              f"({', '.join(skipped[:4])}{'...' if len(skipped) > 4 else ''})")
    return model


def save_for_dsp(model: nn.Module, label_encoder: LabelEncoder, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(cpu_sd, out_dir / WEIGHTS_NAME)
    joblib.dump(label_encoder, out_dir / ENCODER_NAME)
    with open(out_dir / "classes.json", "w", encoding="utf-8") as f:
        json.dump([str(c) for c in label_encoder.classes_], f)


def load_for_inference(weights: Path, encoder: Path, device="cpu"):
    """Load exactly like the app does. Returns (model, label_encoder)."""
    le = joblib.load(encoder)
    model = models.resnet34(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(le.classes_))
    model.load_state_dict(torch.load(weights, map_location=device))
    return model.to(device).eval(), le


def check_dsp_contract(weights: Path, encoder: Path, class_regex: str = r"^[1-9]\d{3}$",
                       normalize: bool = False) -> tuple[list[str], list[str]]:
    """Run the app's loading code + a forward pass. Returns (errors, warnings)."""
    errors, warnings = [], []
    try:
        model, le = load_for_inference(weights, encoder)
    except Exception as e:
        return [f"app-style loading failed: {type(e).__name__}: {e}"], warnings
    n = len(le.classes_)
    try:
        with torch.no_grad():
            probs = torch.softmax(model(torch.rand(1, 3, 224, 224)), 1).squeeze(0)
            top_p, top_i = torch.topk(probs, k=min(5, n))
        labels = le.inverse_transform(top_i.numpy())
        if abs(float(probs.sum()) - 1) > 1e-3 or len(labels) != min(5, n):
            errors.append("forward pass produced unexpected output")
    except Exception as e:
        errors.append(f"forward pass / inverse_transform failed: {type(e).__name__}: {e}")
    bad = [str(c) for c in le.classes_ if not re.fullmatch(class_regex, str(c))]
    if bad:
        warnings.append(f"{len(bad)} class id(s) are not 4-digit die ids (the app's pretty() expects "
                        f"'X0YY'): {bad[:8]}")
    if normalize:
        warnings.append("this model was trained WITH ImageNet normalisation: Crop-Search-DSP/run_ML.py must "
                        "add transforms.Normalize(mean, std) to resnetTransform, otherwise predictions are wrong.")
    if n < 5:
        warnings.append("fewer than 5 classes: the app shows 5 suggestions")
    return errors, warnings
