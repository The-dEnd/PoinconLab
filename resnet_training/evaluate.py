#!/usr/bin/env python
"""Evaluate any ResNet34 (a run of this template, or the model currently shipped with the app)
on a split of the prepared dataset. Use it to compare old and new models on the SAME test set.

    python evaluate.py --run outputs/<run_name> --split test
    python evaluate.py --weights Crop-Search-DSP/models/best_resnet34_weights.pth \
                       --encoder Crop-Search-DSP/models/label_encoder.pkl --split test

Caveat: if the old model was trained on pictures that are now in your test split, its score is optimistic.
Crops whose class is unknown to the evaluated model are excluded (and counted).
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from poincon.config import add_common_args, config_from_args, resolve
from poincon.data import CropDataset
from poincon.metrics import plot_confusion, predict_logits, summarize
from poincon.model import ENCODER_NAME, WEIGHTS_NAME, load_for_inference


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter))
    ap.add_argument("--run", help="run folder produced by train.py")
    ap.add_argument("--weights")
    ap.add_argument("--encoder")
    ap.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    ap.add_argument("--manifest", help="default: <prepare.out_dir>/manifest.csv")
    ap.add_argument("--out", help="output folder (default: next to the weights)")
    ap.add_argument("--normalize", choices=["yes", "no"], help="force ImageNet normalisation on/off")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    cfg = config_from_args(args)

    if args.run:
        run = Path(args.run).resolve()
        weights, encoder = run / WEIGHTS_NAME, run / ENCODER_NAME
    elif args.weights and args.encoder:
        weights, encoder = Path(args.weights), Path(args.encoder)
        run = weights.resolve().parent
    else:
        raise SystemExit("give --run, or both --weights and --encoder")

    size, norm = cfg["preprocess"]["input_size"], cfg["preprocess"]["imagenet_normalize"]
    meta_path = run / "meta.json"
    if args.run and meta_path.exists():
        meta = json.load(open(meta_path))
        size, norm = meta["input_size"], meta["imagenet_normalize"]
    elif not args.run:
        norm = False  # the model shipped with the app is trained without normalisation
    if args.normalize:
        norm = args.normalize == "yes"

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    model, le = load_for_inference(weights, encoder, device)
    classes = [str(c) for c in le.classes_]
    c2i = {c: i for i, c in enumerate(classes)}

    ds_dir = resolve(cfg, cfg["prepare"]["out_dir"])
    manifest = pd.read_csv(args.manifest or ds_dir / "manifest.csv", dtype={"class_id": str})
    if args.split != "all":
        manifest = manifest[manifest.split == args.split]
    known = manifest.class_id.isin(c2i)
    print(f"{len(manifest)} crops in split '{args.split}'; {int((~known).sum())} excluded "
          f"(class unknown to this model: {sorted(set(manifest.class_id[~known]))[:10]}); normalize={norm}")
    manifest = manifest[known]
    ds = CropDataset(manifest, ds_dir, c2i, False, size, norm)
    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=cfg["train"]["num_workers"])
    logits, y = predict_logits(model, loader, device)
    m, per_class, conf = summarize(logits, y, classes)
    m.update({"split": args.split, "excluded_unknown_class": int((~known).sum()), "weights": str(weights)})

    out = Path(args.out) if args.out else run / f"eval_{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(m, open(out / "metrics.json", "w"), indent=2)
    per_class.to_csv(out / "per_class.csv", index=False)
    conf.to_csv(out / "confusions.csv", index=False)
    plot_confusion(logits, y, classes, out / "confusion.png", f"{args.split} confusion")
    print(f"n={m['n']}  top1 {m['top1']:.3f}  top3 {m['top3']:.3f}  top5 {m['top5']:.3f}  "
          f"family {m['family_accuracy']:.3f}  macro-recall {m['macro_top1_recall']:.3f}\nreport: {out}")


if __name__ == "__main__":
    main()
