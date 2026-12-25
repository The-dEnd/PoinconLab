#!/usr/bin/env python
"""Step 1 - turn (pictures + annotation CSV) into a clean crop dataset with a frozen split.

    python prepare_dataset.py --config config.yaml

Writes to prepare.out_dir:
    crops/<class_id>/*.png   one padded crop per annotation (browse them to spot labelling errors)
    manifest.csv             one row per crop: class, sherd group, box inside the crop, split
    dropped_rows.csv         every CSV row that was NOT used, with the reason
    annotations_square.csv   the boxes that were used, expressed relative to the (centre-cropped) square picture
    class_counts.csv         samples per class and per split
    summary.txt              what happened
The split is frozen here: re-running training never changes which crops are in the test set.
"""
import argparse
import shutil

import pandas as pd

from poincon.config import add_common_args, config_from_args, resolve
from poincon.data import build_crops, load_annotations
from poincon.splits import group_stratified_split, split_summary


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter))
    ap.add_argument("--force", action="store_true", help="rebuild (and re-split!) even if the dataset exists")
    args = ap.parse_args()
    cfg = config_from_args(args)
    d, p = cfg["data"], cfg["prepare"]

    out = resolve(cfg, p["out_dir"])
    if (out / "manifest.csv").exists():
        if not args.force:
            raise SystemExit(f"{out}/manifest.csv already exists. The split is frozen on purpose; "
                             f"use --force to rebuild everything (this changes the test set).")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    csv_path, images_dir = resolve(cfg, d["csv_path"]), resolve(cfg, d["images_dir"])
    if not csv_path.exists():
        raise SystemExit(f"CSV not found: {csv_path}  (see data.csv_path in config.yaml)")
    if not images_dir.exists():
        raise SystemExit(f"Pictures folder not found: {images_dir}  (see data.images_dir in config.yaml)")

    kept, dropped_ann = load_annotations(csv_path, d)
    n_csv = len(kept) + len(dropped_ann)
    manifest, dropped_img, n_nonsquare = build_crops(kept, images_dir, out, d, p)
    if manifest.empty:
        raise SystemExit("No crop could be produced. Check data.images_dir and the 'image' column.")

    fractions = {"train": 1 - p["val_fraction"] - p["test_fraction"], "val": p["val_fraction"], "test": p["test_fraction"]}
    manifest["split"] = group_stratified_split(manifest["group"], manifest["class_id"], fractions,
                                               seed=p["seed"], rare_min_samples=p["rare_class_min_samples"])
    manifest.to_csv(out / "manifest.csv", index=False)
    (manifest[["row_id", "image", "class_id", "group", "pic_w", "pic_h", "sq_cx", "sq_cy", "sq_w", "sq_h", "visible"]]
     .rename(columns={"sq_cx": "x_center", "sq_cy": "y_center", "sq_w": "width", "sq_h": "height",
                      "visible": "visible_fraction"})
     .sort_values("row_id").to_csv(out / "annotations_square.csv", index=False))

    dropped = pd.concat([dropped_ann, dropped_img]).sort_values("row_id")
    dropped.to_csv(out / "dropped_rows.csv", index=False)
    counts = manifest.pivot_table(index="class_id", columns="split", values="row_id", aggfunc="count", fill_value=0)
    counts.insert(0, "total", counts.sum(axis=1))
    counts.sort_index().to_csv(out / "class_counts.csv")

    lines = [f"CSV rows read          : {n_csv}",
             f"rows dropped           : {len(dropped)}"]
    for reason, n in dropped.reason.value_counts().items():
        lines.append(f"    {n:5d}  {reason}")
    lines += [f"crops produced         : {len(manifest)}   ({manifest.class_id.nunique()} classes, "
              f"{manifest['group'].nunique()} sherd groups)",
              (f"non-square pictures    : {n_nonsquare} (centre-cropped to a square; coordinates read as relative to the "
               f"{d['coordinates_relative_to']} picture"
               + ("" if d["coordinates_relative_to"] == "square" else f", {int((manifest.visible < 0.999).sum())} boxes clipped to the square")
               + ")") if d["square_crop"] else "square_crop disabled",
              "split (grouped by sherd, stratified by class):", split_summary(manifest)]
    few = counts[counts["total"] < 5]
    if len(few):
        lines.append(f"warning: {len(few)} classes have fewer than 5 samples (expect poor accuracy on them): "
                     + ", ".join(few.index[:15]) + (" ..." if len(few) > 15 else ""))
    summary = "\n".join(lines)
    (out / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    print(f"\nDataset written to {out}\nNext: python train.py --config {args.config}")


if __name__ == "__main__":
    main()
