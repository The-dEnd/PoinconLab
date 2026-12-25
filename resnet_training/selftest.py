#!/usr/bin/env python
"""Installation check (~1-2 min on CPU, no data and no internet needed).

Builds a tiny synthetic dataset (with deliberately dirty rows) and runs the whole chain:
prepare -> train -> evaluate -> app-contract check.      python selftest.py
"""
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
CLASSES = ["1001", "1002", "1003", "2001", "2002", "2003"]
COLORS = [(200, 40, 40), (40, 160, 60), (50, 70, 200), (220, 180, 30), (160, 60, 170), (30, 170, 170)]


def draw(d, kind, box, color):
    x1, y1, x2, y2 = box
    if kind == 0: d.ellipse(box, fill=color)
    elif kind == 1: d.rectangle(box, fill=color)
    elif kind == 2: d.polygon([((x1 + x2) / 2, y1), (x2, y2), (x1, y2)], fill=color)
    elif kind == 3: d.line([x1, y1, x2, y2], fill=color, width=14); d.line([x1, y2, x2, y1], fill=color, width=14)
    elif kind == 4: d.ellipse(box, outline=color, width=14)
    else:
        for k in range(5): d.line([x1, y1 + k * (y2 - y1) / 4, x2, y1 + k * (y2 - y1) / 4], fill=color, width=8)


def make_data(root: Path):
    random.seed(0)
    (root / "pictures").mkdir(parents=True)
    rows = []
    for ci, cls in enumerate(CLASSES):
        for k in range(10):
            name = f"P_{cls}_{k}.jpg"
            W, H = {0: (360, 320), 1: (320, 360)}.get(k % 5, (320, 320))  # landscape / portrait / square
            img = Image.new("RGB", (W, H), (random.randint(150, 230),) * 3)
            side = min(W, H)
            x0, y0 = (W - side) // 2, (H - side) // 2  # offsets of the centred square
            bw = random.randint(90, 130)
            bx, by = random.randint(20, side - bw - 20), random.randint(20, side - bw - 20)
            draw(ImageDraw.Draw(img), ci % 6, (x0 + bx, y0 + by, x0 + bx + bw, y0 + by + bw), COLORS[ci])
            img.save(root / "pictures" / name, quality=92)
            # coordinates relative to the picture AS SUPPLIED (not to the square): the tool must convert them
            rows.append({"Picture name/number": name, "Label": f"sherd_{ci}_{k // 2}",
                         "x_center": (x0 + bx + bw / 2) / W, "y_center": (y0 + by + bw / 2) / H,
                         "width": bw / W, "height": bw / H, "Die Type (clean)": cls})
    # deliberately dirty rows: all must be reported and dropped (P_1001_0 is a 360x320 landscape picture)
    rows += [{"Picture name/number": "P_1001_0.jpg", "Label": "0", "x_center": .5, "y_center": .5, "width": .2, "height": .2, "Die Type (clean)": "1"},
             {"Picture name/number": "P_1001_1.jpg", "Label": "0", "x_center": .5, "y_center": .5, "width": .2, "height": .2, "Die Type (clean)": "106"},
             {"Picture name/number": "P_1001_2.jpg", "Label": "0", "x_center": .5, "y_center": .5, "width": -.2, "height": .2, "Die Type (clean)": "1001"},
             {"Picture name/number": "missing.jpg", "Label": "0", "x_center": .5, "y_center": .5, "width": .2, "height": .2, "Die Type (clean)": "1001"},
             {"Picture name/number": "P_1001_0.jpg", "Label": "0", "x_center": 5 / 360, "y_center": .5, "width": 10 / 360, "height": .2, "Die Type (clean)": "1001"}]  # in the cropped-away strip
    pd.DataFrame(rows).to_csv(root / "annotations.csv", sep=";", index=False)


def check_geometry(tmp: Path):
    """Non-square pictures: boxes given in ORIGINAL coordinates must land on the right pixels of the crop."""
    import copy
    import numpy as np
    sys.path.insert(0, str(HERE))
    from poincon.config import DEFAULTS
    from poincon.data import build_crops

    d, p = copy.deepcopy(DEFAULTS["data"]), copy.deepcopy(DEFAULTS["prepare"])
    p.update(max_crop_side=0, margin=0.2)
    g = tmp / "geom"
    g.mkdir()
    # (picture size, red square in original pixels x1,y1,x2,y2)
    keep = {"landscape.png": ((400, 300), (250, 100, 330, 180)),   # offset 50 px on x
            "portrait.png": ((300, 400), (100, 250, 180, 330)),    # offset 50 px on y
            "partly_cut.png": ((400, 300), (30, 100, 110, 180))}   # 75 % visible -> clipped, kept
    drop = {"outside.png": ((400, 300), (0, 100, 40, 180)),        # fully in the removed strip
            "mostly_cut.png": ((400, 300), (10, 100, 70, 180))}    # 33 % visible -> dropped
    rows = []
    for i, (name, ((W, H), (x1, y1, x2, y2))) in enumerate({**keep, **drop}.items()):
        img = Image.new("RGB", (W, H), (30, 30, 30))
        ImageDraw.Draw(img).rectangle([x1, y1, x2 - 1, y2 - 1], fill=(255, 0, 0))
        img.save(g / name)
        rows.append(dict(row_id=i, image=name, cx=(x1 + x2) / 2 / W, cy=(y1 + y2) / 2 / H,
                         w=(x2 - x1) / W, h=(y2 - y1) / H, class_id="1001", group=name))
    man, dropped, n_nonsq = build_crops(pd.DataFrame(rows), g, g / "out", d, p, progress=False)
    assert set(man.image) == set(keep), f"kept {set(man.image)}"
    assert set(dropped.image) == set(drop), f"dropped {set(dropped.image)}"
    assert n_nonsq == 5
    for r in man.itertuples():
        a = np.array(Image.open(g / "out" / r.crop_path).convert("RGB")).astype(int)
        region = a[int(round(r.by1)):int(round(r.by2)), int(round(r.bx1)):int(round(r.bx2))]
        red = float(((region[..., 0] > 200) & (region[..., 1] < 60)).mean())
        assert red > 0.9, f"{r.image}: box region only {red:.0%} red -> coordinates not converted correctly"
    print("geometry check OK: original-frame boxes on landscape/portrait/cut pictures hit the right pixels")


def run(*cmd):
    print("\n$", " ".join(map(str, cmd)))
    subprocess.run([sys.executable, *map(str, cmd)], check=True, cwd=HERE)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        check_geometry(tmp)
        make_data(tmp / "data")
        cfg = {"run_name": "selftest",
               "data": {"images_dir": str(tmp / "data/pictures"), "csv_path": str(tmp / "data/annotations.csv")},
               "prepare": {"out_dir": str(tmp / "dataset"), "val_fraction": 0.2, "test_fraction": 0.2, "rare_class_min_samples": 2},
               "train": {"outputs_dir": str(tmp / "out"), "init_from": "none", "epochs": 4, "batch_size": 8,
                         "backbone_lr_mult": 1.0, "num_workers": 0, "amp": False, "device": "cpu", "patience": 0}}
        cfg_path = tmp / "config.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg))
        run("prepare_dataset.py", "--config", cfg_path)
        run("train.py", "--config", cfg_path)
        run("evaluate.py", "--config", cfg_path, "--run", tmp / "out/selftest", "--split", "test")
        run("export_for_dsp.py", "--run", tmp / "out/selftest")
        dropped = pd.read_csv(tmp / "dataset/dropped_rows.csv")
        assert len(dropped) == 5, f"expected 5 dropped rows, got {len(dropped)}\n{dropped}"
        assert dropped.reason.str.contains("outside the centred square").any()
        res = json.load(open(tmp / "out/selftest/metrics.json"))
        print("\nSELFTEST OK - every step of the pipeline runs end to end (accuracy on this 60-crop toy set is meaningless; this only tests the plumbing).")


if __name__ == "__main__":
    main()
