#!/usr/bin/env python
"""Step 3 - verify that a trained run is loadable by Crop-Search-DSP and (optionally) install it.

    python export_for_dsp.py --run outputs/<run_name>                       # check only
    python export_for_dsp.py --run outputs/<run_name> --dsp-dir ../Crop-Search-DSP   # check + install

Installing copies best_resnet34_weights.pth and label_encoder.pkl into <dsp-dir>/models/ and keeps
timestamped backups of the files it replaces.
"""
import argparse
import datetime
import json
import shutil
from pathlib import Path

from poincon.model import ENCODER_NAME, WEIGHTS_NAME, check_dsp_contract


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--dsp-dir")
    args = ap.parse_args()
    run = Path(args.run).resolve()
    w, e = run / WEIGHTS_NAME, run / ENCODER_NAME
    for f in (w, e):
        if not f.exists():
            raise SystemExit(f"missing {f}")
    meta = json.load(open(run / "meta.json")) if (run / "meta.json").exists() else {}
    errors, warnings = check_dsp_contract(w, e, normalize=bool(meta.get("imagenet_normalize", False)))
    for m in warnings:
        print("WARNING:", m)
    if errors:
        for m in errors:
            print("ERROR:  ", m)
        raise SystemExit("contract check FAILED - nothing was installed")
    print(f"contract check OK: app-style loading + forward pass work ({meta.get('num_classes', '?')} classes)")

    if not args.dsp_dir:
        print(f"Files to ship: {w}\n               {e}")
        return
    models_dir = Path(args.dsp_dir) / "models"
    if not (Path(args.dsp_dir) / "run_ML.py").exists() or not models_dir.exists():
        raise SystemExit(f"{args.dsp_dir} does not look like a Crop-Search-DSP checkout (run_ML.py / models/ not found)")
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    for f in (w, e):
        dest = models_dir / f.name
        if dest.exists():
            shutil.copy2(dest, models_dir / f"{f.name}.bak-{stamp}")
        shutil.copy2(f, dest)
        print(f"installed {dest}")
    print("Old files were kept as *.bak-" + stamp + ". Restart the app to use the new model.")


if __name__ == "__main__":
    main()
