#!/usr/bin/env python
"""OPTIONAL helper - add x_center / y_center / width / height columns to a CSV that only has corners.

The training template expects each box as normalised centre + size (YOLO convention):
    x_center, y_center, width, height        (fractions of the picture, 0..1)
If your CSV describes boxes by their edges instead (X left / X right / Y top / Y bottom), run this
script once. It appends the four expected columns and leaves every existing column untouched. It is
standalone: it does not import the training code and does not need torch.

Examples
--------
  # corners in PIXELS, pictures available (their real size is read from the files)
  python convert_corner_coordinates.py annotations.csv --images-dir data/pictures

  # corners in pixels, but measured on pictures that all have the same size (e.g. 512 x 512 copies)
  python convert_corner_coordinates.py annotations.csv --image-size 512

  # corners already normalised (0..1): no picture needed
  python convert_corner_coordinates.py annotations.csv --units normalized

  # other column names / separator
  python convert_corner_coordinates.py my.csv --sep "," --x-left xmin --x-right xmax --y-top ymin --y-bottom ymax \\
         --images-dir pictures

Conventions (change them with the options if yours differ)
  * the y axis starts at the TOP of the picture (standard image coordinates);  --y-origin bottom flips it
  * left/right and top/bottom may be swapped in some rows: that is fixed automatically (and counted)
  * pixel corners must refer to the SAME size as the picture used for the division. If they were measured
    on resized copies (say 512 px) while --images-dir holds the originals, use --image-size instead.
  * the output is normalised relative to the picture as supplied; prepare_dataset.py then converts it to the
    centred square itself for non-square pictures (see README).

By default the input file is not modified: a new file "<name>_with_center_coords.csv" is written next to it.
"""
import argparse
import datetime
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def to_number(series: pd.Series, decimal: str) -> pd.Series:
    s = series.astype(str).str.strip()
    if decimal == ",":
        s = s.str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")


def fmt(series: pd.Series, decimal: str) -> pd.Series:
    out = series.map(lambda v: "" if pd.isna(v) else f"{v:.10f}".rstrip("0").rstrip("."))
    return out.str.replace(".", ",", regex=False) if decimal == "," else out


def picture_sizes(names: pd.Series, images_dir: Path):
    """Return (W, H) arrays for every row, NaN where the picture cannot be found/read."""
    index = {}
    for p in sorted(images_dir.rglob("*")):
        if p.suffix.lower() in IMAGE_EXTS:
            for key in (p.name, p.name.lower(), p.stem.lower()):
                index.setdefault(key, p)
    cache, W, H, missing = {}, [], [], []
    for n in names:
        n = str(n).strip()
        p = index.get(n) or index.get(n.lower()) or index.get(Path(n).stem.lower())
        if p is None:
            W.append(np.nan); H.append(np.nan); missing.append(n)
            continue
        if p not in cache:
            try:
                with Image.open(p) as im:  # header only; EXIF rotation is deliberately ignored, like the pipeline
                    cache[p] = im.size
            except Exception:
                cache[p] = (np.nan, np.nan)
        w, h = cache[p]
        W.append(w); H.append(h)
        if np.isnan(w):
            missing.append(n)
    return np.array(W, float), np.array(H, float), missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", help="input CSV")
    ap.add_argument("--out", help="output file (default: <name>_with_center_coords.csv next to the input)")
    ap.add_argument("--in-place", action="store_true", help="overwrite the input file (a .bak copy is kept)")
    ap.add_argument("--sep", default=";", help="column separator (default ';')")
    ap.add_argument("--encoding", default="utf-8")
    ap.add_argument("--decimal", default=".", choices=[".", ","], help="decimal mark of the numbers (default '.')")
    ap.add_argument("--x-left", default="X Left")
    ap.add_argument("--x-right", default="X Right")
    ap.add_argument("--y-top", default="Y Top")
    ap.add_argument("--y-bottom", default="Y Bottom")
    ap.add_argument("--units", choices=["auto", "pixels", "normalized"], default="auto",
                    help="auto = normalised if every corner value is <= 1, otherwise pixels")
    ap.add_argument("--image-col", default="Picture name/number", help="column holding the picture file name")
    ap.add_argument("--images-dir", help="folder with the pictures (their size is read from the files)")
    ap.add_argument("--image-size", type=int, nargs="+", metavar="N",
                    help="one size for all pictures: N (square) or W H. Alternative to --images-dir")
    ap.add_argument("--y-origin", choices=["top", "bottom"], default="top",
                    help="where the y axis starts (default top = image convention)")
    ap.add_argument("--new-names", nargs=4, default=["x_center", "y_center", "width", "height"],
                    metavar=("XC", "YC", "W", "H"), help="names of the columns to add")
    ap.add_argument("--overwrite", action="store_true", help="replace the new columns if they already exist")
    ap.add_argument("--dry-run", action="store_true", help="show what would happen, write nothing")
    a = ap.parse_args()

    src = Path(a.csv)
    if not src.exists():
        sys.exit(f"File not found: {src}")
    head = src.read_bytes()[:4096]
    has_bom, crlf = head.startswith(b"\xef\xbb\xbf"), b"\r\n" in head
    enc = "utf-8-sig" if (has_bom and a.encoding.lower().replace("_", "-") in ("utf-8", "utf8")) else a.encoding
    df = pd.read_csv(src, sep=a.sep, encoding=enc, dtype=str, keep_default_na=False)

    corner_cols = [a.x_left, a.x_right, a.y_top, a.y_bottom]
    missing_cols = [c for c in corner_cols if c not in df.columns]
    if missing_cols:
        sys.exit(f"Corner column(s) {missing_cols} not found.\nColumns in the file: {list(df.columns)}\n"
                 f"(wrong --sep? use --x-left/--x-right/--y-top/--y-bottom to name them)")
    clash = [c for c in a.new_names if c in df.columns]
    if clash and not a.overwrite:
        sys.exit(f"Column(s) {clash} already exist. Nothing written.\n"
                 f"Use --overwrite to replace them, or --new-names to pick other names.")

    xl, xr, yt, yb = (to_number(df[c], a.decimal) for c in corner_cols)
    n = len(df)
    corners_ok = pd.concat([xl, xr, yt, yb], axis=1).notna().all(axis=1).to_numpy()

    # ---- units
    units = a.units
    if units == "auto":
        mx = float(pd.concat([xl, xr, yt, yb]).max())
        units = "normalized" if mx <= 1.0001 else "pixels"
        print(f"units: {units} (auto-detected, largest corner value = {mx:g})")
    else:
        print(f"units: {units}")

    # ---- picture sizes (pixels only)
    problems = []
    if units == "pixels":
        if a.image_size:
            if len(a.image_size) not in (1, 2):
                sys.exit("--image-size takes N or W H")
            w0, h0 = a.image_size[0], a.image_size[-1]
            W, H = np.full(n, float(w0)), np.full(n, float(h0))
            print(f"picture size: {w0} x {h0} for every row")
        elif a.images_dir:
            if a.image_col not in df.columns:
                sys.exit(f"Picture column '{a.image_col}' not found (use --image-col). Columns: {list(df.columns)}")
            if not Path(a.images_dir).is_dir():
                sys.exit(f"--images-dir is not a folder: {a.images_dir}")
            W, H, miss = picture_sizes(df[a.image_col], Path(a.images_dir))
            if miss:
                problems.append(f"{len(miss)} row(s) have a picture that was not found / unreadable "
                                f"(e.g. {sorted(set(miss))[:3]}): their new columns are left empty")
            sizes = {(int(w), int(h)) for w, h in zip(W, H) if not np.isnan(w)}
            print(f"picture sizes read from files: {sorted(sizes)[:5]}{' ...' if len(sizes) > 5 else ''}")
        else:
            sys.exit("Corners are in pixels: give --images-dir (to read each picture's size) or --image-size.")
    else:
        W = H = np.ones(n)

    # ---- geometry (everything in image convention: y grows downwards)
    if a.y_origin == "bottom":
        top_img, bot_img = H - yt.to_numpy(), H - yb.to_numpy()
    else:
        top_img, bot_img = yt.to_numpy(), yb.to_numpy()
    xl_, xr_ = xl.to_numpy(), xr.to_numpy()
    n_swap_x = int(((xl_ > xr_) & corners_ok).sum())
    n_swap_y = int(((top_img > bot_img) & corners_ok).sum())
    x1, x2 = np.minimum(xl_, xr_), np.maximum(xl_, xr_)
    y1, y2 = np.minimum(top_img, bot_img), np.maximum(top_img, bot_img)
    out = pd.DataFrame({
        a.new_names[0]: (x1 + x2) / 2 / W, a.new_names[1]: (y1 + y2) / 2 / H,
        a.new_names[2]: (x2 - x1) / W, a.new_names[3]: (y2 - y1) / H})
    bad = ~corners_ok | np.isnan(W) | np.isnan(H)
    out[bad] = np.nan

    n_bad_corners = int((~corners_ok).sum())
    if n_bad_corners:
        problems.append(f"{n_bad_corners} row(s) have an empty / non-numeric corner: new columns left empty")
    flat = int(((out[a.new_names[2]] <= 0) | (out[a.new_names[3]] <= 0)).sum())
    if flat:
        problems.append(f"{flat} row(s) have a zero-size box")
    outside = int(((out[a.new_names[0]] - out[a.new_names[2]] / 2 < -0.002) | (out[a.new_names[0]] + out[a.new_names[2]] / 2 > 1.002) |
                   (out[a.new_names[1]] - out[a.new_names[3]] / 2 < -0.002) | (out[a.new_names[1]] + out[a.new_names[3]] / 2 > 1.002)).sum())
    if outside:
        problems.append(f"{outside} row(s) extend beyond the picture. If MANY rows do, the pixel corners were probably "
                        f"measured on a resized picture: use --image-size instead of --images-dir")

    # ---- write
    for col in a.new_names:
        df[col] = fmt(out[col], a.decimal)  # replaces in place with --overwrite, appends otherwise
    print(f"\nrows: {n} | converted: {int((~bad).sum())} | swapped left/right: {n_swap_x} | swapped top/bottom: {n_swap_y}")
    for p in problems:
        print("WARNING:", p)
    print("\nfirst rows of the new columns:\n" + df[a.new_names].head(3).to_string(index=False))

    if a.dry_run:
        print("\n--dry-run: nothing written.")
        return
    if a.in_place:
        dest = src
        bak = src.with_name(src.name + ".bak")
        if bak.exists():
            bak = src.with_name(src.name + f".bak-{datetime.datetime.now():%Y%m%d-%H%M%S}")
        shutil.copy2(src, bak)
        print(f"\noriginal kept as {bak}")
    else:
        dest = Path(a.out) if a.out else src.with_name(src.stem + "_with_center_coords" + src.suffix)
    kwargs = dict(sep=a.sep, encoding=enc, index=False)
    term = "\r\n" if crlf else "\n"
    try:
        df.to_csv(dest, lineterminator=term, **kwargs)
    except TypeError:  # pandas < 1.5
        df.to_csv(dest, line_terminator=term, **kwargs)
    print(f"written: {dest}")
    print(f"\nNext: in config.yaml set data.csv_path to this file. The new columns use the default names, so "
          f"data.columns needs no change" if a.new_names == ["x_center", "y_center", "width", "height"]
          else f"\nNext: set data.csv_path to this file and data.columns.x_center/y_center/width/height to {a.new_names}.")


if __name__ == "__main__":
    main()
