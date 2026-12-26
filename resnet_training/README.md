# Si vous n'avez pas l'habitude de l'informatique, double cliquez "GUI.html"
# If you are not used to IT development, double.click "GUI.html"


# ResNet34 training template for PoinconLab / Crop-Search-DSP

Retrain the **ResNet34 die classifier** (the second stage of the pipeline: YOLO finds the dies,
ResNet34 says *which* die) from your own pictures and an annotation CSV, then drop the result into
**Crop-Search-DSP**. YOLO is not touched: it is used as-is.

It replaces `ResNet_Poincons.ipynb`, which depended on Google Drive folders, a pre-split crop dataset
and notebook state that were never part of the repository.

```
pictures + annotation CSV ──prepare_dataset.py──▶ crops + frozen split ──train.py──▶ weights + label encoder
                                                                      └─evaluate.py   └─export_for_dsp.py──▶ Crop-Search-DSP/models/
```

## 1. What the app expects (and what this template guarantees)

| Requirement of Crop-Search-DSP (`run_ML.py`) | How it is honoured |
|---|---|
| `models/best_resnet34_weights.pth`: plain torchvision `resnet34` state_dict | `train.py` saves exactly that (CPU tensors) |
| `models/label_encoder.pkl`: scikit-learn `LabelEncoder`, output index *i* = `classes_[i]` | fitted on the training classes; `classes.json` is written as a human-readable backup |
| Preprocessing = `Resize((224,224))` + `ToTensor()`, **no** ImageNet normalisation | same by default (`preprocess.imagenet_normalize: false`) |
| Class ids look like `X0YY` (family digit 1-9 + 3 digits) | enforced by `data.class_regex`; anything else is dropped and reported |
| Crop = YOLO box turned into pixels with `int()` truncation on the (square-cropped) picture | `poincon/data.py` reproduces this pixel for pixel |
| The app shows the top-5 of the ResNet and ignores YOLO's own class | reports give **top-1 / top-3 / top-5**; top-3/5 is what users actually experience |

`export_for_dsp.py` re-runs the app's own loading code plus a forward pass before it installs anything.

## 2. Quick start

First ensure your CSV file is formatted with column x_center, y_center, width, height; if CSV is formated with X and Y of corners, you can use 
```
python3 convert_CSV_coordinates.py name_of_csv.csv --in-place --image-size 2000 #number of pixels per image
```
then

```
cd resnet_training
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                          #if you have a powerful GPU, install torch from pytorch.org first
python selftest.py                                       #~2 min, no data needed: proves the install works

# 1. put your data somewhere, then edit config.yaml (data.images_dir, data.csv_path, data.columns)
python prepare_dataset.py --config config.yaml           # crops + frozen split + reports
python train.py           --config config.yaml           # trains, picks best epoch on validation
python evaluate.py --run outputs/<run_name> --split test # (train.py already does this once)
python export_for_dsp.py --run outputs/<run_name> --dsp-dir /path/to/Crop-Search-DSP
```

On Google Colab use `colab_launcher.ipynb` (GPU runtime: Runtime -> Change runtime type).
Any setting can be changed without editing the file: `python train.py --set train.epochs=60 --set train.lr=0.0005`.

## 3. Input data

* **Pictures**: any folder (searched recursively). They are expected to be **square**; non-square ones are
  centre-cropped to `min(L, W)` first, exactly as the app does (`picCropper.cropToSquare`). Box coordinates in
  the CSV are corrected accordingly, unless les than 70% of a box is kept after cropping. In this case the box is dropped.
* **CSV** (default: same format as `models/data_filtered_classe_clean.csv`, `;` separated), one row per die:

  | purpose | default column | notes |
  |---|---|---|
  | picture | `Picture name/number` | file name; matched case-insensitively, extension optional |
  | box | `x_center`, `y_center`, `width`, `height` | **normalised 0-1**, YOLO convention |
  | class | `Die Type (clean)` | the fine die id (e.g. `2012`) |
  | sherd | `Label` | optional but important, see 5.1. `0`/empty = unknown |

  Different column names or separator: change `data.columns` / `data.csv_sep` in `config.yaml`.
  Rows can be restricted with `data.row_filters`, e.g. `{"Die visible": [1]}`.
* **Rows that are not used** are never silently lost: `work/dataset/dropped_rows.csv` lists each one with its reason
  (family-only label such as `1`, malformed id such as `106`, negative/zero box, picture missing, box < 16 px).
  Send that file to whoever maintains the annotations.

## 4. What you get

`prepare_dataset.py` -> `work/dataset/`: `crops/<class>/…png` (browse them to find mislabelled dies),
`manifest.csv`, `dropped_rows.csv`, `class_counts.csv`, `summary.txt`.
The **split is frozen** there; re-training never moves crops between train/val/test, and the script refuses to
overwrite it without `--force`. Keep one manifest as your permanent benchmark.

`train.py` -> `outputs/<run_name>/`:

| file | content |
|---|---|
| `best_resnet34_weights.pth`, `label_encoder.pkl` | **the two files the app needs** |
| `metrics.json` | top-1/3/5, family accuracy, macro-recall on val and test |
| `per_class_test.csv`, `confusions_test.csv`, `confusion_test.png` | which dies are recognised / confused |
| `history.csv`, `curves.png` | learning curves |
| `config_used.yaml`, `meta.json`, `classes.json` | exact settings, library versions, class list |

## 5. Design decisions you should know about

1. **Split by sherd, not by crop.** Crops of one sherd (`Label`) always stay together. A naive random split puts
   near-identical photos in train and validation and inflates accuracy; the old notebook's 67 % cannot be
   interpreted because its split was never documented. If your CSV has no sherd column, grouping falls back to the
   picture, which is weaker: leakage between photos of the same sherd is then possible.
2. **Classes that are too rare** (< `rare_class_min_samples` crops) are trained on but never evaluated.
   Classes that end up only in val/test are excluded from metrics and counted in the log.
3. **Family-only / malformed labels are dropped** (about 6 % of the existing CSV). They compete with real classes
   and teach the model "this die has no number".
4. **Augmentation = the noise the app really sees.** YOLO boxes are never pixel-perfect, so training randomly
   shifts/scales the box (`box_jitter`) and rotates slightly; evaluation always uses the exact annotated box.
   Horizontal flip is **off**: a mirrored die might be a different die. Ask an archaeologist before enabling it.
5. **Rare classes are over-sampled** (`class_balance: sqrt`) and label smoothing is on: the data is very
   imbalanced (the existing CSV has a median of ~17 crops per class and 24 classes with < 5).
6. **Normalisation is off by default** to stay a *drop-in* replacement. ImageNet normalisation usually helps a bit
   with a pretrained backbone, but needs this change in `Crop-Search-DSP/run_ML.py`, in `resnetTransform`:
   ```python
   transforms.ToTensor(),
   transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
   ```
   then set `preprocess.imagenet_normalize: true`. `export_for_dsp.py` warns you if the two disagree.
7. **Crops are cut from the full-resolution picture** (capped at 640 px with `max_crop_side`), because that is what
   the app feeds the network at inference time.

## 6. Comparing with the model currently in the app

Evaluate the old and the new model on the **same frozen test split**:

```bash
python evaluate.py --weights ../Crop-Search-DSP/models/best_resnet34_weights.pth \
                   --encoder ../Crop-Search-DSP/models/label_encoder.pkl --split test --out outputs/baseline_old
python evaluate.py --run outputs/<run_name> --split test
```
Caveat: the old model may have been trained on pictures now sitting in your test split; its score is then
optimistic. Crops of dies unknown to a model are excluded (and counted) so the comparison stays computable.

## 7. Tuning cheat-sheet

| symptom | try |
|---|---|
| train accuracy ~100 %, validation much lower (overfitting) | stronger augmentation (`rotate_deg`, `box_jitter`), `label_smoothing: 0.15`, fewer epochs, **more data for rare dies** |
| rare dies never predicted | `class_balance: inverse`, check `per_class_test.csv` |
| validation noisy / unstable | larger `val_fraction`, smaller `lr`, `batch_size` >= 16 |
| GPU out of memory | `train.batch_size: 16` |
| continuing from the current model | `train.init_from: ../Crop-Search-DSP/models/best_resnet34_weights.pth` (backbone is reused, the classifier is rebuilt if the class list differs) |
| training from scratch (no pretrained weights) | `train.init_from: none` and `train.backbone_lr_mult: 1.0` |

The ceiling is mostly the data: a die with 3 examples will not be recognised reliably whatever the settings.

## 8. Troubleshooting

* *"Columns [...] not found"* -> fix `data.columns` / `data.csv_sep` (the message lists the real columns).
* *Most rows "picture not found"* -> `data.images_dir` is wrong, or the CSV file names differ from the files.
* *Multiprocessing error on Windows/notebook* -> `--set train.num_workers=0`.
* *scikit-learn `InconsistentVersionWarning` when the app loads `label_encoder.pkl`* -> harmless for `LabelEncoder`;
  to silence it train with the scikit-learn version the app uses (`classes.json` always lets you rebuild the encoder).
* *`init_from: imagenet` fails offline* -> torchvision downloads the pretrained weights on first use; allow
  `download.pytorch.org` or use `init_from: none` / a local `.pth`.

## 9. What was verified, and what was not

Verified while building this template (CPU, Python 3.12, torch 2.15, torchvision 0.29):
`selftest.py` passes; the real PoinconLab CSV + the 205 shipped pictures give 447 clean crops; the **production
model scores 66 % top-1 / 81 % top-3 / 87 % top-5** on those crops through `evaluate.py` (far above the 0.7 % chance
level, which confirms crop and preprocessing parity with the app; not a benchmark, the model may have seen these
pictures); a 2-epoch fine-tuning run from the production weights completes; the result installs into a copy of the app's
`models/` folder and loads with the app's own loading code.

**Not verified:** a full-size training on your complete dataset and GPU training (no GPU or full data was available),
`init_from: imagenet` (no internet access to download the weights in the test environment), Windows, and the app's GUI
running with a retrained model. Run `selftest.py` first on your machine, then a short run
(`--set train.epochs=3`) before a long one.

## 10. Folder map

```
config.yaml            all settings (edit this)
prepare_dataset.py     step 1: CSV + pictures -> crops, frozen split, reports
train.py               step 2: train ResNet34
evaluate.py            evaluate any ResNet34 (new run or the app's current model) on a split
export_for_dsp.py      step 3: contract check + install into Crop-Search-DSP/models (with backup)
selftest.py            installation check on synthetic data
colab_launcher.ipynb   same steps for Google Colab
poincon/               library: config, data (annotation cleaning, crops, dataset), splits, model, metrics
```
Obsolete once this is adopted: `ResNet_Poincons.ipynb`, and the unrelated-to-ResNet YOLO training notebook if you
never retrain YOLO.
