#!/usr/bin/env python
"""Step 2 - train the ResNet34 classifier.

    python train.py --config config.yaml
    python train.py --config config.yaml --set train.epochs=5 --set train.batch_size=16

Everything is written to <train.outputs_dir>/<run_name>/ ; the two files the app needs are
    best_resnet34_weights.pth   and   label_encoder.pkl
"""
import argparse
import json
import platform
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from poincon.config import add_common_args, config_from_args, resolve
from poincon.data import CropDataset, make_sampler
from poincon.metrics import cross_entropy, plot_confusion, plot_history, predict_logits, summarize, topk_hits
from poincon.model import ENCODER_NAME, WEIGHTS_NAME, build_model, make_label_encoder, save_for_dsp


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def quick_eval(model, loader, device):
    logits, y = predict_logits(model, loader, device)
    if len(y) == 0:
        return None, logits, y
    return {"loss": cross_entropy(logits, y), "top1": float(topk_hits(logits, y, 1).mean()),
            "top3": float(topk_hits(logits, y, 3).mean()), "top5": float(topk_hits(logits, y, 5).mean())}, logits, y


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter))
    args = ap.parse_args()
    cfg = config_from_args(args)
    t, pre = cfg["train"], cfg["preprocess"]
    seed_everything(t["seed"])
    device = pick_device(t["device"])

    ds_dir = resolve(cfg, cfg["prepare"]["out_dir"])
    if not (ds_dir / "manifest.csv").exists():
        raise SystemExit(f"{ds_dir}/manifest.csv not found. Run: python prepare_dataset.py --config {args.config}")
    manifest = pd.read_csv(ds_dir / "manifest.csv", dtype={"class_id": str})

    train_df = manifest[manifest.split == "train"]
    le = make_label_encoder(train_df.class_id)
    classes = [str(c) for c in le.classes_]
    c2i = {c: i for i, c in enumerate(classes)}

    def seen_only(df, name):
        ok = df.class_id.isin(c2i)
        if (~ok).any():
            print(f"[info] {name}: {int((~ok).sum())} crops of classes absent from train are excluded from metrics")
        return df[ok]

    val_df = seen_only(manifest[manifest.split == "val"], "val")
    test_df = seen_only(manifest[manifest.split == "test"], "test")
    print(f"classes: {len(classes)} | crops train/val/test: {len(train_df)}/{len(val_df)}/{len(test_df)} | device: {device}")
    if len(train_df) < 50:
        print("[warn] very small training set")

    run_dir = resolve(cfg, t["outputs_dir"]) / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config_used.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")}, f, sort_keys=False, allow_unicode=True)
    save_for_dsp(build_model(len(classes), "none"), le, run_dir)  # writes encoder/classes early

    size, norm, aug = pre["input_size"], pre["imagenet_normalize"], t["augment"]
    ds_train = CropDataset(train_df, ds_dir, c2i, True, size, norm, aug)
    ds_val = CropDataset(val_df, ds_dir, c2i, False, size, norm)
    sampler = make_sampler(ds_train.labels, t["class_balance"])
    gen = torch.Generator().manual_seed(t["seed"])
    nw, pin = t["num_workers"], device.type == "cuda"
    bs = t["batch_size"]
    train_loader = DataLoader(ds_train, batch_size=bs, sampler=sampler, shuffle=sampler is None,
                              num_workers=nw, pin_memory=pin, drop_last=len(ds_train) > bs, generator=gen)
    val_loader = DataLoader(ds_val, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin)

    model = build_model(len(classes), t["init_from"]).to(device)
    fc_ids = {id(p) for p in model.fc.parameters()}
    backbone = [p for p in model.parameters() if id(p) not in fc_ids]
    opt = torch.optim.AdamW([{"params": backbone, "lr": t["lr"] * t["backbone_lr_mult"]},
                             {"params": list(model.fc.parameters()), "lr": t["lr"]}],
                            weight_decay=t["weight_decay"])
    E, W = t["epochs"], t["warmup_epochs"]

    def lr_factor(ep):  # linear warm-up then cosine decay to 1 %
        if ep < W:
            return (ep + 1) / (W + 1)
        prog = (ep - W) / max(1, E - W)
        return 0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    crit = nn.CrossEntropyLoss(label_smoothing=t["label_smoothing"])
    use_amp = bool(t["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    metric = t["select_metric"]
    better = (lambda a, b: a < b) if metric == "loss" else (lambda a, b: a > b)
    best, best_epoch, history, since_best = None, 0, [], 0
    t0 = time.time()
    for ep in range(1, E + 1):
        model.train()
        run_loss, run_hit, seen = 0.0, 0, 0
        for x, y in tqdm(train_loader, desc=f"epoch {ep}/{E}", leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(x)
                loss = crit(out, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item() * len(y)
            run_hit += (out.argmax(1) == y).sum().item()
            seen += len(y)
        sched.step()
        vm, _, _ = quick_eval(model, val_loader, device)
        row = {"epoch": ep, "train_loss": run_loss / seen, "train_acc": run_hit / seen,
               **({f"val_{k}": v for k, v in vm.items()} if vm else {"val_loss": float("nan")})}
        history.append(row)
        score = vm[metric] if vm else float(ep)
        improved = best is None or (better(score, best) if vm else True)
        if improved:
            best, best_epoch, since_best = score, ep, 0
            save_for_dsp(model, le, run_dir)
        else:
            since_best += 1
        print(f"epoch {ep:3d}/{E} | train loss {row['train_loss']:.3f} acc {row['train_acc']:.3f} | " +
              (f"val loss {vm['loss']:.3f} top1 {vm['top1']:.3f} top3 {vm['top3']:.3f} top5 {vm['top5']:.3f}" if vm else "no validation set") +
              f" {'*' if improved else ''} | {time.time()-t0:.0f}s")
        if t["patience"] and since_best >= t["patience"]:
            print(f"early stopping: no improvement for {t['patience']} epochs")
            break

    hist = pd.DataFrame(history)
    hist.to_csv(run_dir / "history.csv", index=False)
    plot_history(hist, run_dir / "curves.png")

    # ---- final evaluation of the BEST weights
    model.load_state_dict(torch.load(run_dir / WEIGHTS_NAME, map_location=device))
    results = {"best_epoch": best_epoch, "select_metric": metric}
    for name, df in (("val", val_df), ("test", test_df)):
        if len(df) == 0:
            continue
        loader = DataLoader(CropDataset(df, ds_dir, c2i, False, size, norm), batch_size=bs, num_workers=nw)
        logits, y = predict_logits(model, loader, device)
        m, per_class, conf = summarize(logits, y, classes)
        results[name] = m
        per_class.to_csv(run_dir / f"per_class_{name}.csv", index=False)
        conf.to_csv(run_dir / f"confusions_{name}.csv", index=False)
        if name == "test" or not len(test_df):
            plot_confusion(logits, y, classes, run_dir / f"confusion_{name}.png", f"{name} confusion (row-normalised)")
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    import sklearn, torchvision
    meta = {"model": "torchvision resnet34", "num_classes": len(classes), "input_size": size,
            "imagenet_normalize": bool(norm), "best_epoch": best_epoch,
            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                         "torchvision": torchvision.__version__, "scikit-learn": sklearn.__version__},
            "train_crops": len(train_df), "val_crops": len(val_df), "test_crops": len(test_df)}
    with open(run_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("\n=== RESULT (best epoch %d) ===" % best_epoch)
    for name in ("val", "test"):
        if name in results:
            r = results[name]
            print(f"{name:4s}: n={r['n']:4d}  top1 {r['top1']:.3f}  top3 {r['top3']:.3f}  top5 {r['top5']:.3f}  "
                  f"family {r['family_accuracy']:.3f}  macro-recall {r['macro_top1_recall']:.3f}")
    print(f"\nRun folder: {run_dir}\nCheck + install into the app:  python export_for_dsp.py --run {run_dir} --dsp-dir <path to Crop-Search-DSP>")


if __name__ == "__main__":
    main()
