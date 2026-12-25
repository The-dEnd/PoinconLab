"""Evaluation helpers: top-k accuracy, per-class report, confusions, plots."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch


@torch.no_grad()
def predict_logits(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    outs, ys = [], []
    for x, y in loader:
        outs.append(model(x.to(device, non_blocking=True)).float().cpu().numpy())
        ys.append(y.numpy())
    if not outs:
        return np.zeros((0, 0), np.float32), np.zeros(0, int)
    return np.concatenate(outs), np.concatenate(ys)


def topk_hits(logits: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    k = min(k, logits.shape[1])
    top = np.argpartition(-logits, k - 1, axis=1)[:, :k]
    return (top == y[:, None]).any(axis=1)


def cross_entropy(logits: np.ndarray, y: np.ndarray) -> float:
    z = logits - logits.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return float(-logp[np.arange(len(y)), y].mean())


def summarize(logits: np.ndarray, y: np.ndarray, classes: list[str]):
    """Returns (metrics dict, per-class DataFrame, confusion-pairs DataFrame)."""
    n = len(y)
    if n == 0:
        return {"n": 0}, pd.DataFrame(), pd.DataFrame()
    pred = logits.argmax(1)
    m = {"n": int(n), "loss": cross_entropy(logits, y)}
    for k in (1, 3, 5):
        m[f"top{k}"] = float(topk_hits(logits, y, k).mean())
    cls = np.array(classes)
    fam_true = np.array([c[0] for c in cls[y]])
    fam_pred = np.array([c[0] for c in cls[pred]])
    m["family_accuracy"] = float((fam_true == fam_pred).mean())
    hits1, hits5 = topk_hits(logits, y, 1), topk_hits(logits, y, 5)
    rows, pairs = [], {}
    for c in np.unique(y):
        mask = y == c
        wrong = pred[mask & (pred != c)]
        top_conf, conf_n = ("", 0)
        if len(wrong):
            vals, cnts = np.unique(wrong, return_counts=True)
            top_conf, conf_n = classes[vals[cnts.argmax()]], int(cnts.max())
        rows.append({"class_id": classes[c], "n": int(mask.sum()), "top1_recall": float(hits1[mask].mean()),
                     "top5_recall": float(hits5[mask].mean()), "most_confused_with": top_conf,
                     "times": conf_n})
    per_class = pd.DataFrame(rows).sort_values("class_id").reset_index(drop=True)
    m["macro_top1_recall"] = float(per_class.top1_recall.mean())
    m["macro_top5_recall"] = float(per_class.top5_recall.mean())
    for t, p in zip(y[pred != y], pred[pred != y]):
        pairs[(classes[t], classes[p])] = pairs.get((classes[t], classes[p]), 0) + 1
    conf = pd.DataFrame([{"true": a, "predicted": b, "count": c} for (a, b), c in pairs.items()])
    if len(conf):
        conf = conf.sort_values("count", ascending=False).reset_index(drop=True)
    return m, per_class, conf


def plot_confusion(logits, y, classes, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(y) == 0:
        return
    pred = logits.argmax(1)
    used = sorted(set(y.tolist()) | set(pred.tolist()), key=lambda i: classes[i])
    pos = {c: i for i, c in enumerate(used)}
    cm = np.zeros((len(used), len(used)))
    for t, p in zip(y, pred):
        cm[pos[t], pos[p]] += 1
    cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    size = min(max(6, len(used) * 0.12), 22)
    fig, ax = plt.subplots(figsize=(size, size))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    if len(used) <= 60:
        ax.set_xticks(range(len(used)))
        ax.set_yticks(range(len(used)))
        ax.set_xticklabels([classes[i] for i in used], rotation=90, fontsize=6)
        ax.set_yticklabels([classes[i] for i in used], fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_history(hist: pd.DataFrame, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist.epoch, hist.train_loss, label="train")
    ax[0].plot(hist.epoch, hist.val_loss, label="val")
    ax[0].set_title("loss")
    ax[0].legend()
    for k in ("val_top1", "val_top3", "val_top5"):
        if k in hist:
            ax[1].plot(hist.epoch, hist[k], label=k)
    ax[1].set_title("validation accuracy")
    ax[1].legend()
    for a in ax:
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
