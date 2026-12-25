"""Group-aware, class-stratified train/val/test split.

Crops from the same sherd (``group``) always end up in the same split, otherwise
near-identical pictures leak between train and validation and the accuracy is
over-estimated. Within that constraint the class distribution of every split is
kept as close as possible to the global one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def group_stratified_split(groups: pd.Series, classes: pd.Series, fractions: dict,
                           seed: int = 42, rare_min_samples: int = 3) -> pd.Series:
    """Return a Series (same index as ``groups``) with the split name of every crop.

    fractions: e.g. {"train": 0.7, "val": 0.15, "test": 0.15}  ("train" is required)
    """
    names = [s for s, f in fractions.items() if f > 0]
    if "train" not in names:
        raise ValueError("fractions must contain a positive 'train' entry")
    fr = np.array([fractions[s] for s in names], dtype=float)
    fr /= fr.sum()
    train_i = names.index("train")
    rng = np.random.default_rng(seed)

    gvals, gidx = np.unique(groups.to_numpy().astype(str), return_inverse=True)
    cvals, cidx = np.unique(classes.to_numpy().astype(str), return_inverse=True)
    G, C = len(gvals), len(cvals)
    M = np.zeros((G, C))
    np.add.at(M, (gidx, cidx), 1)  # crops of class c in group g
    N = M.sum(0)
    target = fr[:, None] * N[None, :]
    cur = np.zeros_like(target)
    assign = -np.ones(G, dtype=int)

    # 1) groups holding a very rare class go to train: they can be learned but not evaluated
    rare = N < rare_min_samples
    for g in np.where(M[:, rare].sum(1) > 0)[0]:
        assign[g] = train_i
        cur[train_i] += M[g]

    # 2) greedy assignment, groups with the rarest classes first
    rest = np.where(assign < 0)[0]
    noise = rng.random(G)
    order = sorted(rest, key=lambda g: (N[M[g] > 0].min(), -M[g].sum(), noise[g]))
    total_target = target.sum(1)
    for g in order:
        gc, nz = M[g], M[g] > 0
        remaining = (target[:, nz] - cur[:, nz]) / np.maximum(target[:, nz], 1e-9)
        class_term = (remaining * gc[nz]).sum(1) / gc.sum()
        size_term = (total_target - cur.sum(1)) / total_target
        score = class_term + size_term + 1e-6 * rng.random(len(names))
        s = int(np.argmax(score))
        assign[g] = s
        cur[s] += gc

    # 3) safety net: every class present anywhere must be present in train
    for c in range(C):
        if N[c] > 0 and cur[train_i, c] == 0:
            cands = [g for g in range(G) if M[g, c] > 0 and assign[g] != train_i]
            if cands:
                g = min(cands, key=lambda g: M[g].sum())
                cur[assign[g]] -= M[g]
                assign[g] = train_i
                cur[train_i] += M[g]

    return pd.Series(np.array(names, dtype=object)[assign[gidx]], index=groups.index, name="split")


def split_summary(df: pd.DataFrame, class_col: str = "class_id", split_col: str = "split") -> str:
    lines = []
    n = len(df)
    for s in ["train", "val", "test"]:
        sub = df[df[split_col] == s]
        if len(sub):
            lines.append(f"  {s:<5}: {len(sub):5d} crops ({100*len(sub)/n:4.1f}%), "
                         f"{sub[class_col].nunique():3d} classes, {sub['group'].nunique():4d} groups")
    train_classes = set(df.loc[df[split_col] == "train", class_col])
    for s in ["val", "test"]:
        sub = df[df[split_col] == s]
        if len(sub):
            unseen = set(sub[class_col]) - train_classes
            lines.append(f"  {s} classes unseen in train: {len(unseen)}")
    all_classes = set(df[class_col])
    for s in ["val", "test"]:
        sub = df[df[split_col] == s]
        if len(sub):
            lines.append(f"  classes with no {s} sample (cannot be evaluated): {len(all_classes - set(sub[class_col]))}")
    return "\n".join(lines)
