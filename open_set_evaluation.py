#!/usr/bin/env python
# -*- coding:utf-8 -*-
"""
Open-set evaluation for the ADS-B classifier (clean & slim).
Only compares these detectors:
- Mahalanobis
- Euclidean distance (to class prototypes)
- Cosine distance (to class prototypes)
- Inverse feature norm
- OpenMax (fitted in FEATURE space; logits仅用于排序)

NOTE: Gaussian NLL baseline has been removed per request.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.manifold import TSNE
from sklearn.metrics import auc, precision_recall_curve, roc_curve
from sklearn.metrics import f1_score, precision_score, recall_score  # <-- 新增

from mydata_read import ADSBSignalDataset, create_datasets
from mymodel1 import CNN_Transformer


# ========================== Config ==========================

@dataclass
class OpenSetConfig:
    train_data: Path = Path(r"E:\数据集\ADS-B_Train_10X360-2_5-10-15-20dB.mat")
    test_data: Path  = Path(r"E:\数据集\ADS-B_Test_10X360-2_5-10-15-20dB.mat")
    checkpoint_path: Path = Path("training_outputs/best_model.pt")
    output_dir: Path = Path("open_set_outputs")

    batch_size: int = 256
    known_classes: Sequence[int] = tuple(range(7))  # 0..6 已知，7..9 未知

    # OpenMax（特征空间上拟合）
    tail_size: int = 100     # 尾部样本数量（平滑）
    alpha: int = 3           # 重标定的top-α类
    gate_scale: float = 1.5  # logistic门限缩放（更平缓可设 2.0~2.5）
    blend: float = 1.0       # 与原softmax的平衡（0~1）

    # 温度缩放（用已知类验证集）
    val_ratio: float = 0.1
    temperature_lr: float = 5e-3
    temperature_steps: int = 500

    # .mat键（若数据结构特别）
    feature_key: str | None = None
    label_key: str | None = None
    test_feature_key: str | None = None
    test_label_key: str | None = None

    seed: int = 42


# ========================== Utils ==========================

def _build_dataloader(
    data: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    *,
    shuffle: bool = False,
) -> DataLoader:
    ds = ADSBSignalDataset(data, labels)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

def _extract_embeddings(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    logits_list, feats_list, labels_list = [], [], []
    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits, feats = model(x)
            logits_list.append(logits.cpu().numpy())
            feats_list.append(feats.cpu().numpy())
            labels_list.append(y.cpu().numpy())
    return (np.concatenate(logits_list, 0),
            np.concatenate(feats_list, 0),
            np.concatenate(labels_list, 0))

def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)

def _feature_norm(features: np.ndarray) -> np.ndarray:
    return np.linalg.norm(features, axis=1)

def _calibrate_temperature(
    logits: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
    *,
    lr: float,
    steps: int,
) -> float:
    if logits.size == 0:
        return 1.0
    lg = torch.from_numpy(logits).to(device)
    y  = torch.from_numpy(labels.astype(np.int64, copy=False)).to(device)
    logT = torch.zeros(1, device=device, requires_grad=True)
    opt = torch.optim.Adam([logT], lr=lr)
    crit = nn.CrossEntropyLoss()
    for _ in range(steps):
        opt.zero_grad()
        T = torch.exp(logT)
        loss = crit(lg / T, y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        T = torch.exp(logT).clamp(1e-3, 1e3).item()
    return float(T)


# ========================== OpenMax（特征空间） ==========================

class WeibullCalibrator:
    """
    在特征空间拟合Weibull，以未知度重标定（概率空间重分配 + 软上限）。
    - fit(): 用训练集已知类特征，计算每类MAV与尾部分布。
    - recalibrate(): 用当前样本logits的 top-α 类，结合其到对应类MAV的特征距离，
      计算每个候选类的“削减比例”ω_k，并把被削减的概率质量汇总为 unknown_prob。
    """

    def __init__(self, tail_size: int, alpha: int, *, gate_scale: float = 1.5, blend: float = 1.0) -> None:
        self.tail_size = tail_size
        self.alpha = alpha
        self.gate_scale = gate_scale
        self.blend = blend

        self.class_means: Dict[int, np.ndarray] = {}
        self.shapes: Dict[int, float] = {}
        self.scales: Dict[int, float] = {}
        self.tail_means: Dict[int, float] = {}
        self.tail_stds: Dict[int, float] = {}

    def fit(self, features: np.ndarray, labels: np.ndarray, known_classes: Iterable[int]) -> None:
        for cls in known_classes:
            feats_c = features[labels == cls]
            if feats_c.size == 0:
                continue
            mean_vec = feats_c.mean(axis=0)
            d = np.linalg.norm(feats_c - mean_vec, axis=1)
            tail = np.sort(d)[-min(self.tail_size, len(d)):]
            tail = tail[tail > 0]

            if tail.size < 2:
                k, scale = 1.0, max(float(np.max(d)) if d.size else 1e-6, 1e-6)
            else:
                k, scale = _fit_weibull_tail(tail)

            tmean = float(tail.mean()) if tail.size else float(d.mean())
            tstd  = float(tail.std(ddof=0)) if tail.size > 1 else float(d.std(ddof=0) if d.size else 1.0)
            tstd = max(tstd, 1e-6)

            self.class_means[cls] = mean_vec
            self.shapes[cls] = k
            self.scales[cls] = scale
            self.tail_means[cls] = tmean
            self.tail_stds[cls] = tstd

    def recalibrate(self, logits: np.ndarray, feature: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        稳定版 OpenMax（概率空间）：
        - 以 base_probs 作为起点；
        - 对 top-α 类计算 ω_k（Weibull CDF + logistic gate，rank 衰减，软上限），
          known_probs[k] ← base_probs[k]*(1-ω_k)，unknown_prob ← Σ base_probs[k]*ω_k；
        - 其余非候选类保持原状；
        - 归一化 + 与 base_probs 以 blend 融合（未知基线=1/(C+1)）。
        """
        eps = 1e-12
        C = logits.shape[0]

        # 1) 基础概率 & 排序
        base_probs = _softmax(logits[None, :])[0]          # [C]
        ranked = np.argsort(logits)[::-1]
        alpha = min(self.alpha, C)

        # 2) 复制为可修改的概率
        mod_probs = base_probs.astype(np.float64).copy()
        removed_sum = 0.0

        # 3) 仅对 top-α 做处理（软上限 + 非线性抑制）
        cap = 0.5      # 软上限幅度（可调 0.4~0.6）
        gamma = 1.5    # 抑制中等置信度（>1 更保守；=1 线性）

        for rank, cls in enumerate(ranked[:alpha], start=1):
            if cls not in self.class_means:
                continue

            mean  = self.class_means[cls]
            shape = self.shapes[cls]
            scale = max(self.scales[cls], 1e-12)

            dist = float(np.linalg.norm(feature - mean))
            survival = math.exp(-((dist / scale) ** shape))   # Weibull 生存函数
            cdf = 1.0 - survival                              # CDF 越大越“不像该类”

            z = (dist - self.tail_means[cls]) / self.tail_stds[cls]
            gate = 1.0 / (1.0 + math.exp(-(z / max(self.gate_scale, 1e-6))))

            blended = 0.5 * cdf + 0.5 * gate
            rank_w  = (alpha - rank + 1) / alpha

            raw   = (rank_w * blended) ** gamma
            omega = cap * np.tanh(raw / max(cap, 1e-6))       # 软饱和，避免硬截断尖峰

            take = mod_probs[cls] * omega
            mod_probs[cls] -= take
            removed_sum    += take

        # 4) 汇总未知 & 归一化
        unknown_prob = float(np.clip(removed_sum, 0.0, 0.95))
        remain = max(1.0 - unknown_prob, eps)
        known_sum = max(mod_probs.sum(), eps)
        mod_probs = mod_probs * (remain / known_sum)          # 已知类总和缩放到 1 - unknown

        # 5) 与 base_probs 融合（未知基线取 1/(C+1)）
        blend = float(np.clip(self.blend, 0.0, 1.0))
        if blend < 1.0:
            u_base = 1.0 / (C + 1)        # 非零基线，避免未知全挤在单点
            mod_probs    = (1.0 - blend) * base_probs + blend * mod_probs
            unknown_prob = (1.0 - blend) * u_base     + blend * unknown_prob

        # 数值稳定 & 归一
        s = mod_probs.sum() + unknown_prob
        if s <= eps:
            mod_probs = base_probs
            unknown_prob = 0.0
        else:
            mod_probs   /= s
            unknown_prob/= s

        return mod_probs.astype(np.float32), float(unknown_prob)


def _fit_weibull_tail(tail: np.ndarray) -> Tuple[float, float]:
    tail = tail.astype(np.float64)
    logs = np.log(tail)
    k = 1.0
    for _ in range(100):
        xk = tail ** k
        sxk = xk.sum()
        sxklog = (xk * logs).sum()
        sxklog2 = (xk * logs * logs).sum()
        f = (1.0 / k) + logs.mean() - (sxklog / sxk)
        if abs(f) < 1e-6:
            break
        df = -1.0 / (k * k) - (sxklog2 * sxk - sxklog * sxklog) / (sxk * sxk)
        if df == 0:
            break
        k_new = k - f / df
        if k_new <= 0 or not np.isfinite(k_new):
            break
        k = k_new
    scale = (tail ** k).mean() ** (1.0 / k)
    return float(k), float(scale)


# ========================== Metrics & Plots ==========================

def _compute_oscr(known_det: np.ndarray, known_correct: np.ndarray, unk_det: np.ndarray) -> float:
    scores = np.concatenate([known_det, unk_det])
    labels = np.concatenate([known_correct.astype(int), np.zeros_like(unk_det, dtype=int)])
    order = np.argsort(scores)[::-1]
    tk, tu = len(known_det), len(unk_det)
    if tk == 0 or tu == 0:
        return float("nan")
    tp = fp = 0
    ccr = [0.0]; fpr = [0.0]
    for idx in order:
        if labels[idx] == 1: tp += 1
        else: fp += 1
        ccr.append(tp / tk); fpr.append(fp / tu)
    return float(np.trapz(ccr, fpr))

def _compute_metrics(known_scores, unknown_scores, known_logits, known_labels) -> Dict[str, float]:
    y_true = np.concatenate([np.zeros_like(known_scores), np.ones_like(unknown_scores)])
    y_scores = np.concatenate([known_scores, unknown_scores])
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    auroc = auc(fpr, tpr)
    prec, rec, _ = precision_recall_curve(y_true, y_scores)
    aupr = auc(rec, prec)
    mask = tpr >= 0.95
    fpr95 = float(np.min(fpr[mask])) if np.any(mask) else 1.0

    sm = _softmax(known_logits)
    pred = sm.argmax(axis=1)
    correct = (pred == known_labels).astype(int)
    oscr = _compute_oscr(-known_scores, correct, -unknown_scores)

    return {"auroc": float(auroc), "aupr": float(aupr), "fpr95": fpr95, "oscr": oscr}

def _plot_roc_curves(curves: Dict[str, Tuple[np.ndarray, np.ndarray]], out: Path) -> None:
    plt.figure(figsize=(8, 6))
    for name, (fpr, tpr) in curves.items():
        plt.plot(fpr, tpr, label=name)
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("Open-set ROC curves")
    plt.legend(); plt.grid(True, linestyle="--", alpha=0.4)
    out.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(); plt.savefig(out / "roc_curves.png", dpi=300); plt.close()

def _plot_score_histograms(scores: Dict[str, Tuple[np.ndarray, np.ndarray]], out: Path) -> None:
    cols = 2; rows = math.ceil(len(scores) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 6, rows * 4))
    axes = np.atleast_1d(axes).ravel()
    for ax, (name, (k, u)) in zip(axes, scores.items()):
        ax.hist(k, bins=40, alpha=0.7, label="Known")
        ax.hist(u, bins=40, alpha=0.7, label="Unknown")
        ax.set_title(name); ax.set_xlabel("Unknownness score"); ax.set_ylabel("Count")
        ax.legend(); ax.grid(True, linestyle="--", alpha=0.4)
    for ax in axes[len(scores):]: ax.axis("off")
    fig.tight_layout(); out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "score_histograms.png", dpi=300); plt.close(fig)

def _plot_metric_bars(metrics: Dict[str, Dict[str, float]], out: Path) -> None:
    names = list(metrics.keys())
    vals = [metrics[n]["auroc"] for n in names]
    plt.figure(figsize=(10, 5))
    bars = plt.bar(names, vals)
    plt.ylabel("AUROC"); plt.ylim(0, 1)
    plt.title("Open-set detector comparison")
    plt.grid(True, axis="y", linestyle="--", alpha=0.4)
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center")
    plt.tight_layout(); out.mkdir(parents=True, exist_ok=True)
    plt.savefig(out / "auroc_comparison.png", dpi=300); plt.close()


# ========================== Macro-F1/Precision/Recall（新增） ==========================

def _macro_prf_for_detector(
    name: str,
    k_scores: np.ndarray,              # 已知样本的“未知分数”（越大越可能未知）
    u_scores: np.ndarray,              # 未知样本的“未知分数”
    known_logits: np.ndarray,          # 已知样本 logits（C 维）
    unknown_logits: np.ndarray,        # 未知样本 logits（C 维）
    known_labels: np.ndarray,          # 已知样本标签（0..C-1）
    *,
    known_probs_override: np.ndarray | None = None,   # 可选：方法自己的已知概率（如 OpenMax 的重分配后概率）
    unknown_probs_override: np.ndarray | None = None, # 可选：同上（用于未知样本在“判为已知”时选类）
) -> dict:
    C = known_logits.shape[1]
    unknown_idx = C

    y_true_known   = known_labels.astype(int)
    y_true_unknown = np.full((u_scores.shape[0],), unknown_idx, dtype=int)
    y_true = np.concatenate([y_true_known, y_true_unknown], axis=0)

    def _sm(x):
        m = x.max(axis=1, keepdims=True)
        e = np.exp(x - m)
        return e / e.sum(axis=1, keepdims=True)

    k_probs_base = _sm(known_logits)
    u_probs_base = _sm(unknown_logits)

    k_probs = known_probs_override   if known_probs_override   is not None else k_probs_base
    u_probs = unknown_probs_override if unknown_probs_override is not None else u_probs_base

    all_scores = np.concatenate([k_scores, u_scores])
    cand = np.unique(all_scores)

    best = {"name": name, "threshold": None, "macro_f1": -1.0, "macro_precision": 0.0, "macro_recall": 0.0}

    for thr in cand:
        k_is_unk = (k_scores > thr)
        u_is_unk = (u_scores > thr)

        k_pred = np.where(k_is_unk, unknown_idx, k_probs.argmax(axis=1))
        u_pred_known = u_probs.argmax(axis=1)
        u_pred = np.where(u_is_unk, unknown_idx, u_pred_known)

        y_pred = np.concatenate([k_pred, u_pred], axis=0)

        f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        p  = precision_score(y_true, y_pred, average="macro", zero_division=0)
        r  = recall_score(y_true, y_pred, average="macro", zero_division=0)

        if f1 > best["macro_f1"]:
            best.update({"threshold": float(thr), "macro_f1": float(f1), "macro_precision": float(p), "macro_recall": float(r)})

    return best


# ========================== Main ==========================

def run_open_set_evaluation(cfg: OpenSetConfig = OpenSetConfig()) -> None:
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    if not cfg.checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {cfg.checkpoint_path}")
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    # 数据加载（注意 create_datasets 返回四个值）
    train_split, val_split, test_split, _ = create_datasets(
        cfg.train_data,
        test_mat_path=cfg.test_data,
        val_ratio=cfg.val_ratio,
        feature_key=cfg.feature_key,
        label_key=cfg.label_key,
        test_feature_key=cfg.test_feature_key,
        test_label_key=cfg.test_label_key,
        random_state=cfg.seed,
    )

    def _filter_known(data: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mask = np.isin(labels, cfg.known_classes)
        return data[mask], labels[mask]

    known_train_data, known_train_labels = _filter_known(train_split.data, train_split.labels)
    known_val_data, known_val_labels     = _filter_known(val_split.data,   val_split.labels)
    known_test_data, known_test_labels   = _filter_known(test_split.data,  test_split.labels)

    test_known_mask   = np.isin(test_split.labels, cfg.known_classes)
    unknown_test_data = test_split.data[~test_known_mask]
    unknown_test_labels = test_split.labels[~test_known_mask]

    if known_train_data.size == 0 or known_test_data.size == 0:
        raise RuntimeError("No samples from the configured known classes were found.")
    if unknown_test_data.size == 0:
        raise RuntimeError("No unknown-class samples detected in the test dataset.")

    unknown_class_ids = sorted(map(int, np.unique(unknown_test_labels)))
    print(
        f"Known train/val/test samples: {known_train_data.shape[0]} / "
        f"{known_val_data.shape[0]} / {known_test_data.shape[0]} | "
        f"Unknown test samples: {unknown_test_data.shape[0]} | Unknown class ids: {unknown_class_ids}"
    )

    # 模型
    num_known = len(cfg.known_classes)
    model = CNN_Transformer(num_cls=num_known).to(device)
    model.load_state_dict(torch.load(cfg.checkpoint_path, map_location=device))
    model.eval()

    # DataLoaders & embeddings
    train_loader = _build_dataloader(known_train_data, known_train_labels, cfg.batch_size)
    val_loader   = _build_dataloader(known_val_data,   known_val_labels,   cfg.batch_size) if known_val_data.size else None
    known_test_loader   = _build_dataloader(known_test_data,   known_test_labels,   cfg.batch_size)
    unknown_test_loader = _build_dataloader(unknown_test_data, unknown_test_labels, cfg.batch_size)

    train_logits, train_feats, train_labels_known = _extract_embeddings(model, train_loader, device)
    if val_loader is not None:
        val_logits, val_feats, val_labels_known = _extract_embeddings(model, val_loader, device)
    else:
        val_logits = np.empty((0, num_known), dtype=np.float32)
        val_feats  = np.empty((0, train_feats.shape[1]), dtype=np.float32)
        val_labels_known = np.empty((0,), dtype=np.int64)
    known_logits, known_feats, known_labels = _extract_embeddings(model, known_test_loader, device)
    unknown_logits, unknown_feats, _ = _extract_embeddings(model, unknown_test_loader, device)

    # 特征标准化（用于距离类方法 & OpenMax）
    fmean = train_feats.mean(axis=0, keepdims=True)
    fstd  = train_feats.std(axis=0, keepdims=True)
    fstd[fstd < 1e-6] = 1e-6
    def _std(x): return (x - fmean) / fstd if x.size else x
    train_feats  = _std(train_feats)
    val_feats    = _std(val_feats)
    known_feats  = _std(known_feats)
    unknown_feats= _std(unknown_feats)

    # 温度缩放（作用于 logits，仅用于校准）
    T = _calibrate_temperature(val_logits, val_labels_known, device, lr=cfg.temperature_lr, steps=cfg.temperature_steps) if val_logits.size else 1.0
    T = float(np.clip(T, 1e-3, 1e3))
    print(f"Calibrated temperature: {T:.3f}")
    def _apply_T(l): return l / T if l.size else l
    train_logits   = _apply_T(train_logits)
    val_logits     = _apply_T(val_logits)
    known_logits   = _apply_T(known_logits)
    unknown_logits = _apply_T(unknown_logits)

    # ------------- OpenMax 拟合（特征空间） -------------
    weibull = WeibullCalibrator(
        tail_size=cfg.tail_size,
        alpha=cfg.alpha,
        gate_scale=cfg.gate_scale,
        blend=cfg.blend,
    )
    weibull.fit(train_feats, train_labels_known, cfg.known_classes)

    # ------------- Mahalanobis 及其它距离基线 -------------
    def _mahalanobis_stats(features: np.ndarray, labels: np.ndarray, classes: Sequence[int]):
        means: Dict[int, np.ndarray] = {}
        centered = []
        for cls in classes:
            f = features[labels == cls]
            m = f.mean(axis=0)
            means[cls] = m
            centered.append(f - m)
        X = np.vstack(centered)
        cov = np.cov(X, rowvar=False, bias=True)
        cov += 1e-6 * np.eye(cov.shape[0], dtype=cov.dtype)
        prec = np.linalg.inv(cov)
        _sign, _logdet = np.linalg.slogdet(cov)  # 未使用；保留以便扩展
        return means, prec

    class_means, precision = _mahalanobis_stats(train_feats, train_labels_known, cfg.known_classes)

    def _maha(f, means, prec):
        return min(float((f - m) @ prec @ (f - m)) for m in means.values())

    def _euclid(f, means):
        return min(float(np.linalg.norm(f - m)) for m in means.values())

    def _cosine(f, means):
        fn = np.linalg.norm(f)
        if fn < 1e-12: return 1.0
        fu = f / fn
        best = 1.0
        for m in means.values():
            mn = np.linalg.norm(m)
            if mn < 1e-12: continue
            best = min(best, 1.0 - float(np.dot(fu, m / mn)))
        return best

    # ------------- 计算分数 & 评估 -------------
    roc_curves: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    hist_scores: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    metrics: Dict[str, Dict[str, float]] = {}

    def _commit(k_scores, u_scores, name: str):
        fpr, tpr, _ = roc_curve(
            np.concatenate([np.zeros_like(k_scores), np.ones_like(u_scores)]),
            np.concatenate([k_scores, u_scores]),
        )
        roc_curves[name] = (fpr, tpr)
        hist_scores[name] = (k_scores, u_scores)
        metrics[name] = _compute_metrics(k_scores, u_scores, known_logits, known_labels)

    # Mahalanobis
    maha_k = np.array([_maha(f, class_means, precision) for f in known_feats], dtype=np.float32)
    maha_u = np.array([_maha(f, class_means, precision) for f in unknown_feats], dtype=np.float32)
    _commit(maha_k, maha_u, "Mahalanobis")

    # Euclidean
    e_k = np.array([_euclid(f, class_means) for f in known_feats], dtype=np.float32)
    e_u = np.array([_euclid(f, class_means) for f in unknown_feats], dtype=np.float32)
    _commit(e_k, e_u, "Euclidean distance")

    # Cosine
    c_k = np.array([_cosine(f, class_means) for f in known_feats], dtype=np.float32)
    c_u = np.array([_cosine(f, class_means) for f in unknown_feats], dtype=np.float32)
    _commit(c_k, c_u, "Cosine distance")

    # Inverse feature norm
    inv_k = 1.0 / (_feature_norm(known_feats) + 1e-6)
    inv_u = 1.0 / (_feature_norm(unknown_feats) + 1e-6)
    _commit(inv_k, inv_u, "Inverse feature norm")

    # OpenMax（特征空间距离 + logits排序）
    om_k, om_u = [], []
    for lg, ft in zip(known_logits, known_feats):
        _, p = weibull.recalibrate(lg, ft)
        om_k.append(p)
    for lg, ft in zip(unknown_logits, unknown_feats):
        _, p = weibull.recalibrate(lg, ft)
        om_u.append(p)
    om_k = np.array(om_k, dtype=np.float32)
    om_u = np.array(om_u, dtype=np.float32)
    print("OpenMax mean unknown-prob: known=", float(om_k.mean()), " unknown=", float(om_u.mean()))
    _commit(om_k, om_u, "OpenMax")

    # 保存结果与可视化
    results_path = cfg.output_dir / "open_set_metrics.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {results_path}")

    summary_path = cfg.output_dir / "open_set_summary.json"
    summary = {
        "temperature": T,
        "known_classes": list(map(int, cfg.known_classes)),
        "unknown_class_ids": unknown_class_ids,
        "counts": {
            "train_known": int(known_train_data.shape[0]),
            "val_known":   int(known_val_data.shape[0]),
            "test_known":  int(known_test_data.shape[0]),
            "test_unknown":int(unknown_test_data.shape[0]),
        },
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved evaluation summary to {summary_path}")

    _plot_roc_curves(roc_curves, cfg.output_dir)
    _plot_score_histograms(hist_scores, cfg.output_dir)
    _plot_metric_bars(metrics, cfg.output_dir)

    # ====== 计算各 detector 的 macro-F1 / precision / recall（通过阈值最大化 F1） ======
    prf_table: Dict[str, dict] = {}

    for method_name in ["Mahalanobis", "Euclidean distance", "Cosine distance", "Inverse feature norm"]:
        k_scores, u_scores = hist_scores[method_name]
        res = _macro_prf_for_detector(
            method_name,
            k_scores, u_scores,
            known_logits, unknown_logits, known_labels,
        )
        prf_table[method_name] = res

    # OpenMax：用其重分配后的已知概率作为分类概率
    om_known_probs, om_unknown_probs = [], []
    for lg, ft in zip(known_logits, known_feats):
        kp, _ = weibull.recalibrate(lg, ft)
        om_known_probs.append(kp)
    for lg, ft in zip(unknown_logits, unknown_feats):
        kp, _ = weibull.recalibrate(lg, ft)
        om_unknown_probs.append(kp)
    om_known_probs = np.stack(om_known_probs, axis=0)
    om_unknown_probs = np.stack(om_unknown_probs, axis=0)

    om_k_scores, om_u_scores = hist_scores["OpenMax"]
    res = _macro_prf_for_detector(
        "OpenMax",
        om_k_scores, om_u_scores,
        known_logits, unknown_logits, known_labels,
        known_probs_override=om_known_probs,
        unknown_probs_override=om_unknown_probs,
    )
    prf_table["OpenMax"] = res

    print("\n==== Macro metrics by detector (threshold picked by max macro-F1) ====")
    for k, v in prf_table.items():
        print(f"{k:20s}  F1={v['macro_f1']:.4f}  P={v['macro_precision']:.4f}  R={v['macro_recall']:.4f}  thr={v['threshold']:.6f}")

    with open(cfg.output_dir / "macro_prf_by_detector.json", "w", encoding="utf-8") as f:
        json.dump(prf_table, f, indent=2)
    print(f"Saved macro PRF metrics to {cfg.output_dir / 'macro_prf_by_detector.json'}")

    # ====== t-SNE 可视化 ======
    _plot_tsne(known_feats, known_labels, unknown_feats, cfg.output_dir, cfg.seed)

    # 原始分数存档
    scores_path = cfg.output_dir / "detection_scores.npz"
    payload: Dict[str, np.ndarray] = {}
    for name, (ks, us) in hist_scores.items():
        payload[f"{name}_known"] = ks
        payload[f"{name}_unknown"] = us
    np.savez(scores_path, **payload)
    print(f"Saved detection scores to {scores_path}")


if __name__ == "__main__":
    run_open_set_evaluation()
