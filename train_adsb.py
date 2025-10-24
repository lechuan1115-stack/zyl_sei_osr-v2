#!/usr/bin/env python
# -*- coding:utf-8 -*-
"""Complete closed-set training pipeline for the ADS-B signal classifier.

This script trains and evaluates the model using ONLY the first seven classes
(known-classes). The remaining classes are excluded here and should be used
only in the open-set evaluation script.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import random
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader

from Confusion_matrix import plot_confusion_matrix
from mydata_read import ADSBSignalDataset, DatasetSplit, create_datasets
from mymodel1 import CNN_Transformer
from pytorchtools import EarlyStopping
from utils import AverageMeter


# ---------------------------------------------------------------------------
# Config & utils
# ---------------------------------------------------------------------------

@dataclass
class TrainingConfig:
    train_data: Path
    test_data: Path
    output_dir: Path = Path("training_outputs")
    epochs: int = 80
    batch_size: int = 128
    lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 5e-5
    warmup_epochs: int = 5
    patience: int = 20
    min_epochs: int = 20
    early_stop_delta: float = 1e-4
    num_workers: int = 0
    val_ratio: float = 0.1
    feature_key: str | None = None
    label_key: str | None = None
    test_feature_key: str | None = None
    test_label_key: str | None = None
    seed: int = 42
    # 只保留的“已知类”（这里是前 7 类）
    known_classes: Sequence[int] = tuple(range(7))


DEFAULT_CONFIG = TrainingConfig(
    train_data=Path(r"E:\数据集\ADS-B_Train_10X360-2_5-10-15-20dB.mat"),
    test_data=Path(r"E:\数据集\ADS-B_Test_10X360-2_5-10-15-20dB.mat"),
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Data preparation (filter to first 7 classes + remap labels to 0..6)
# ---------------------------------------------------------------------------

def _filter_and_remap(split: DatasetSplit,
                      known_classes: Sequence[int],
                      name: str) -> DatasetSplit:
    """Keep only known classes and REMAP their labels to 0..K-1."""
    mask = np.isin(split.labels, known_classes)
    if not np.any(mask):
        raise RuntimeError(
            f"Split '{name}' has none of the requested known classes: {known_classes}"
        )

    data = split.data[mask]
    labels = split.labels[mask]

    # remap labels: original ids (e.g. [0,1,2,3,4,5,6]) -> [0..K-1]
    known_sorted = tuple(sorted(known_classes))
    remap = {c: i for i, c in enumerate(known_sorted)}
    labels_remap = np.vectorize(lambda x: remap[int(x)])(labels)

    return DatasetSplit(data, labels_remap)


def prepare_dataloaders(config: TrainingConfig):
    # create_datasets 返回 4 个值（train/val/test/normalisation）
    train_split, val_split, test_split, _ = create_datasets(
        config.train_data,
        test_mat_path=config.test_data,
        val_ratio=config.val_ratio,
        feature_key=config.feature_key,
        label_key=config.label_key,
        test_feature_key=config.test_feature_key,
        test_label_key=config.test_label_key,
        random_state=config.seed,
    )

    known = tuple(sorted(config.known_classes))
    train_split = _filter_and_remap(train_split, known, "train")
    val_split   = _filter_and_remap(val_split,   known, "val")
    test_split  = _filter_and_remap(test_split,  known, "test")

    train_ds = ADSBSignalDataset(train_split.data, train_split.labels)
    val_ds   = ADSBSignalDataset(val_split.data,   val_split.labels)
    test_ds  = ADSBSignalDataset(test_split.data,  test_split.labels)

    loader_kwargs = dict(
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    train_loader = DataLoader(train_ds, shuffle=True,  drop_last=False, **loader_kwargs)
    val_loader   = DataLoader(val_ds,   shuffle=False, drop_last=False, **loader_kwargs)
    test_loader  = DataLoader(test_ds,  shuffle=False, drop_last=False, **loader_kwargs)

    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# Train / eval
# ---------------------------------------------------------------------------

def train_one_epoch(model, dataloader, criterion, optimizer, device) -> Tuple[float, float]:
    model.train()
    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    for x, y in dataloader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad()
        logits, _ = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        pred = logits.argmax(1)
        acc = (pred == y).float().mean().item()
        loss_meter.update(loss.item(), x.size(0))
        acc_meter.update(acc, x.size(0))
    return loss_meter.avg, acc_meter.avg


def evaluate(model, dataloader, criterion, device, *, collect_details=False):
    """当 collect_details=True 时，返回 y_true/y_pred/特征/softmax 概率，用于绘图。"""
    model.eval()
    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    ys, ps, feats, probs = [], [], [], []
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits, features = model(x)
            loss = criterion(logits, y)
            pred = logits.argmax(1)
            acc = (pred == y).float().mean().item()
            loss_meter.update(loss.item(), x.size(0))
            acc_meter.update(acc, x.size(0))
            if collect_details:
                ys.append(y.cpu().numpy())
                ps.append(pred.cpu().numpy())
                feats.append(features.cpu().numpy())
                probs.append(F.softmax(logits, dim=1).cpu().numpy())

    if collect_details:
        details = {
            "y_true": np.concatenate(ys),
            "y_pred": np.concatenate(ps),
            "features": np.concatenate(feats),
            "probabilities": np.concatenate(probs),
        }
    else:
        details = None
    return loss_meter.avg, acc_meter.avg, details


def adjust_lr(optimizer, epoch: int, config: TrainingConfig) -> float:
    if epoch <= config.warmup_epochs:
        lr = config.lr * epoch / max(1, config.warmup_epochs)
    else:
        prog = (epoch - config.warmup_epochs) / max(1, config.epochs - config.warmup_epochs)
        lr = config.min_lr + 0.5 * (config.lr - config.min_lr) * (1 + math.cos(math.pi * prog))
    lr = max(lr, config.min_lr)
    for g in optimizer.param_groups:
        g["lr"] = lr
    return lr


# ---------------------------------------------------------------------------
# Plot helpers (四张图)
# ---------------------------------------------------------------------------

def plot_training_curves(history: Dict[str, list], out: Path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(epochs, history["train_loss"], label="Train")
    ax[0].plot(epochs, history["val_loss"], label="Val")
    ax[0].set_title("Loss"); ax[0].grid(True); ax[0].legend()
    ax[1].plot(epochs, history["train_acc"], label="Train")
    ax[1].plot(epochs, history["val_acc"], label="Val")
    ax[1].set_title("Accuracy"); ax[1].grid(True); ax[1].legend()
    fig.tight_layout(); out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "training_curves.png", dpi=300); plt.close(fig)


def plot_per_class_accuracy(report: Dict[str, dict], output_dir: Path) -> None:
    class_ids = sorted(k for k in report.keys() if k.isdigit())
    if not class_ids:
        return
    recalls = [report[k]["recall"] for k in class_ids]
    labels = [f"Class {int(k)}" for k in class_ids]
    x = np.arange(len(labels))
    colors = plt.cm.tab10.colors[: len(labels)]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(x, recalls, color=colors)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Recall")
    ax.set_title("Per-class accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.bar_label(bars, labels=[f"{r*100:.1f}%" for r in recalls], padding=3)
    fig.tight_layout()
    fig.savefig(output_dir / "per_class_accuracy.png", dpi=300)
    plt.close(fig)


def plot_tsne_embeddings(features: np.ndarray, labels: np.ndarray,
                         output_dir: Path, *, seed: int, max_points: int = 5000) -> None:
    if features.shape[0] < 2:
        return
    rng = np.random.default_rng(seed)
    if features.shape[0] > max_points:
        idx = rng.choice(features.shape[0], size=max_points, replace=False)
        features = features[idx]; labels = labels[idx]
    scaler = StandardScaler()
    feats_std = scaler.fit_transform(features)
    max_valid = max(1, feats_std.shape[0] - 1)
    perplexity = min(30, max_valid)
    perplexity = max(perplexity, min(5, max_valid))
    tsne = TSNE(n_components=2, perplexity=perplexity, init="pca",
                learning_rate="auto", random_state=seed)
    emb = tsne.fit_transform(feats_std)
    fig, ax = plt.subplots(figsize=(7, 6))
    cmap = plt.cm.get_cmap("tab10", int(labels.max() + 1))
    sc = ax.scatter(emb[:, 0], emb[:, 1], c=labels, cmap=cmap, s=10, alpha=0.8)
    ax.legend(sc.legend_elements()[0], [f"Class {i}" for i in np.unique(labels)],
              title="Classes", loc="best", fontsize="small")
    ax.set_title("t-SNE projection of test embeddings"); ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "tsne_embeddings.png", dpi=300)
    plt.close(fig)


def plot_distance_distributions(features: np.ndarray, labels: np.ndarray,
                                output_dir: Path, *, seed: int, num_pairs: int = 20000) -> None:
    if features.shape[0] < 2:
        return
    rng = np.random.default_rng(seed)
    i1 = rng.integers(0, features.shape[0], size=num_pairs)
    i2 = rng.integers(0, features.shape[0], size=num_pairs)
    valid = i1 != i2
    same = (labels[i1] == labels[i2]) & valid
    diff = (~same) & valid
    d = np.linalg.norm(features[i1] - features[i2], axis=1)
    intra, inter = d[same], d[diff]
    if intra.size == 0 or inter.size == 0:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(intra, bins=50, alpha=0.6, label="Intra-class", color="#1f77b4", density=True)
    ax.hist(inter, bins=50, alpha=0.6, label="Inter-class", color="#ff7f0e", density=True)
    ax.set_title("Feature distance distributions"); ax.set_xlabel("Euclidean distance"); ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "feature_distance_distribution.png", dpi=300)
    plt.close(fig)


def plot_confidence_histogram(probabilities: np.ndarray, y_pred: np.ndarray, y_true: np.ndarray,
                              output_dir: Path) -> None:
    conf = probabilities.max(axis=1)
    correct = y_pred == y_true
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(conf[correct], bins=30, alpha=0.7, label="Correct", color="#2ca02c", range=(0, 1))
    ax.hist(conf[~correct], bins=30, alpha=0.7, label="Incorrect", color="#d62728", range=(0, 1))
    ax.set_title("Prediction confidence distribution")
    ax.set_xlabel("Maximum softmax confidence"); ax.set_ylabel("Count"); ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "confidence_histogram.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(config: TrainingConfig = DEFAULT_CONFIG) -> None:
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    config.output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader = prepare_dataloaders(config)

    # 这里就固定为 7（已知类个数），与上面的 remap 保持一致
    num_classes = len(config.known_classes)
    model = CNN_Transformer(num_cls=num_classes).to(device)

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    early_stopping = EarlyStopping(
        patience=config.patience,
        verbose=True,
        path=str(config.output_dir / "best_model.pt"),
        delta=config.early_stop_delta,
    )

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": []}

    for epoch in range(1, config.epochs + 1):
        lr_now = adjust_lr(optimizer, epoch, config)
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc, _ = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        history["lr"].append(lr_now)

        print(f"Epoch {epoch:03d} | "
              f"train_loss={tr_loss:.4f} acc={tr_acc:.4f} | "
              f"val_loss={va_loss:.4f} acc={va_acc:.4f} | lr={lr_now:.6f}")

        early_stopping(va_loss, model)
        if early_stopping.early_stop and epoch >= config.min_epochs:
            print("Early stopping triggered.")
            break
        if early_stopping.early_stop and epoch < config.min_epochs:
            # 强制至少训练到 min_epochs
            early_stopping.early_stop = False
            early_stopping.counter = 0

    # 恢复最佳验证损失的模型
    best = config.output_dir / "best_model.pt"
    if best.exists():
        model.load_state_dict(torch.load(best, map_location=device))

    plot_training_curves(history, config.output_dir)

    # 测试集评估（收集细节用于画图）
    te_loss, te_acc, details = evaluate(
        model, test_loader, criterion, device, collect_details=True
    )
    print(f"Test loss: {te_loss:.4f} | Test acc: {te_acc:.4f}")
    y_true = details["y_true"]; y_pred = details["y_pred"]
    features = details["features"]; probabilities = details["probabilities"]

    # 保存指标
    metrics = {
        "train_history": history,
        "test_loss": te_loss,
        "test_accuracy": te_acc,
        "num_classes": num_classes,
        "known_classes": list(config.known_classes),
    }
    with open(config.output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # 分类报告 & 混淆矩阵（类别名固定为 Class 0..6）
    target_names = [f"Class {i}" for i in range(num_classes)]
    report = classification_report(
        y_true, y_pred, labels=list(range(num_classes)),
        target_names=target_names, digits=4, output_dict=True, zero_division=0
    )
    with open(config.output_dir / "classification_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    fig = plot_confusion_matrix(
        y_true, y_pred, class_names=target_names,
        normalize=True, title="Normalised confusion matrix",
        save_path=config.output_dir / "confusion_matrix.png",
    )
    plt.close(fig)
    fig = plot_confusion_matrix(
        y_true, y_pred, class_names=target_names,
        normalize=False, title="Confusion matrix (counts)",
        save_path=config.output_dir / "confusion_matrix_counts.png",
    )
    plt.close(fig)

    # === 你要的四张闭集图 ===
    plot_per_class_accuracy(report, config.output_dir)
    plot_tsne_embeddings(features, y_true, config.output_dir, seed=config.seed)
    plot_distance_distributions(features, y_true, config.output_dir, seed=config.seed)
    plot_confidence_histogram(probabilities, y_pred, y_true, config.output_dir)


if __name__ == "__main__":
    main()
