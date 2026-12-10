"""Кластеризация и PCA для укрупнённых классов."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from .metrics import clustering_metrics


def cluster_coarse_embeddings(train_z: np.ndarray, train_group: np.ndarray,
                              train_original: np.ndarray, test_z: np.ndarray,
                              test_group: np.ndarray, test_original: np.ndarray,
                              output_dir: str | Path, seed: int = 42) -> dict[str, object]:
    """Обучает K-means на train и назначает test по ближайшим центрам."""
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    train_pred = np.full(len(train_z), -1, dtype=np.int64)
    test_pred = np.full(len(test_z), -1, dtype=np.int64)
    centers: dict[int, np.ndarray] = {}
    records: list[dict[str, object]] = []
    for group_index, group in enumerate(np.unique(train_group)):
        train_idx = np.flatnonzero(train_group == group)
        test_idx = np.flatnonzero(test_group == group)
        estimator = KMeans(n_clusters=2, n_init=20, random_state=seed)
        # Номера кластеров должны различаться между укрупнёнными группами.
        train_pred[train_idx] = group_index * 2 + estimator.fit_predict(train_z[train_idx])
        centers[int(group)] = estimator.cluster_centers_
        if len(test_idx):
            delta = test_z[test_idx, None, :] - estimator.cluster_centers_[None, :, :]
            test_pred[test_idx] = group_index * 2 + np.argmin(np.sum(delta ** 2, axis=2), axis=1)
        records.append({"coarse_group": int(group), "train_count": len(train_idx), "test_count": len(test_idx),
                        "train": clustering_metrics(train_original[train_idx], train_pred[train_idx]),
                        "test": clustering_metrics(test_original[test_idx], test_pred[test_idx]) if len(test_idx) else {}})

    # PCA обучается на train-признаках и затем применяется к test-признакам.
    pca = PCA(n_components=2, random_state=seed)
    train_2d = pca.fit_transform(train_z)
    test_2d = pca.transform(test_z)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, points, groups, labels, title in [
        (axes[0], train_2d, train_group, train_pred, "Train: K-means clusters"),
        (axes[1], test_2d, test_group, test_pred, "Test: nearest train centers"),
    ]:
        for group in np.unique(groups):
            mask = groups == group
            ax.scatter(points[mask, 0], points[mask, 1], c=labels[mask], cmap="coolwarm", s=5, alpha=.5)
        ax.set_title(title); ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    fig.savefig(output / "coarse_kmeans_pca.png", dpi=160); plt.close(fig)
    np.savez_compressed(output / "cluster_assignments.npz", train_pred=train_pred, test_pred=test_pred,
                        train_group=train_group, train_original=train_original,
                        test_group=test_group, test_original=test_original,
                        train_pca=train_2d, test_pca=test_2d,
                        explained_variance_ratio=pca.explained_variance_ratio_,
                        centers=np.stack([centers[k] for k in sorted(centers)]))
    result = {"per_group": records,
              "train_overall": clustering_metrics(train_original, train_pred),
              "test_overall": clustering_metrics(test_original, test_pred),
              "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
              "pca_cumulative_explained_variance": float(pca.explained_variance_ratio_.sum())}
    (output / "clustering_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.json_normalize(records, sep="_").to_csv(output / "clustering_metrics.csv", index=False)
    return result


def plot_history(history_paths: list[str | Path], output: str | Path) -> None:
    """Строит графики по сохранённой истории обучения."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5), constrained_layout=True)
    for path in history_paths:
        frame = pd.read_csv(path); label = Path(path).stem
        for ax, metric in zip(axes[:2], ("loss", "accuracy")):
            for split in ("train", "test"):
                col = f"{split}_{metric}"
                if col in frame:
                    ax.plot(frame["epoch"], frame[col], marker=".", label=f"{label} {split}")
            ax.set_xlabel("Epoch"); ax.set_ylabel(metric); ax.legend()
        for metric in ("train_mean_within_class_radius", "mean_center_distance"):
            if metric in frame:
                axes[2].plot(frame["epoch"], frame[metric], marker=".", label=f"{label} {metric}")
    axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Embedding geometry"); axes[2].legend()
    fig.savefig(output, dpi=160); plt.close(fig)


def compare_final_epochs(history_paths: list[str | Path], output: str | Path) -> pd.DataFrame:
    """Создаёт таблицу с последними метриками экспериментов."""
    rows = []
    for path in history_paths:
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        row = frame.sort_values("epoch").iloc[-1].to_dict()
        row["experiment"] = Path(path).stem
        rows.append(row)
    result = pd.DataFrame(rows)
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    return result
