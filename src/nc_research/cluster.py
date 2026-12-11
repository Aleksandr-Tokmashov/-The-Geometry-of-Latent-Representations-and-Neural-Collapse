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
                              test_group_predicted: np.ndarray,
                              output_dir: str | Path, seed: int = 42) -> dict[str, object]:
    """Кластеризует train-группы и оценивает test без истинных меток при назначении."""
    from scipy.optimize import linear_sum_assignment
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    train_cluster = np.full(len(train_z), -1, dtype=np.int64)
    test_cluster = np.full(len(test_z), -1, dtype=np.int64)
    train_original_pred = np.full(len(train_z), -1, dtype=np.int64)
    test_original_pred = np.full(len(test_z), -1, dtype=np.int64)
    conditional_test_pred = np.full(len(test_z), -1, dtype=np.int64)
    centers: dict[int, np.ndarray] = {}
    cluster_to_original: dict[int, dict[int, int]] = {}
    records: list[dict[str, object]] = []
    for group_index, group in enumerate(np.unique(train_group)):
        train_idx = np.flatnonzero(train_group == group)
        estimator = KMeans(n_clusters=2, n_init=20, random_state=seed)
        train_local = estimator.fit_predict(train_z[train_idx])
        train_cluster[train_idx] = group_index * 2 + train_local
        centers[int(group)] = estimator.cluster_centers_

        class_values = np.unique(train_original[train_idx])
        contingency = np.zeros((len(class_values), 2), dtype=np.int64)
        for row, class_value in enumerate(class_values):
            for cluster_value in range(2):
                contingency[row, cluster_value] = np.sum(
                    (train_original[train_idx] == class_value) & (train_local == cluster_value)
                )
        rows, cols = linear_sum_assignment(contingency.max(initial=0) - contingency)
        mapping = {int(cols[j]): int(class_values[rows[j]]) for j in range(len(rows))}
        cluster_to_original[int(group)] = mapping
        train_original_pred[train_idx] = np.asarray([mapping[int(c)] for c in train_local])

        # Основной результат: coarse-группу выбирает сама классификационная модель.
        routed_idx = np.flatnonzero(test_group_predicted == group)
        if len(routed_idx):
            delta = test_z[routed_idx, None, :] - estimator.cluster_centers_[None, :, :]
            local = np.argmin(np.sum(delta ** 2, axis=2), axis=1)
            test_cluster[routed_idx] = group_index * 2 + local
            test_original_pred[routed_idx] = np.asarray([mapping[int(c)] for c in local])

        # Условная оценка дана только для сравнения и использует известную coarse-метку test.
        conditional_idx = np.flatnonzero(test_group == group)
        if len(conditional_idx):
            delta = test_z[conditional_idx, None, :] - estimator.cluster_centers_[None, :, :]
            local = np.argmin(np.sum(delta ** 2, axis=2), axis=1)
            conditional_test_pred[conditional_idx] = np.asarray([mapping[int(c)] for c in local])
            records.append({
                "coarse_group": int(group),
                "train_count": int(len(train_idx)),
                "test_count": int(len(conditional_idx)),
                "train_matched_accuracy": clustering_metrics(
                    train_original[train_idx], train_cluster[train_idx]
                )["matched_accuracy"],
                "test_coarse_routing_accuracy": float(np.mean(test_group_predicted[conditional_idx] == group)),
                "test_end_to_end_accuracy": float(np.mean(
                    test_original_pred[conditional_idx] == test_original[conditional_idx]
                )),
                "test_conditional_accuracy_given_true_group": float(np.mean(
                    conditional_test_pred[conditional_idx] == test_original[conditional_idx]
                )),
                "cluster_to_original_label_map": {str(k): v for k, v in mapping.items()},
            })

    if np.any(test_original_pred < 0):
        raise ValueError("Some test examples were routed to an unknown coarse group")
    test_end_to_end = {
        "accuracy": float(np.mean(test_original_pred == test_original)),
        "ari": float(adjusted_rand_score(test_original, test_original_pred)),
        "nmi": float(normalized_mutual_info_score(test_original, test_original_pred)),
        "coarse_routing_accuracy": float(np.mean(test_group_predicted == test_group)),
    }
    conditional_test_accuracy = float(np.mean(conditional_test_pred == test_original))

    # PCA обучается на train-признаках и затем применяется к test-признакам.
    pca = PCA(n_components=2, random_state=seed)
    train_2d = pca.fit_transform(train_z)
    test_2d = pca.transform(test_z)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, points, groups, labels, title in [
        (axes[0], train_2d, train_group, train_cluster, "Train: K-means clusters"),
        (axes[1], test_2d, test_group_predicted, test_cluster, "Test: predicted coarse group, then K-means"),
    ]:
        for group in np.unique(groups):
            mask = groups == group
            ax.scatter(points[mask, 0], points[mask, 1], c=labels[mask], cmap="coolwarm", s=5, alpha=.5)
        ax.set_title(title); ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    fig.savefig(output / "coarse_kmeans_pca.png", dpi=160); plt.close(fig)
    np.savez_compressed(output / "cluster_assignments.npz",
                        train_pred_cluster=train_cluster, test_pred_cluster=test_cluster,
                        train_pred_original=train_original_pred, test_pred_original=test_original_pred,
                        test_predicted_group=test_group_predicted,
                        train_group=train_group, train_original=train_original,
                        test_group=test_group, test_original=test_original,
                        conditional_test_pred_original=conditional_test_pred,
                        train_pca=train_2d, test_pca=test_2d,
                        explained_variance_ratio=pca.explained_variance_ratio_,
                        centers=np.stack([centers[k] for k in sorted(centers)]))
    result = {"per_group": records,
              "train_in_sample_accuracy_after_train_mapping": float(np.mean(train_original_pred == train_original)),
              "test_end_to_end": test_end_to_end,
              "test_conditional_accuracy_given_true_coarse_group": conditional_test_accuracy,
              "cluster_to_original_label_map_learned_on_train": {
                  str(group): {str(k): v for k, v in mapping.items()}
                  for group, mapping in cluster_to_original.items()
              },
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
