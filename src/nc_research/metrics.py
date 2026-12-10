"""Метрики геометрии скрытых представлений."""

from __future__ import annotations

import numpy as np
import torch
from tqdm.auto import tqdm


def class_geometry(features: np.ndarray, labels: np.ndarray, num_classes: int
                   ) -> dict[str, np.ndarray]:
    """Считает центры классов, разбросы и расстояния между центрами."""
    centers = np.full((num_classes, features.shape[1]), np.nan, dtype=np.float64)
    within = np.full(num_classes, np.nan, dtype=np.float64)
    for cls in range(num_classes):
        points = features[labels == cls].astype(np.float64, copy=False)
        if len(points):
            centers[cls] = points.mean(axis=0)
            within[cls] = np.mean(np.sum((points - centers[cls]) ** 2, axis=1))
    delta = centers[:, None, :] - centers[None, :, :]
    distances = np.sqrt(np.sum(delta ** 2, axis=2))
    denominator = np.sqrt(within[:, None] * within[None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = distances / denominator
    return {"centers": centers, "within_class_mean_squared_radius": within,
            "center_distances": distances, "relative_distances": relative}


def collect_embeddings(model: torch.nn.Module, loader: torch.utils.data.DataLoader,
                       device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Извлекает признаки и обе версии меток без построения графа градиентов."""
    model.eval()
    embeddings, targets, originals = [], [], []
    with torch.inference_mode():
        for images, target, original in tqdm(loader, desc="embeddings", leave=False, dynamic_ncols=True):
            embeddings.append(model.forward_features(images.to(device)).cpu().numpy())
            targets.append(target.numpy()); originals.append(original.numpy())
    return np.concatenate(embeddings), np.concatenate(targets), np.concatenate(originals)


def clustering_metrics(true_labels: np.ndarray, predicted_labels: np.ndarray) -> dict[str, float]:
    """Считает accuracy после оптимального сопоставления, ARI и NMI."""
    from scipy.optimize import linear_sum_assignment
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    true_values, true_inverse = np.unique(true_labels, return_inverse=True)
    pred_values, pred_inverse = np.unique(predicted_labels, return_inverse=True)
    contingency = np.zeros((len(true_values), len(pred_values)), dtype=np.int64)
    np.add.at(contingency, (true_inverse, pred_inverse), 1)
    rows, cols = linear_sum_assignment(contingency.max(initial=0) - contingency)
    matched = int(contingency[rows, cols].sum())
    return {"matched_accuracy": matched / len(true_labels),
            "ari": float(adjusted_rand_score(true_labels, predicted_labels)),
            "nmi": float(normalized_mutual_info_score(true_labels, predicted_labels))}
