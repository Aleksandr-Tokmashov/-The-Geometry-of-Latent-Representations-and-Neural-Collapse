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
    # Нормируем расстояние между центрами на средний внутриклассовый RMS-разброс.
    denominator = np.sqrt((within[:, None] + within[None, :]) / 2.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = distances / denominator
    return {"centers": centers, "within_class_mean_squared_radius": within,
            "center_distances": distances, "relative_distances": relative}


def collect_embeddings(model: torch.nn.Module, loader: torch.utils.data.DataLoader,
                       device: torch.device, show_progress: bool = True
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Извлекает признаки и обе версии меток без построения графа градиентов."""
    model.eval()
    embeddings, targets, originals = [], [], []
    with torch.inference_mode():
        for images, target, original in tqdm(loader, desc="embeddings", leave=False,
                                             dynamic_ncols=True, disable=not show_progress):
            embeddings.append(model.forward_features(images.to(device)).cpu().numpy())
            targets.append(target.numpy()); originals.append(original.numpy())
    return np.concatenate(embeddings), np.concatenate(targets), np.concatenate(originals)


def collect_embeddings_with_predictions(
        model: torch.nn.Module, loader: torch.utils.data.DataLoader,
        device: torch.device, show_progress: bool = True
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Извлекает признаки, метки и предсказания классификатора."""
    model.eval()
    embeddings, targets, originals, predictions = [], [], [], []
    with torch.inference_mode():
        for images, target, original in tqdm(loader, desc="embeddings", leave=False,
                                             dynamic_ncols=True, disable=not show_progress):
            features = model.forward_features(images.to(device))
            logits = model.backbone.fc(features)
            embeddings.append(features.cpu().numpy())
            targets.append(target.numpy())
            originals.append(original.numpy())
            predictions.append(logits.argmax(dim=1).cpu().numpy())
    return (np.concatenate(embeddings), np.concatenate(targets),
            np.concatenate(originals), np.concatenate(predictions))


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


def neural_collapse_metrics(train_features: np.ndarray, train_labels: np.ndarray,
                            classifier_weights: np.ndarray,
                            train_predictions: np.ndarray,
                            test_features: np.ndarray, test_labels: np.ndarray,
                            test_predictions: np.ndarray) -> dict[str, object]:
    """Вычисляет показатели NC1-NC4 для одного чекпоинта."""
    classes = np.unique(train_labels)
    means = np.stack([train_features[train_labels == label].mean(axis=0)
                      for label in classes])
    global_mean = train_features.mean(axis=0)
    residuals = train_features - means[np.searchsorted(classes, train_labels)]
    within_trace = np.square(residuals).sum() / len(train_features)
    between_trace = np.square(means - global_mean).sum(axis=1).mean()

    centered_means = means - means.mean(axis=0, keepdims=True)
    center_norms = np.linalg.norm(centered_means, axis=1)
    unit_means = centered_means / np.maximum(center_norms[:, None], 1e-12)
    cosine_gram = unit_means @ unit_means.T
    off_diagonal = cosine_gram[~np.eye(len(classes), dtype=bool)]
    ideal_cosine = -1.0 / (len(classes) - 1)

    centered_weights = classifier_weights - classifier_weights.mean(axis=0, keepdims=True)
    weight_norms = np.linalg.norm(centered_weights, axis=1, keepdims=True)
    unit_weights = centered_weights / np.maximum(weight_norms, 1e-12)
    nc3_cosines = np.sum(unit_means * unit_weights, axis=1)

    def compare(features: np.ndarray, labels: np.ndarray,
                predictions: np.ndarray) -> dict[str, float]:
        squared_distances = (
            np.square(features).sum(axis=1, keepdims=True)
            - 2 * features @ means.T
            + np.square(means).sum(axis=1)
        )
        nearest_center = classes[squared_distances.argmin(axis=1)]
        return {
            "classifier_accuracy": float(np.mean(predictions == labels)),
            "nearest_center_accuracy": float(np.mean(nearest_center == labels)),
            "classifier_NCC_agreement": float(np.mean(predictions == nearest_center)),
        }

    return {
        "NC1_within_between_trace_ratio": float(within_trace / between_trace),
        "NC2_offdiagonal_cosine_mean": float(off_diagonal.mean()),
        "NC2_ideal_offdiagonal_cosine": float(ideal_cosine),
        "NC2_offdiagonal_cosine_RMSE": float(
            np.sqrt(np.mean((off_diagonal - ideal_cosine) ** 2))
        ),
        "NC2_center_norm_CV": float(center_norms.std() / center_norms.mean()),
        "NC3_weight_center_cosine_mean": float(nc3_cosines.mean()),
        "NC3_weight_center_cosine_min": float(nc3_cosines.min()),
        "NC4_train": compare(train_features, train_labels, train_predictions),
        "NC4_test": compare(test_features, test_labels, test_predictions),
    }
