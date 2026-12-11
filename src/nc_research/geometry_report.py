"""Построение графиков геометрии представлений и сводки поздних эпох."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FINE_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
COARSE_CLASSES = (
    "airplane/automobile", "bird/cat", "deer/dog",
    "frog/horse", "ship/truck",
)
ORIGINAL_PAIRS = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9))


def _load_geometry(root: Path, regime: str) -> dict[str, np.ndarray]:
    path = root / "metrics" / f"{regime}_geometry.npz"
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    within = data["within_class_mean_squared_radius"]
    rms_radius = np.sqrt((within[:, :, None] + within[:, None, :]) / 2.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        data["relative_distances"] = data["center_distances"] / rms_radius
    return data


def _geometry_diagnostics(data: dict[str, np.ndarray], class_count: int) -> dict[str, np.ndarray]:
    centers = data["centers"]
    within = data["within_class_mean_squared_radius"]
    relative = data["relative_distances"]
    pair_distances = data["center_distances"]
    counts = np.full(class_count, 5000.0 if class_count == 10 else 10000.0)
    off_diagonal = ~np.eye(class_count, dtype=bool)
    nc1, nc2, norm_cv, mean_relative, mean_distance = [], [], [], [], []

    for epoch_index, center in enumerate(centers):
        global_center = center.mean(axis=0)
        within_trace = np.sum(counts * within[epoch_index])
        between_trace = np.sum(counts[:, None] * (center - global_center) ** 2)
        nc1.append(within_trace / between_trace)

        centered = center - global_center
        norms = np.linalg.norm(centered, axis=1)
        unit = centered / np.maximum(norms[:, None], 1e-12)
        cosines = unit @ unit.T
        target = -1.0 / (class_count - 1)
        nc2.append(np.sqrt(np.mean((cosines[off_diagonal] - target) ** 2)))
        norm_cv.append(np.std(norms) / np.mean(norms))
        mean_relative.append(np.mean(relative[epoch_index][off_diagonal]))
        mean_distance.append(np.mean(pair_distances[epoch_index][off_diagonal]))

    return {
        "NC1": np.asarray(nc1),
        "NC2_RMSE": np.asarray(nc2),
        "center_norm_CV": np.asarray(norm_cv),
        "mean_relative_distance": np.asarray(mean_relative),
        "mean_pairwise_center_distance": np.asarray(mean_distance),
    }


def _plot_pairwise_heatmap(data: dict[str, np.ndarray], labels: tuple[str, ...],
                           regime: str, output: Path, seed: int) -> Path:
    distances = data["center_distances"]
    epochs = data["epochs"]
    first, second = np.triu_indices(len(labels), k=1)
    pair_names = [f"{labels[a]} – {labels[b]}" for a, b in zip(first, second)]
    values = distances[:, first, second].T

    fig_height = max(4.5, 0.24 * len(pair_names))
    fig, axis = plt.subplots(figsize=(13, fig_height))
    image = axis.imshow(
        values, origin="lower", aspect="auto", interpolation="nearest",
        extent=[epochs[0] - 0.5, epochs[-1] + 0.5, -0.5, len(pair_names) - 0.5],
        cmap="viridis",
    )
    axis.set_yticks(np.arange(len(pair_names)))
    axis.set_yticklabels(pair_names, fontsize=7)
    axis.set_xlabel("Эпоха")
    axis.set_ylabel("Пара центров классов")
    axis.set_title(f"{regime}: расстояния между центрами по эпохам, seed {seed}")
    fig.colorbar(image, ax=axis, label="Евклидово расстояние")
    fig.tight_layout()
    path = output / f"{regime}_pairwise_center_distances_seed{seed}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_training_history(root: Path, output: Path, seed: int) -> Path:
    fine = pd.read_csv(root / "history" / "fine.csv")
    coarse = pd.read_csv(root / "history" / "coarse.csv")
    fig, axes = plt.subplots(3, 1, figsize=(7.1, 5.2), sharex=True)
    fig.subplots_adjust(left=.12, right=.72, top=.91, bottom=.10, hspace=.45)

    for history, name, color in (
        (fine, "fine (10 классов)", "#2864a5"),
        (coarse, "coarse (5 групп)", "#c65d2e"),
    ):
        axes[0].plot(history.epoch, history.train_accuracy * 100, color=color, lw=1.1, label=f"{name}: train")
        axes[0].plot(history.epoch, history.test_accuracy * 100, color=color, lw=1.1, ls="--", label=f"{name}: test")
        axes[1].plot(history.epoch, history.train_loss, color=color, lw=1.1, label=f"{name}: train")
        axes[1].plot(history.epoch, history.test_loss, color=color, lw=1.1, ls="--", label=f"{name}: test")
        axes[2].plot(history.epoch, history.train_mean_within_class_radius, color=color, lw=1.1, label=f"{name}: W")
        axes[2].plot(history.epoch, history.mean_center_distance, color=color, lw=1.1, ls="--", label=f"{name}: D")

    axes[0].set_title("Точность классификации")
    axes[0].set_ylabel("%")
    axes[0].set_ylim(25, 100)
    axes[1].set_title("Потери Cross-entropy")
    axes[1].set_ylabel("Loss")
    axes[2].set_title("Геометрия train-представлений")
    axes[2].set_ylabel("Значение")
    axes[2].set_xlabel("Эпоха")
    for axis in axes:
        axis.grid(alpha=.25)
        axis.legend(loc="center left", bbox_to_anchor=(1.03, .5), frameon=False, fontsize=7)
    axes[2].set_xlim(0, max(300, int(fine.epoch.max())))
    fig.suptitle(f"Обучение ResNet-18, seed {seed}", fontsize=10)
    path = output / f"training_geometry_seed{seed}.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def build_geometry_report(artifacts_root: str | Path, seed: int = 123,
                          window_size: int = 50,
                          output_dir: str | Path | None = None) -> dict[str, Path]:
    """Сохраняет динамику расстояний, диагностику NC1/NC2 и таблицу окон."""
    if window_size < 1:
        raise ValueError("window_size must be positive")
    root = Path(artifacts_root)
    output = Path(output_dir) if output_dir else root / "results"
    output.mkdir(parents=True, exist_ok=True)
    fine = _load_geometry(root, "fine")
    coarse = _load_geometry(root, "coarse")

    paths = {
        "fine_pairwise": _plot_pairwise_heatmap(fine, FINE_CLASSES, "fine", output, seed),
        "coarse_pairwise": _plot_pairwise_heatmap(coarse, COARSE_CLASSES, "coarse", output, seed),
        "training": _plot_training_history(root, output, seed),
    }

    fine_epochs = fine["epochs"]
    fig, axis = plt.subplots(figsize=(10, 5))
    for (first, second), label in zip(ORIGINAL_PAIRS, (
        "airplane–automobile", "bird–cat", "deer–dog", "frog–horse", "ship–truck"
    )):
        axis.plot(fine_epochs, fine["center_distances"][:, first, second], label=label)
    axis.set_xlabel("Эпоха")
    axis.set_ylabel("Расстояние между центрами")
    axis.set_title(f"Расстояния по исходным парам классов, fine, seed {seed}")
    axis.grid(alpha=.25)
    axis.legend()
    fig.tight_layout()
    paths["fine_original_pairs"] = output / f"fine_original_pair_distances_seed{seed}.png"
    fig.savefig(paths["fine_original_pairs"], dpi=180, bbox_inches="tight")
    plt.close(fig)

    relative = fine["relative_distances"]
    fig, axis = plt.subplots(figsize=(7.1, 3.7))
    for (first, second), label in zip(ORIGINAL_PAIRS, (
        "самолёт–автомобиль", "птица–кошка", "олень–собака",
        "лягушка–лошадь", "корабль–грузовик"
    )):
        axis.plot(fine_epochs, relative[:, first, second], lw=1.0, label=label)
    axis.set_xlabel("Эпоха")
    axis.set_ylabel("Относительное расстояние R")
    axis.set_title(f"Разделимость исходных пар в fine, seed {seed}")
    axis.grid(alpha=.25)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
                ncol=3, frameon=False, fontsize=8)
    fig.subplots_adjust(left=.12, right=.98, top=.86, bottom=.31)
    paths["fine_pair_separability"] = output / f"fine_pair_separability_seed{seed}.png"
    fig.savefig(paths["fine_pair_separability"], dpi=220, bbox_inches="tight")
    plt.close(fig)

    fine_diag = _geometry_diagnostics(fine, 10)
    coarse_diag = _geometry_diagnostics(coarse, 5)
    fig, axes = plt.subplots(3, 1, figsize=(6.3, 6.3))
    fig.subplots_adjust(left=.15, right=.97, top=.94, bottom=.08, hspace=.40)
    axes[0].plot(fine_epochs, fine_diag["NC1"], label="fine, 10 классов")
    axes[0].plot(coarse["epochs"], coarse_diag["NC1"], label="coarse, 5 групп")
    axes[0].set_ylabel("NC1")
    axes[0].set_title("Отношение внутриклассового и межклассового разброса")
    axes[1].plot(fine_epochs, fine_diag["NC2_RMSE"], label="fine, 10 классов")
    axes[1].plot(coarse["epochs"], coarse_diag["NC2_RMSE"], label="coarse, 5 групп")
    axes[1].set_ylabel("RMSE NC2")
    axes[1].set_title("Отклонение косинусов центров от ETF")
    axes[2].plot(fine_epochs, fine_diag["mean_relative_distance"], label="fine: среднее по 5 исходным парам")
    axes[2].set_ylabel("Среднее R")
    axes[2].set_xlabel("Эпоха")
    axes[2].set_title("Разделимость исходных пар в fine")
    for axis in axes:
        axis.grid(alpha=.25)
        axis.legend(frameon=False)
    paths["nc_dynamics"] = output / f"fine_nc1_nc2_seed{seed}.png"
    fig.savefig(paths["nc_dynamics"], dpi=220, bbox_inches="tight")
    plt.close(fig)

    distance_fig, distance_axes = plt.subplots(1, 2, figsize=(8.0, 4.3), constrained_layout=True)
    for axis, matrix, labels, title in (
        (distance_axes[0], fine["center_distances"][-1], FINE_CLASSES, "Fine, последняя эпоха"),
        (distance_axes[1], coarse["center_distances"][-1], COARSE_CLASSES, "Coarse, последняя эпоха"),
    ):
        image = axis.imshow(matrix, cmap="viridis")
        axis.set_title(title)
        axis.set_xticks(range(len(labels)), labels, rotation=55, ha="right")
        axis.set_yticks(range(len(labels)), labels)
        distance_fig.colorbar(image, ax=axis, label="Евклидово расстояние")
    paths["final_matrices"] = output / f"center_distance_matrices_seed{seed}.png"
    distance_fig.savefig(paths["final_matrices"], dpi=220, bbox_inches="tight")
    plt.close(distance_fig)

    summary_rows = []
    for regime, data, class_count in (("fine", fine, 10), ("coarse", coarse, 5)):
        diag = _geometry_diagnostics(data, class_count)
        epochs = data["epochs"]
        first_epoch = int(epochs[0])
        last_epoch = int(epochs[-1])
        starts = list(range(first_epoch, last_epoch + 1, window_size))
        for start in starts:
            end = min(start + window_size - 1, last_epoch)
            mask = (epochs >= start) & (epochs <= end)
            row = {"regime": regime, "epochs": f"{start}-{end}"}
            for name, values in diag.items():
                row[f"{name}_mean"] = float(np.mean(values[mask]))
                row[f"{name}_std"] = float(np.std(values[mask], ddof=1)) if np.count_nonzero(mask) > 1 else 0.0
            summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    paths["summary"] = output / f"late_epoch_geometry_summary_seed{seed}.csv"
    summary.to_csv(paths["summary"], index=False)

    fine_windows = summary[summary["regime"] == "fine"].reset_index(drop=True)
    if len(fine_windows) >= 2:
        previous = fine_windows.iloc[-2]
        final = fine_windows.iloc[-1]
        comparisons = []
        for name in fine_diag:
            previous_mean = float(previous[f"{name}_mean"])
            final_mean = float(final[f"{name}_mean"])
            comparisons.append({
                "metric": name,
                "previous_window": previous["epochs"],
                "final_window": final["epochs"],
                "previous_mean": previous_mean,
                "final_mean": final_mean,
                "change_percent": 100 * (final_mean - previous_mean) / max(abs(previous_mean), 1e-12),
            })
        paths["comparison"] = output / f"fine_late_window_comparison_seed{seed}.csv"
        pd.DataFrame(comparisons).to_csv(paths["comparison"], index=False)

    return paths
