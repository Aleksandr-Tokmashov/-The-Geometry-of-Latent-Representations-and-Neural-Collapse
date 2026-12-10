"""Команды подготовки данных и запуска экспериментов."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset

from .config import ExperimentConfig
from .data import make_dataset, make_loader, make_subset_loader
from .metrics import class_geometry, collect_embeddings
from .model import CIFARResNet18, freeze_model
from .train import run_epoch, seed_everything


def _device(value: str) -> torch.device:
    return torch.device("cuda" if value == "auto" and torch.cuda.is_available()
                        else "cpu" if value == "auto" else value)


def _config(path: str) -> ExperimentConfig:
    return ExperimentConfig.from_yaml(path)


def env_command(_args: argparse.Namespace) -> None:
    print(json.dumps({"python": __import__("sys").version,
                      "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
                      "cuda_version": torch.version.cuda,
                      "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}, indent=2))


def prepare_command(args: argparse.Namespace) -> None:
    config = _config(args.config)
    for split in ("train", "test"):
        ds = make_dataset(config.data_root, split, config.class_pairs, "fine", download=True, augment=False)
        if split == "train":
            fig, axes = plt.subplots(2, 4, figsize=(10, 5), constrained_layout=True)
            mean = torch.tensor((0.4914, 0.4822, 0.4465))[:, None, None]
            std = torch.tensor((0.2470, 0.2435, 0.2616))[:, None, None]
            for index, ax in enumerate(axes.flat):
                image, label, original = ds[index]
                shown = image * std + mean
                ax.imshow(shown.permute(1, 2, 0).clamp(0, 1))
                ax.set_title(f"{ds.base.classes[label]} / y={original}", fontsize=9)
                ax.axis("off")
            out = config.artifacts_root / "results" / "dataset_preview.png"
            out.parent.mkdir(parents=True, exist_ok=True); fig.savefig(out, bbox_inches="tight"); plt.close(fig)
        print(f"{split}: {len(ds)} examples; classes={len(ds.base.classes)}")
    print(f"Saved preview: {config.artifacts_root / 'results' / 'dataset_preview.png'}")


def smoke_command(args: argparse.Namespace) -> None:
    config = _config(args.config); seed_everything(config.seed); device = _device(config.device)
    if args.synthetic:
        train_ds = TensorDataset(torch.randn(config.smoke_train_samples, 3, 32, 32),
                                 torch.randint(0, 10, (config.smoke_train_samples,)),
                                 torch.randint(0, 10, (config.smoke_train_samples,)))
        test_ds = TensorDataset(torch.randn(config.smoke_eval_samples, 3, 32, 32),
                                torch.randint(0, 10, (config.smoke_eval_samples,)),
                                torch.randint(0, 10, (config.smoke_eval_samples,)))
    else:
        train_ds = make_dataset(config.data_root, "train", config.class_pairs, "fine", download=True)
        test_ds = make_dataset(config.data_root, "test", config.class_pairs, "fine", download=True)
    train_loader = make_subset_loader(train_ds, config.smoke_train_samples, config.smoke_batch_size, True, config.seed)
    test_loader = make_subset_loader(test_ds, config.smoke_eval_samples, config.smoke_batch_size, False, config.seed)
    model = CIFARResNet18(num_classes=10).to(device)
    batch = next(iter(train_loader)); features = model.forward_features(batch[0].to(device))
    assert features.shape == (len(batch[0]), model.embedding_dim)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    print("one optimization step:", run_epoch(model, make_subset_loader(train_ds, config.smoke_batch_size, config.smoke_batch_size, True, config.seed), nn.CrossEntropyLoss(), device, optimizer))
    frozen = freeze_model(model)
    eval_metrics = run_epoch(frozen, test_loader, nn.CrossEntropyLoss(), device)
    z = np.random.default_rng(config.seed).normal(size=(20, 512)); y = np.repeat(np.arange(2), 10)
    geometry = class_geometry(z, y, 2)
    print(json.dumps({"device": str(device), "feature_shape": list(features.shape),
                      "eval_on_smoke_subset": eval_metrics,
                      "geometry_shapes": {key: list(val.shape) for key, val in geometry.items()}}, indent=2))


def train_command(args: argparse.Namespace) -> None:
    config = _config(args.config); seed_everything(config.seed); device = _device(config.device)
    regime = args.experiment
    train_ds = make_dataset(config.data_root, "train", config.class_pairs, regime, download=True)
    train_eval_ds = make_dataset(config.data_root, "train", config.class_pairs, regime, download=True, augment=False)
    test_ds = make_dataset(config.data_root, "test", config.class_pairs, regime, download=True)
    use_pin_memory = config.pin_memory and device.type == "cuda"
    train_loader = make_subset_loader(train_ds, args.limit, config.batch_size, True, config.seed) if args.limit else make_loader(train_ds, config.batch_size, config.num_workers, use_pin_memory, True, config.seed)
    train_eval_loader = make_subset_loader(train_eval_ds, args.limit, config.batch_size, False, config.seed) if args.limit else make_loader(train_eval_ds, config.batch_size, config.num_workers, use_pin_memory, False, config.seed)
    test_loader = make_subset_loader(test_ds, args.limit, config.batch_size, False, config.seed) if args.limit else make_loader(test_ds, config.batch_size, config.num_workers, use_pin_memory, False, config.seed)
    model = CIFARResNet18(10 if regime == "fine" else 5).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=config.learning_rate, momentum=config.momentum, weight_decay=config.weight_decay)
    criterion = nn.CrossEntropyLoss()
    epochs = args.epochs or config.epochs
    root = config.artifacts_root
    run_name = f"{regime}_limit{args.limit}" if args.limit else regime
    history = root / "history" / f"{run_name}.csv"
    checkpoint = root / "checkpoints" / run_name / "latest.pt"
    start_epoch = 1
    if checkpoint.exists() and not args.resume:
        raise FileExistsError(f"{checkpoint} already exists; pass --resume or choose another artifacts_root")
    if args.resume and checkpoint.exists():
        # Состояния генераторов случайных чисел должны оставаться на CPU.
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state["epoch"]) + 1
        torch.set_rng_state(state["torch_rng_state"])
        np.random.set_state(state["numpy_rng_state"])
        __import__("random").setstate(state["python_rng_state"])
        if torch.cuda.is_available() and state.get("cuda_rng_state_all") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng_state_all"])
        if state.get("data_loader_generator_state") is not None:
            train_loader.generator.set_state(state["data_loader_generator_state"])
    for epoch in range(start_epoch, start_epoch + epochs):
        train_stats = run_epoch(model, train_loader, criterion, device, optimizer)
        test_stats = run_epoch(model, test_loader, criterion, device)
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in train_stats.items()}, **{f"test_{k}": v for k, v in test_stats.items()}}
        from .train import append_history, save_checkpoint, save_epoch_geometry
        z, labels, _original = collect_embeddings(model, train_eval_loader, device)
        geometry = class_geometry(z, labels, 10 if regime == "fine" else 5)
        save_epoch_geometry(root / "metrics" / f"{run_name}_geometry.npz", geometry, epoch)
        row["train_mean_within_class_radius"] = float(np.nanmean(geometry["within_class_mean_squared_radius"]))
        distances = geometry["center_distances"][np.triu_indices(10 if regime == "fine" else 5, k=1)]
        row["mean_center_distance"] = float(np.nanmean(distances))
        append_history(history, row)
        save_checkpoint(checkpoint, model, optimizer, epoch,
                        {"regime": regime, "seed": config.seed},
                        train_loader.generator.get_state())
        print(json.dumps(row), flush=True)


def cluster_command(args: argparse.Namespace) -> None:
    config = _config(args.config); device = _device(config.device)
    checkpoint_path = config.artifacts_root / "checkpoints" / args.checkpoint
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = freeze_model(CIFARResNet18(5).to(device)); model.load_state_dict(state["model"])
    train_ds = make_dataset(config.data_root, "train", config.class_pairs, "coarse", download=True, augment=False)
    test_ds = make_dataset(config.data_root, "test", config.class_pairs, "coarse", download=True, augment=False)
    if args.limit:
        train_loader = make_subset_loader(train_ds, args.limit, config.batch_size, False, config.seed)
        test_loader = make_subset_loader(test_ds, args.limit, config.batch_size, False, config.seed)
    else:
        use_pin_memory = config.pin_memory and device.type == "cuda"
        train_loader = make_loader(train_ds, config.batch_size, config.num_workers, use_pin_memory, False, config.seed)
        test_loader = make_loader(test_ds, config.batch_size, config.num_workers, use_pin_memory, False, config.seed)
    train_z, train_group, train_original = collect_embeddings(model, train_loader, device)
    test_z, test_group, test_original = collect_embeddings(model, test_loader, device)
    suffix = f"_limit{args.limit}" if args.limit else ""
    embedding_dir = config.artifacts_root / "embeddings" / f"coarse_clustering{suffix}"
    embedding_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(embedding_dir / "frozen_embeddings.npz",
                        train_features=train_z, train_group=train_group,
                        train_original=train_original, test_features=test_z,
                        test_group=test_group, test_original=test_original)
    from .cluster import cluster_coarse_embeddings
    result = cluster_coarse_embeddings(train_z, train_group, train_original,
                                       test_z, test_group, test_original,
                                       embedding_dir, config.seed)
    print(json.dumps(result, indent=2))


def plot_command(args: argparse.Namespace) -> None:
    from .cluster import plot_history
    paths = [Path(p) for p in args.histories]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    plot_history(paths, output)
    print(f"Saved: {output}")


def compare_command(args: argparse.Namespace) -> None:
    from .cluster import compare_final_epochs
    result = compare_final_epochs(args.histories, args.output)
    print(result.to_string(index=False))
    print(f"Saved: {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="nc-research")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("env"); p.set_defaults(func=env_command)
    p = sub.add_parser("prepare-data"); p.add_argument("--config", default="configs/default.yaml"); p.set_defaults(func=prepare_command)
    p = sub.add_parser("smoke"); p.add_argument("--config", default="configs/default.yaml"); p.add_argument("--synthetic", action="store_true", help="Test model and metrics on random tensors without downloading CIFAR-10"); p.set_defaults(func=smoke_command)
    p = sub.add_parser("train"); p.add_argument("--config", default="configs/default.yaml"); p.add_argument("--experiment", choices=["fine", "coarse"], required=True); p.add_argument("--epochs", type=int); p.add_argument("--limit", type=int, help="Optional small subset for a quick trial"); p.add_argument("--resume", action="store_true", help="Continue from latest checkpoint"); p.set_defaults(func=train_command)
    p = sub.add_parser("cluster"); p.add_argument("--config", default="configs/default.yaml"); p.add_argument("--checkpoint", default="coarse/latest.pt", help="Path relative to artifacts/checkpoints/"); p.add_argument("--limit", type=int, help="Optional small train/test subsets for a quick pipeline check"); p.set_defaults(func=cluster_command)
    p = sub.add_parser("plot"); p.add_argument("histories", nargs="+", help="CSV paths generated by train"); p.add_argument("--output", default="artifacts/plots/training_curves.png"); p.set_defaults(func=plot_command)
    p = sub.add_parser("compare"); p.add_argument("histories", nargs="+", help="Experiment history CSVs"); p.add_argument("--output", default="artifacts/results/experiment_comparison.csv"); p.set_defaults(func=compare_command)
    args = parser.parse_args(); args.func(args)


if __name__ == "__main__":
    main()
