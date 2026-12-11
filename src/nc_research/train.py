"""Обучение, оценка и сохранение состояния модели."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def run_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module,
              device: torch.device, optimizer: torch.optim.Optimizer | None = None,
              show_progress: bool = True) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0; correct = 0; count = 0
    context = torch.enable_grad if training else torch.inference_mode
    description = "train" if training else "eval"
    with context():
        progress = tqdm(loader, desc=description, leave=False, dynamic_ncols=True,
                        disable=not show_progress)
        for images, target, _original in progress:
            images, target = images.to(device), target.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, target)
            if training:
                loss.backward()
                optimizer.step()
            batch = target.size(0)
            total_loss += float(loss.detach()) * batch
            correct += int((logits.argmax(dim=1) == target).sum())
            count += batch
            progress.set_postfix(loss=f"{total_loss / count:.3f}", accuracy=f"{correct / count:.3f}")
    return {"loss": total_loss / count, "accuracy": correct / count}


def save_checkpoint(path: str | Path, model: nn.Module, optimizer: torch.optim.Optimizer,
                    epoch: int, config: dict[str, Any],
                    data_loader_generator_state: torch.Tensor | None = None) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"epoch": epoch, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "config": config,
                "torch_rng_state": torch.get_rng_state(),
                "numpy_rng_state": np.random.get_state(),
                "python_rng_state": __import__("random").getstate(),
                "data_loader_generator_state": data_loader_generator_state,
                "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, path)


def append_history(path: str | Path, row: dict[str, Any]) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([row])
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def save_epoch_geometry(path: str | Path, geometry: dict[str, np.ndarray], epoch: int) -> None:
    """Добавляет геометрические метрики эпохи в архив NPZ."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {}
    if path.exists():
        with np.load(path, allow_pickle=False) as existing:
            payload = {key: existing[key] for key in existing.files}
    for key, value in geometry.items():
        prior = payload.get(key)
        payload[key] = value[None, ...] if prior is None else np.concatenate([prior, value[None, ...]], axis=0)
    prior_epochs = payload.get("epochs")
    payload["epochs"] = np.asarray([epoch]) if prior_epochs is None else np.append(prior_epochs, epoch)
    np.savez_compressed(path, **payload)
