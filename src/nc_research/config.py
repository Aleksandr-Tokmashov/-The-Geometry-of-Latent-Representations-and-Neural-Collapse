"""Загрузка и проверка настроек эксперимента."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

CIFAR10_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int
    device: str
    data_root: Path
    artifacts_root: Path
    num_workers: int
    pin_memory: bool
    batch_size: int
    epochs: int
    learning_rate: float
    momentum: float
    weight_decay: float
    class_pairs: tuple[tuple[str, str], ...]
    smoke_batch_size: int
    smoke_train_samples: int
    smoke_eval_samples: int

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        smoke = raw.get("smoke", {})
        config = cls(
            seed=int(raw["seed"]), device=str(raw["device"]),
            data_root=Path(raw["data_root"]), artifacts_root=Path(raw["artifacts_root"]),
            num_workers=int(raw["num_workers"]), pin_memory=bool(raw["pin_memory"]),
            batch_size=int(raw["batch_size"]), epochs=int(raw["epochs"]),
            learning_rate=float(raw["learning_rate"]), momentum=float(raw["momentum"]),
            weight_decay=float(raw["weight_decay"]),
            class_pairs=tuple(tuple(pair) for pair in raw["class_pairs"]),
            smoke_batch_size=int(smoke.get("batch_size", 8)),
            smoke_train_samples=int(smoke.get("train_samples", 64)),
            smoke_eval_samples=int(smoke.get("eval_samples", 64)),
        )
        config.validate()
        return config

    def validate(self) -> None:
        names = set(CIFAR10_CLASSES)
        flattened = [name for pair in self.class_pairs for name in pair]
        if len(self.class_pairs) != 5 or any(len(pair) != 2 for pair in self.class_pairs):
            raise ValueError("class_pairs must define exactly five pairs of two classes")
        if len(set(flattened)) != 10 or set(flattened) != names:
            raise ValueError("class_pairs must cover each CIFAR-10 class exactly once")
        if self.batch_size < 1 or self.epochs < 1 or self.num_workers < 0:
            raise ValueError("batch_size/epochs must be positive and num_workers nonnegative")
