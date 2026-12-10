"""Загрузка CIFAR-10, преобразования изображений и укрупнение меток."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

SPLIT = Literal["train", "test"]
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


class CIFAR10WithOriginalLabels(Dataset[tuple[torch.Tensor, int, int]]):
    """Возвращает изображение, метку задачи и исходную метку CIFAR-10."""

    def __init__(self, base: datasets.CIFAR10, class_pairs: tuple[tuple[str, str], ...],
                 regime: Literal["fine", "coarse"]) -> None:
        self.base = base
        self.regime = regime
        self.class_to_coarse = {
            base.class_to_idx[name]: group
            for group, pair in enumerate(class_pairs) for name in pair
        }

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        image, original = self.base[index]
        original = int(original)
        target = original if self.regime == "fine" else self.class_to_coarse[original]
        return image, target, original


def build_transform(train: bool) -> transforms.Compose:
    ops: list[transforms.transforms.Transform] = []
    if train:
        ops.extend([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()])
    ops.extend([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    return transforms.Compose(ops)


def make_dataset(root: str | Path, split: SPLIT, class_pairs: tuple[tuple[str, str], ...],
                 regime: Literal["fine", "coarse"], download: bool = True,
                 augment: bool | None = None
                 ) -> CIFAR10WithOriginalLabels:
    if augment is None:
        augment = split == "train"
    base = datasets.CIFAR10(root=str(root), train=(split == "train"),
                            download=download, transform=build_transform(augment))
    return CIFAR10WithOriginalLabels(base, class_pairs, regime)


def make_loader(dataset: Dataset, batch_size: int, num_workers: int,
                pin_memory: bool, shuffle: bool, seed: int = 42) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=pin_memory,
                      generator=generator, persistent_workers=False)


def make_subset_loader(dataset: Dataset, count: int, batch_size: int,
                       shuffle: bool, seed: int = 42) -> DataLoader:
    count = min(count, len(dataset))
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:count]
    return make_loader(Subset(dataset, indices.tolist()), batch_size, 0, False, shuffle, seed)
