"""Восстанавливает или загружает CIFAR-10 и сохраняет его копию в Google Drive."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from nc_research.config import ExperimentConfig
from nc_research.data import make_dataset


def has_cifar10(root: Path) -> bool:
    data = root / "cifar-10-batches-py"
    return (data / "data_batch_1").exists() and (data / "test_batch").exists()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/colab_seed123.yaml")
    parser.add_argument("--drive-data", default="/content/drive/MyDrive/nc-research-cifar10")
    args = parser.parse_args()

    config = ExperimentConfig.from_yaml(args.config)
    local_root = config.data_root
    drive_root = Path(args.drive_data)

    if has_cifar10(drive_root):
        local_root.mkdir(parents=True, exist_ok=True)
        shutil.copytree(drive_root, local_root, dirs_exist_ok=True)
        print(f"CIFAR-10 скопирован с Drive в {local_root}")
    elif has_cifar10(local_root):
        drive_root.mkdir(parents=True, exist_ok=True)
        shutil.copytree(local_root, drive_root, dirs_exist_ok=True)
        print(f"Сохранённая копия CIFAR-10 перенесена в {drive_root}")
    else:
        print("Кэш не найден; CIFAR-10 будет загружен средствами torchvision")

    for split in ("train", "test"):
        dataset = make_dataset(local_root, split, config.class_pairs, "fine", download=True, augment=False)
        print(f"{split}: {len(dataset)} изображений")

    if not has_cifar10(drive_root):
        drive_root.mkdir(parents=True, exist_ok=True)
        shutil.copytree(local_root, drive_root, dirs_exist_ok=True)
        print(f"Копия CIFAR-10 сохранена на Drive: {drive_root}")


if __name__ == "__main__":
    main()
