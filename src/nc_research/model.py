"""ResNet-18 для CIFAR-10 с единым 512-мерным скрытым представлением."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet, resnet18


class CIFARResNet18(nn.Module):
    """Скрытое представление — выход avgpool перед классификатором fc."""

    embedding_dim = 512

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        net: ResNet = resnet18(weights=None)
        net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        net.maxpool = nn.Identity()
        net.fc = nn.Linear(self.embedding_dim, num_classes)
        self.backbone = net

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        net = self.backbone
        x = net.conv1(images); x = net.bn1(x); x = net.relu(x)
        x = net.maxpool(x); x = net.layer1(x); x = net.layer2(x)
        x = net.layer3(x); x = net.layer4(x); x = net.avgpool(x)
        return torch.flatten(x, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.backbone.fc(self.forward_features(images))


def freeze_model(model: nn.Module) -> nn.Module:
    """Замораживает параметры и переводит модель в режим оценки."""
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def load_checkpoint(model: nn.Module, path: str | Path,
                    map_location: str | torch.device = "cpu") -> dict[str, object]:
    """Загружает сохранённые веса модели и возвращает состояние эксперимента."""
    state = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(state["model"])
    return state
