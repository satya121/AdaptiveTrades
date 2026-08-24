"""ResNet18 for CIFAR-10 (32x32 images)."""

import torch.nn as nn
from torchvision.models import resnet18


def build_resnet18(num_classes: int = 10) -> nn.Module:
    """Build ResNet18 adjusted for CIFAR-10."""
    model = resnet18(weights=None)

    # CIFAR images are 32x32, so use a smaller first conv and no early pooling
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model
