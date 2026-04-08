"""Model construction."""

import torch.nn as nn
from torchvision import models


def build_model(pretrained: bool = True) -> nn.Module:
    """Return a ResNet-18 with a binary classification head.

    Parameters
    ----------
    pretrained:
        If *True*, load ImageNet weights (used during training).
        If *False*, skip the download (used during prediction when
        saved weights will be loaded separately).
    """
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model
