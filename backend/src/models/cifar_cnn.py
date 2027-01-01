"""
ResNet-9 for CIFAR-10 Federated Learning

Architecture used in FL research (DAWNBench-style ResNet-9):
  - Fast convergence (~20 rounds to >80% on non-IID)
  - Suitable for federated settings (not too deep, not too shallow)
  - ~6.6M parameters vs SimpleCNN's ~800K

Input:  [B, 3, 32, 32]
Output: [B, num_classes]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_bn(in_ch: int, out_ch: int, pool: bool = False):
    layers = [
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class ResNet9(nn.Module):
    """
    ResNet-9: fast, accurate CNN for CIFAR-10.

    Args:
        input_channels: 3 for RGB
        num_classes: 10 for CIFAR-10
    """

    def __init__(self, input_channels: int = 3, num_classes: int = 10):
        super().__init__()

        self.prep   = _conv_bn(input_channels, 64)           # 32×32
        self.layer1 = _conv_bn(64, 128, pool=True)           # 16×16
        self.res1   = nn.Sequential(_conv_bn(128, 128), _conv_bn(128, 128))

        self.layer2 = _conv_bn(128, 256, pool=True)          # 8×8
        self.layer3 = _conv_bn(256, 512, pool=True)          # 4×4
        self.res2   = nn.Sequential(_conv_bn(512, 512), _conv_bn(512, 512))

        self.pool    = nn.AdaptiveMaxPool2d(1)                # 1×1
        self.dropout = nn.Dropout(0.2)
        self.fc      = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.prep(x)
        x = self.layer1(x)
        x = x + self.res1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = x + self.res2(x)
        x = self.pool(x).view(x.size(0), -1)
        x = self.dropout(x)
        return self.fc(x)
