"""The Airbench CNN and the separate tall/wide layer ablation network.

Airbench layers, Dirac initialization and whitening are adapted from
``../cifar10-airbench/airbench94_muon.py``. Constructors stay in FP32.
"""

import torch
from torch import nn
import torch.nn.functional as F


class BatchNorm(nn.BatchNorm2d):
    def __init__(self, channels):
        super().__init__(channels, momentum=0.4, eps=1e-12)
        self.weight.requires_grad_(False)


class Conv(nn.Conv2d):
    def __init__(self, channels_in, channels_out):
        super().__init__(channels_in, channels_out, 3, padding="same", bias=False)

    def reset_parameters(self):
        super().reset_parameters()
        # Match the source slice: the remaining output filters keep random init.
        with torch.no_grad():
            nn.init.dirac_(self.weight[:self.weight.size(1)])


class ConvGroup(nn.Module):
    def __init__(self, channels_in, channels_out):
        super().__init__()
        self.conv1 = Conv(channels_in, channels_out)
        self.pool = nn.MaxPool2d(2)
        self.norm1 = BatchNorm(channels_out)
        self.conv2 = Conv(channels_out, channels_out)
        self.norm2 = BatchNorm(channels_out)
        self.activ = nn.GELU()

    def forward(self, x):
        x = self.activ(self.norm1(self.pool(self.conv1(x))))
        return self.activ(self.norm2(self.conv2(x)))


class CifarNet(nn.Module):
    target_names = tuple(f"layers.{block}.conv{conv}.weight"
                         for block in (1, 2, 3) for conv in (1, 2))

    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, padding=0, bias=True)
        self.whiten.weight.requires_grad_(False)
        self.layers = nn.Sequential(
            nn.GELU(), ConvGroup(24, 64), ConvGroup(64, 256),
            ConvGroup(256, 256), nn.MaxPool2d(3),
        )
        self.head = nn.Linear(256, 10, bias=False)
        self.float()
        self.reset()

    @torch.no_grad()
    def reset(self):
        for module in self.modules():
            if type(module) in (nn.Conv2d, Conv, BatchNorm, nn.Linear):
                module.reset_parameters()
        self.head.weight.mul_(1 / self.head.weight.std())

    @torch.no_grad()
    def init_whiten(self, train_images, eps=5e-4):
        """Use normalized, unaugmented images from the saved training-only subset."""
        channels, (height, width) = train_images.shape[1], self.whiten.weight.shape[2:]
        patches = train_images.unfold(2, height, 1).unfold(3, width, 1)
        patches = patches.transpose(1, 3).reshape(-1, channels, height, width).float()
        flat = patches.reshape(len(patches), -1)
        # This is the source uncentered second moment, not a centered covariance.
        second_moment = (flat.T @ flat) / len(flat)
        eigenvalues, eigenvectors = torch.linalg.eigh(second_moment, UPLO="U")
        filters = eigenvectors.T.reshape(-1, channels, height, width)
        filters = filters / torch.sqrt(eigenvalues.view(-1, 1, 1, 1) + eps)
        self.whiten.weight.copy_(torch.cat((filters, -filters)))

    def target_named_parameters(self):
        parameters = dict(self.named_parameters())
        return [(name, parameters[name]) for name in self.target_names]

    def forward(self, x, whiten_bias_grad=True):
        bias = self.whiten.bias if whiten_bias_grad else self.whiten.bias.detach()
        x = F.conv2d(x, self.whiten.weight, bias)
        x = self.layers(x).flatten(1)
        return self.head(x) / 256


class ShapeCNN(nn.Module):
    """Experiment 4: A is 256×64, B is 64×256; only these are target layers."""

    target_names = ("A.weight", "B.weight")

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.GELU(), nn.AvgPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.GELU(), nn.AvgPool2d(2),
        )
        self.A = nn.Conv2d(64, 256, 1, bias=False)
        self.B = nn.Conv2d(256, 64, 1, bias=False)
        self.norm = nn.BatchNorm2d(64)
        self.head = nn.Linear(64, 10)
        self.float()
        self.reset()

    @torch.no_grad()
    def reset(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, (nn.BatchNorm2d, nn.Linear)):
                module.reset_parameters()

    def target_named_parameters(self):
        return [("A.weight", self.A.weight), ("B.weight", self.B.weight)]

    def forward(self, x, whiten_bias_grad=True):
        x = self.stem(x)
        x = x + self.B(F.gelu(self.A(x)))
        x = F.gelu(self.norm(x)).mean(dim=(2, 3))
        return self.head(x)
