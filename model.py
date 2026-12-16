"""A small PyTorch residual CNN for 5 x 5 LiDAR neighbourhoods."""

import torch
from torch import nn


class ResidualCNN(nn.Module):
    """Predict an altitude correction from a two-channel 5 x 5 patch."""

    def __init__(self, width=32, hidden=16):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2, width, kernel_size=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width, kernel_size=3),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(width, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )
        # A zero-initialised head makes the initial prediction exactly IDW.
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, patches):
        if patches.ndim != 4 or patches.shape[1:] != (2, 5, 5):
            raise ValueError(
                "Expected patches with shape (batch, 2, 5, 5); "
                f"received {tuple(patches.shape)}."
            )
        features = self.features(patches)
        return self.head(features).squeeze(-1)
