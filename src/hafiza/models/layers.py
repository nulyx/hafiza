"""Building blocks of the network."""

import torch
from torch import nn


class GlobalResponseNorm(nn.Module):
    """Let channels compete, so that each one learns something different (ConvNeXt V2)."""

    def __init__(self, channels: int):
        super().__init__()
        self.gain = nn.Parameter(torch.zeros(1, channels, 1, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Half precision would overflow in the sum of squares.
        strength = x.float().square().sum(dim=(2, 3, 4), keepdim=True).add(1e-6).sqrt()
        relative = (strength / strength.mean(dim=1, keepdim=True)).to(x.dtype)
        return x + self.gain * (x * relative) + self.bias


class ConvBlock(nn.Module):
    """ConvNeXt V2 block: look at the neighbourhood, then mix the channels."""

    def __init__(self, channels: int, drop_path: float):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=5, padding=2, groups=channels),
            nn.GroupNorm(1, channels),
            nn.Conv3d(channels, 4 * channels, kernel_size=1),
            nn.GELU(),
            GlobalResponseNorm(4 * channels),
            nn.Conv3d(4 * channels, channels, kernel_size=1),
        )
        self.drop_path = drop_path

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        change = self.layers(x)
        if self.training and self.drop_path > 0:
            # Skip the whole block for some samples, which works against memorizing.
            keep = torch.rand(len(x), 1, 1, 1, 1, device=x.device) >= self.drop_path
            change = change * keep / (1 - self.drop_path)
        return x + change


class AttentionPool(nn.Module):
    """Average the positions, giving more weight to those the network finds important."""

    def __init__(self, channels: int):
        super().__init__()
        self.score = nn.Linear(channels, 1)
        # Equal weights at the start, which is a plain average.
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return (tokens * self.score(tokens).softmax(dim=1)).sum(dim=1)
