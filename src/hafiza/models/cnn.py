"""A small ConvNeXt-style 3D CNN."""

import torch
from torch import nn


class Block(nn.Module):
    """Depthwise convolution for shape, then two linear layers to mix the channels."""

    def __init__(self, channels: int, drop_path: float):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=5, padding=2, groups=channels),
            nn.GroupNorm(1, channels),
            nn.Conv3d(channels, 4 * channels, kernel_size=1),
            nn.GELU(),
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


class HippocampusNet(nn.Module):
    """Return one logit per crop. Positive values mean Alzheimer's disease."""

    def __init__(
        self,
        channels: tuple[int, ...] = (16, 32, 64, 96),
        depths: tuple[int, ...] = (0, 1, 2, 1),
        drop_path: float = 0.1,
        dropout: float = 0.3,
    ):
        super().__init__()
        # The full-size stage has no block, because it would triple the training time.
        layers: list[nn.Module] = [
            nn.Conv3d(1, channels[0], kernel_size=3, padding=1),
            nn.GELU(),
        ]
        for stage, (width, depth) in enumerate(zip(channels, depths, strict=True)):
            if stage > 0:
                previous = channels[stage - 1]
                layers += [
                    nn.GroupNorm(1, previous),
                    nn.Conv3d(previous, width, kernel_size=2, stride=2),
                ]
            layers += [Block(width, drop_path) for _ in range(depth)]
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.LayerNorm(channels[-1]),
            nn.Dropout(dropout),
            nn.Linear(channels[-1], 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x)).squeeze(1)


def count_parameters(model: nn.Module) -> int:
    """Count the trainable parameters."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
