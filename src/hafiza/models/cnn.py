"""A light 3D network that compares the left and the right hippocampus.

The box is cut in the middle and the right half is mirrored, so one small network can read
both sides. This doubles the examples it learns from. A transformer layer then looks at both
sides together, and the decision uses their average and their difference.
"""

import torch
from torch import nn

from hafiza.models.layers import AttentionPool, ConvBlock


class HippocampusNet(nn.Module):
    """Return one logit per crop. Positive values mean Alzheimer's disease.

    Input is shaped (samples, 1, left-right, back-front, down-up). Mirroring it does not
    change the output.
    """

    def __init__(
        self,
        channels: tuple[int, ...] = (32, 64, 128),
        depths: tuple[int, ...] = (1, 3, 1),
        heads: int = 4,
        drop_path: float = 0.1,
        dropout: float = 0.3,
    ):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv3d(1, channels[0] // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(channels[0] // 2, channels[0], kernel_size=3, stride=2, padding=1),
        ]
        for stage, (width, depth) in enumerate(zip(channels, depths, strict=True)):
            if stage > 0:
                previous = channels[stage - 1]
                layers += [
                    nn.GroupNorm(1, previous),
                    nn.Conv3d(previous, width, kernel_size=2, stride=2),
                ]
            layers += [ConvBlock(width, drop_path) for _ in range(depth)]
        self.side = nn.Sequential(*layers)
        width = channels[-1]
        self.both_sides = nn.TransformerEncoderLayer(
            width, heads, 2 * width, drop_path, "gelu", batch_first=True, norm_first=True
        )
        self.pool = AttentionPool(width)
        self.head = nn.Sequential(
            nn.LayerNorm(2 * width), nn.Dropout(dropout), nn.Linear(2 * width, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        left, right = x.chunk(2, dim=2)
        sides = self.side(torch.cat([left, right.flip(2)]))
        tokens = sides.flatten(2).transpose(1, 2)
        tokens = self.both_sides(torch.cat(tokens.chunk(2), dim=1))
        left, right = (self.pool(side) for side in tokens.chunk(2, dim=1))
        return self.head(torch.cat([(left + right) / 2, (left - right).abs()], dim=1)).squeeze(1)


def count_parameters(model: nn.Module) -> int:
    """Count the trainable parameters."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
