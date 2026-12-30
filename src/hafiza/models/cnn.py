"""A light 3D network that compares the left and the right hippocampus.

The box is cut in the middle and the right half is mirrored, so one small network can read
both sides. This doubles the examples it learns from. Shared 3D sinusoidal coordinates give
each token its anatomical position while keeping mirror invariance. A fused transformer block
then looks at both sides together, and the decision uses their average and their difference.
"""

from pathlib import Path

import torch
from torch import nn

from hafiza.models.layers import (
    AttentionPool,
    ConvBlock,
    TransformerBlock,
    sinusoidal_position_3d,
)

CHECKPOINT_METADATA_KEYS = frozenset(
    {"mean", "std", "age_mean", "age_std", "temperature", "bias", "tta"}
)


class HippocampusNet(nn.Module):
    """Return one logit per crop. Positive values mean Alzheimer's disease.

    Input is shaped (samples, 1, left-right, back-front, down-up) with an even left-right size.
    Mirroring it along left-right does not change the output.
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
        if not 0.0 <= drop_path < 1.0:
            raise ValueError(f"drop_path must be in [0, 1), got {drop_path}")
        total_blocks = sum(depths) + 1
        # Linearly increasing stochastic depth from the first ConvBlock to the transformer block.
        rates = (
            torch.linspace(0.0, drop_path, total_blocks).tolist()
            if total_blocks > 1
            else [drop_path]
        )
        block_index = 0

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
            for _ in range(depth):
                layers.append(ConvBlock(width, rates[block_index]))
                block_index += 1
        self.side = nn.Sequential(*layers)

        width = channels[-1]
        self.pos_scale = nn.Parameter(torch.tensor(0.1))
        self.both_sides = TransformerBlock(
            width, heads, drop_path=rates[block_index], attn_drop=drop_path
        )
        self.pool = AttentionPool(width)
        self.head = nn.Sequential(
            nn.LayerNorm(2 * width), nn.Dropout(dropout), nn.Linear(2 * width, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[2] % 2 != 0:
            raise ValueError(f"Left-right dimension must be even, got shape {tuple(x.shape)}")
        batch_size = x.shape[0]
        left, right = x.chunk(2, dim=2)
        sides = self.side(torch.cat((left, right.flip(2)), dim=0))
        grid_shape = (sides.shape[2], sides.shape[3], sides.shape[4])
        tokens = sides.flatten(2).transpose(1, 2)
        # Same anatomical 3D coordinates for both hemispheres keep mirror invariance intact.
        pos = sinusoidal_position_3d(grid_shape, tokens.shape[-1], tokens.device, tokens.dtype)
        tokens = tokens + self.pos_scale.to(tokens.dtype) * pos
        # Rearrange (2*B, N, C) -> (B, 2*N, C) with left tokens followed by right tokens.
        left_tokens, right_tokens = tokens.chunk(2, dim=0)
        tokens = self.both_sides(torch.cat((left_tokens, right_tokens), dim=1))
        # Pool both hemispheres in a single batched pass over (B, 2, N, C).
        left_pool, right_pool = self.pool(
            tokens.reshape(batch_size, 2, -1, tokens.shape[-1])
        ).unbind(dim=1)
        combined = torch.cat(((left_pool + right_pool) * 0.5, (left_pool - right_pool).abs()), 1)
        return self.head(combined).squeeze(1)


def count_parameters(model: nn.Module) -> int:
    """Count the trainable parameters."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def load_backbone(model: HippocampusNet, path: Path) -> None:
    """Load pretrained backbone weights into `model`, leaving the classification head fresh."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    backbone = {
        key: value
        for key, value in state.items()
        if key not in CHECKPOINT_METADATA_KEYS and not key.startswith("head.")
    }
    missing, unexpected = model.load_state_dict(backbone, strict=False)
    bad_missing = [key for key in missing if not key.startswith("head.")]
    if unexpected or bad_missing:
        raise ValueError(
            f"Incompatible pretrained checkpoint {path}: "
            f"missing={bad_missing[:5]}, unexpected={unexpected[:5]}"
        )
