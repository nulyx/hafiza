"""Building blocks of the network."""

import math

import torch
from torch import nn
from torch.nn import functional


def drop_path_mask(
    batch_size: int, rate: float, ndim: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Return a broadcastable keep mask scaled by 1 / (1 - rate) for stochastic depth."""
    shape = (batch_size, *(1,) * (ndim - 1))
    keep = torch.rand(shape, device=device, dtype=torch.float32) >= rate
    return keep.to(dtype) / (1.0 - rate)


def sinusoidal_position_3d(
    shape: tuple[int, int, int], channels: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Build parameter-free 3D sinusoidal coordinates for any (D, H, W) feature grid.

    Returns a tensor shaped (1, D * H * W, channels). Both hemispheres receive the same
    anatomical coordinate grid after mirroring the right half, preserving mirror invariance.
    """
    pairs = channels // 2
    axis_pairs = [pairs // 3 + (1 if axis < pairs % 3 else 0) for axis in range(3)]
    grids = torch.meshgrid(
        *[
            torch.zeros(1, device=device, dtype=torch.float32)
            if size == 1
            else torch.linspace(-1.0, 1.0, size, device=device, dtype=torch.float32)
            for size in shape
        ],
        indexing="ij",
    )
    parts: list[torch.Tensor] = []
    for coord, count in zip(grids, axis_pairs, strict=True):
        if count == 0:
            continue
        freqs = (
            torch.exp(
                torch.linspace(0.0, math.log(10.0), count, device=device, dtype=torch.float32)
            )
            * math.pi
        )
        angles = coord.reshape(-1, 1) * freqs[None, :]
        parts.extend((angles.sin(), angles.cos()))
    encoded = (
        torch.cat(parts, dim=1) if parts else torch.empty((math.prod(shape), 0), device=device)
    )
    if encoded.shape[1] < channels:
        pad = torch.zeros(
            (encoded.shape[0], channels - encoded.shape[1]), device=device, dtype=torch.float32
        )
        encoded = torch.cat((encoded, pad), dim=1)
    return encoded.unsqueeze(0).to(dtype)


class GlobalResponseNorm(nn.Module):
    """Let channels compete, so that each one learns something different (ConvNeXt V2)."""

    def __init__(self, channels: int):
        super().__init__()
        self.gain = nn.Parameter(torch.zeros(1, channels, 1, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute spatial L2 norm in float32 to avoid half-precision overflow, then collapse
        # the affine update to a single 5D multiply-add.
        strength = torch.linalg.vector_norm(x.float(), ord=2, dim=(2, 3, 4), keepdim=True)
        relative = (strength / strength.mean(dim=1, keepdim=True).add_(1e-6)).to(x.dtype)
        scale = self.gain.to(x.dtype) * relative + 1
        return x * scale + self.bias.to(x.dtype)


class ConvBlock(nn.Module):
    """ConvNeXt V2 block with LayerScale and stochastic depth."""

    def __init__(self, channels: int, drop_path: float, layer_scale: float = 0.1):
        super().__init__()
        if not 0.0 <= drop_path < 1.0:
            raise ValueError(f"drop_path must be in [0, 1), got {drop_path}")
        self.layers = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=5, padding=2, groups=channels),
            nn.GroupNorm(1, channels),
            nn.Conv3d(channels, 4 * channels, kernel_size=1),
            nn.GELU(),
            GlobalResponseNorm(4 * channels),
            nn.Conv3d(4 * channels, channels, kernel_size=1),
        )
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1, 1), layer_scale))
        self.drop_path = drop_path

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        change = self.layers(x).to(x.dtype)
        scale = self.gamma.to(x.dtype)
        if self.training and self.drop_path > 0:
            # Combine LayerScale and DropPath on the tiny (B, C, 1, 1, 1) tensor first.
            scale = scale * drop_path_mask(len(x), self.drop_path, x.ndim, x.device, x.dtype)
        return torch.addcmul(x, change, scale)


class TransformerBlock(nn.Module):
    """Pre-norm self-attention block with fused QKV, QK-Norm, SDPA, SwiGLU and LayerScale."""

    def __init__(
        self,
        width: int,
        heads: int,
        mlp_ratio: float = 2.0,
        drop_path: float = 0.1,
        attn_drop: float = 0.0,
        layer_scale: float = 0.1,
    ):
        super().__init__()
        if width % heads != 0:
            raise ValueError(f"width ({width}) must be divisible by heads ({heads})")
        if not 0.0 <= drop_path < 1.0:
            raise ValueError(f"drop_path must be in [0, 1), got {drop_path}")
        self.heads = heads
        self.head_dim = width // heads
        self.attn_drop = attn_drop
        self.drop_path = drop_path

        self.norm1 = nn.LayerNorm(width)
        # One fused projection for Q, K and V instead of three separate linear layers.
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.out_proj = nn.Linear(width, width)
        self.gamma_attn = nn.Parameter(torch.full((width,), layer_scale))

        # SwiGLU hidden size chosen so parameter count stays close to a 2x GELU MLP.
        hidden = max(8, int(round(mlp_ratio * width * 2 / 3 / 8)) * 8)
        self.norm2 = nn.LayerNorm(width)
        # One fused projection for the SwiGLU gate and value branches.
        self.mlp_in = nn.Linear(width, 2 * hidden, bias=False)
        self.mlp_out = nn.Linear(hidden, width)
        self.gamma_mlp = nn.Parameter(torch.full((width,), layer_scale))

    def _attention(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, width = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)
        out = functional.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop if self.training else 0.0
        )
        return self.out_proj(out.transpose(1, 2).reshape(batch, tokens, width))

    def _mlp(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.mlp_in(x).chunk(2, dim=-1)
        return self.mlp_out(functional.silu(gate) * up)

    def _residual(self, x: torch.Tensor, update: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        scale = gamma.to(x.dtype)
        if self.training and self.drop_path > 0:
            scale = scale * drop_path_mask(len(x), self.drop_path, x.ndim, x.device, x.dtype)
        return torch.addcmul(x, update.to(x.dtype), scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._residual(x, self._attention(self.norm1(x)), self.gamma_attn)
        return self._residual(x, self._mlp(self.norm2(x)), self.gamma_mlp)


class AttentionPool(nn.Module):
    """Average positions along dim=-2, giving more weight to those the network finds important."""

    def __init__(self, channels: int):
        super().__init__()
        self.score = nn.Linear(channels, 1)
        # Equal weights at the start, which is a plain average.
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return (tokens * self.score(tokens).softmax(dim=-2)).sum(dim=-2)
