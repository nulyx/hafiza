"""Compute a heatmap of the places that support the answer (Grad-CAM family)."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from torch.nn import functional

from hafiza.models.cnn import HippocampusNet


@dataclass(frozen=True)
class LoadedModel:
    """A trained model together with its normalization and optional calibration parameters."""

    model: HippocampusNet
    mean: float
    std: float
    temperature: float = 1.0
    bias: float = 0.0
    tta: bool = False


def load_model(path: Path, device: torch.device | str = "cpu") -> LoadedModel:
    """Load a trained network with the mean, deviation and calibration of its training fold."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    mean, std = float(state.pop("mean")), float(state.pop("std"))
    temperature = float(state.pop("temperature", 1.0))
    bias = float(state.pop("bias", 0.0))
    tta = bool(state.pop("tta", False))
    model = HippocampusNet()
    model.load_state_dict(state)
    return LoadedModel(model.to(device).eval(), mean, std, temperature, bias, tta)


def explain(
    model: HippocampusNet, crop: torch.Tensor, temperature: float = 1.0, bias: float = 0.0
) -> tuple[float, np.ndarray]:
    """Return the calibrated logit of one normalized crop and a map in the shape of the crop.

    High values support the answer that the network gives, whichever answer that is. Features
    are multiplied with their gradients position by position (HiResCAM).
    """
    kept: list[torch.Tensor] = []

    def keep(module: torch.nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        output.retain_grad()
        kept.append(output)

    handle = model.side.register_forward_hook(keep)
    try:
        logit = model(crop[None, None])[0] / temperature + bias
        model.zero_grad(set_to_none=True)
        (logit if logit >= 0 else -logit).backward()
        left, right = (kept[0].grad * kept[0]).detach().sum(dim=1)
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
    # The network reads the right half mirrored, so it is turned back here.
    heat = torch.cat([left, right.flip(0)]).clamp_min(0)
    heat = functional.interpolate(
        heat[None, None], size=crop.shape, mode="trilinear", align_corners=False
    )
    return logit.item(), heat[0, 0].cpu().numpy()


def explain_with_all(paths: Sequence[Path], crop: np.ndarray) -> tuple[float, np.ndarray]:
    """Load several models and explain the crop with all of them."""
    return explain_together([load_model(path) for path in paths], crop)


def explain_together(models: Sequence[LoadedModel], crop: np.ndarray) -> tuple[float, np.ndarray]:
    """Average several models. Return the AD probability and a map between 0 and 1.

    Only models that agree with the common answer are part of the map.
    """
    if not models:
        raise ValueError("At least one model is required to explain a scan")
    results = []
    for loaded in models:
        scan = (torch.from_numpy(crop.astype(np.float32)) - loaded.mean) / loaded.std
        device = next(loaded.model.parameters()).device
        results.append(explain(loaded.model, scan.to(device), loaded.temperature, loaded.bias))
    probability = float(np.mean([float(expit(logit)) for logit, _ in results]))
    maps = [heat for logit, heat in results if (logit >= 0) == (probability >= 0.5)]
    # Guard against floating-point ties near logit=0 where expit(logit) rounds to 0.5.
    if not maps:
        maps = [heat for _, heat in results]
    heat = np.mean(maps, axis=0)
    return probability, heat / max(float(heat.max()), 1e-12)
