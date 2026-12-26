"""Compute a heatmap of the places that support the answer (Grad-CAM family)."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from hafiza.models.cnn import HippocampusNet


def load_model(
    path: Path, device: torch.device | str = "cpu"
) -> tuple[HippocampusNet, float, float]:
    """Load a trained network with the mean and deviation of its training scans."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    mean, std = float(state.pop("mean")), float(state.pop("std"))
    model = HippocampusNet()
    model.load_state_dict(state)
    return model.to(device).eval(), mean, std


def explain(model: HippocampusNet, crop: torch.Tensor) -> tuple[float, np.ndarray]:
    """Return the logit of one normalized crop and a map in the shape of the crop.

    High values support the answer that the network gives, whichever answer that is. Features
    are multiplied with their gradients position by position (HiResCAM).
    """
    kept = []

    def keep(module: torch.nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        output.retain_grad()
        kept.append(output)

    handle = model.side.register_forward_hook(keep)
    try:
        logit = model(crop[None, None])[0]
        model.zero_grad(set_to_none=True)
        (logit if logit >= 0 else -logit).backward()
    finally:
        handle.remove()
    left, right = (kept[0].grad * kept[0]).detach().sum(dim=1)
    # The network reads the right half mirrored, so it is turned back here.
    heat = torch.cat([left, right.flip(0)]).clamp_min(0)
    heat = functional.interpolate(
        heat[None, None], size=crop.shape, mode="trilinear", align_corners=False
    )
    return logit.item(), heat[0, 0].cpu().numpy()


def explain_with_all(paths: Sequence[Path], crop: np.ndarray) -> tuple[float, np.ndarray]:
    """Load several models and explain the crop with all of them."""
    return explain_together([load_model(path) for path in paths], crop)


def explain_together(
    models: Sequence[tuple[HippocampusNet, float, float]], crop: np.ndarray
) -> tuple[float, np.ndarray]:
    """Average several models. Return the AD probability and a map between 0 and 1.

    Only models that agree with the common answer are part of the map.
    """
    results = []
    for model, mean, std in models:
        scan = (torch.from_numpy(crop.astype(np.float32)) - mean) / std
        results.append(explain(model, scan.to(next(model.parameters()).device)))
    probability = float(np.mean([1 / (1 + np.exp(-logit)) for logit, _ in results]))
    maps = [heat for logit, heat in results if (logit >= 0) == (probability >= 0.5)]
    heat = np.mean(maps, axis=0)
    return probability, heat / max(float(heat.max()), 1e-12)
