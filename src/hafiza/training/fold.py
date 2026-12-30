"""Train the CNN on one cross-validation fold."""

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional

from hafiza.data.folds import split_scans
from hafiza.evaluation.metrics import person_weights
from hafiza.models.cnn import HippocampusNet, load_backbone
from hafiza.training.augment import augment
from hafiza.training.calibration import apply_calibration, fit_calibration


@dataclass(frozen=True)
class Config:
    epochs: int = 150
    warmup_epochs: int = 5
    # Stop when the validation loss has not improved for this many epochs.
    patience: int = 40
    batch_size: int = 16
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.01
    weight_decay: float = 0.05
    label_smoothing: float = 0.1
    ema_decay: float = 0.99
    mixup_alpha: float = 0.2
    mixup_prob: float = 0.5
    tta: bool = True
    calibrate: bool = True
    # Only used when fine-tuning from a pretrained backbone.
    backbone_lr_scale: float = 0.3
    freeze_epochs: int = 5
    voxel_mm: float = 1.5


@dataclass
class FoldResult:
    probability: np.ndarray
    external_probability: np.ndarray | None
    best_epoch: int
    history: list[dict[str, float]]
    state: dict[str, torch.Tensor]
    validation_logit: np.ndarray | None = None
    test_logit: np.ndarray | None = None
    external_logit: np.ndarray | None = None


def pick_one_scan_per_person(person_ids: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return shuffled row numbers with one random scan of every person."""
    order = rng.permutation(len(person_ids))
    _, first = np.unique(person_ids[order], return_index=True)
    return rng.permutation(order[first])


def parameter_groups(
    model: torch.nn.Module, weight_decay: float, backbone_lr_scale: float = 1.0
) -> list[dict]:
    """Apply weight decay only to multi-dimensional weights, and optionally scale backbone LR."""
    buckets: dict[tuple[bool, bool], list[torch.nn.Parameter]] = {
        (True, True): [],
        (True, False): [],
        (False, True): [],
        (False, False): [],
    }
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        is_backbone = not name.startswith("head.")
        use_decay = parameter.ndim >= 2
        buckets[is_backbone, use_decay].append(parameter)
    groups = []
    for (is_backbone, use_decay), params in buckets.items():
        if not params:
            continue
        groups.append(
            {
                "params": params,
                "weight_decay": weight_decay if use_decay else 0.0,
                "lr_scale": backbone_lr_scale if is_backbone else 1.0,
            }
        )
    return groups


def _set_backbone_trainable(model: torch.nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze all layers outside the classification head."""
    for name, parameter in model.named_parameters():
        if not name.startswith("head."):
            parameter.requires_grad_(trainable)


def chunked_std_mean(
    crops: torch.Tensor, indices: np.ndarray, chunk_size: int = 64
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scalar std and mean in float32 chunks to avoid full-dataset GPU memory spikes."""
    total_sum = torch.zeros((), dtype=torch.float64, device=crops.device)
    total_sq = torch.zeros((), dtype=torch.float64, device=crops.device)
    count = 0
    for start in range(0, len(indices), chunk_size):
        part = crops[indices[start : start + chunk_size]].float()
        total_sum += part.sum(dtype=torch.float64)
        total_sq += part.square().sum(dtype=torch.float64)
        count += part.numel()
    mean = total_sum / count
    var = (total_sq - count * mean * mean) / max(1, count - 1)
    return var.clamp_min(1e-12).sqrt().float(), mean.float()


def _shift_axis(crops: torch.Tensor, dim: int, shift: int) -> torch.Tensor:
    """Shift a 5D volume by +-1 voxel along back-front (dim=3) or down-up (dim=4) with border."""
    if crops.shape[dim] <= 1:
        return crops
    if shift == 1:
        pad = crops.narrow(dim, 0, 1)
        body = crops.narrow(dim, 0, crops.shape[dim] - 1)
        return torch.cat((pad, body), dim=dim)
    body = crops.narrow(dim, 1, crops.shape[dim] - 1)
    pad = crops.narrow(dim, crops.shape[dim] - 1, 1)
    return torch.cat((body, pad), dim=dim)


def _tta_views(crops: torch.Tensor) -> list[torch.Tensor]:
    """Return midline-safe 5-view shifted copies (original plus +-1 voxel along y and z)."""
    return [
        crops,
        _shift_axis(crops, 3, 1),
        _shift_axis(crops, 3, -1),
        _shift_axis(crops, 4, 1),
        _shift_axis(crops, 4, -1),
    ]


def predict(
    model: torch.nn.Module, crops: torch.Tensor, batch_size: int = 32, tta: bool = False
) -> torch.Tensor:
    """Return one logit per crop, optionally averaging midline-safe shifted views."""
    model.eval()
    views = _tta_views(crops) if tta else [crops]
    with torch.inference_mode(), torch.autocast(crops.device.type, enabled=crops.is_cuda):
        total: torch.Tensor | None = None
        for view in views:
            logits = torch.cat([model(part) for part in view.split(batch_size)]).float()
            total = logits if total is None else total + logits
    assert total is not None
    return total / len(views)


def _learning_rate_factor(
    step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float
) -> float:
    """Smooth step-level linear warmup followed by cosine decay down to min_lr_ratio."""
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, (step - warmup_steps) / decay_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def _class_pos_weight(train: pd.DataFrame, device: torch.device) -> torch.Tensor:
    """Compute person-weighted CN / AD ratio to counter training class imbalance."""
    weights = person_weights(train["person_id"])
    is_ad = (train["label"] == "AD").to_numpy()
    ad_weight = float(weights[is_ad].sum())
    cn_weight = float(weights[~is_ad].sum())
    if ad_weight <= 0 or cn_weight <= 0:
        return torch.tensor(1.0, dtype=torch.float32, device=device)
    ratio = min(4.0, max(0.25, cn_weight / ad_weight))
    return torch.tensor(ratio, dtype=torch.float32, device=device)


def _apply_mixup(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    alpha: float,
    prob: float,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Optionally blend pairs of crops and smoothed targets with Beta(alpha, alpha)."""
    if alpha <= 0 or len(inputs) < 2 or rng.random() >= prob:
        return inputs, targets
    lam = float(rng.beta(alpha, alpha))
    order = torch.as_tensor(rng.permutation(len(inputs)), device=inputs.device)
    mixed_inputs = inputs * lam + inputs[order] * (1.0 - lam)
    mixed_targets = targets * lam + targets[order] * (1.0 - lam)
    return mixed_inputs, mixed_targets


def train_fold(
    crops: torch.Tensor,
    scans: pd.DataFrame,
    test_fold: int,
    config: Config,
    seed: int = 0,
    external: torch.Tensor | None = None,
    on_epoch: Callable[[dict[str, float]], None] | None = None,
    pretrained: Path | None = None,
) -> FoldResult:
    """Train on three folds, choose the epoch on the validation fold, predict the test fold.

    `crops` is shaped (scans, 1, x, y, z), has the same order as `scans`, and is already on
    the device to train on. `external` crops are only predicted, never used for training or
    for choosing the epoch. If `pretrained` is given, its backbone weights are loaded and
    fine-tuned with a lower learning rate after an initial head-warmup freeze.
    """
    device = crops.device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    scans = scans.reset_index(drop=True)
    train, validation, test = split_scans(scans, test_fold)
    rows, validation_rows, test_rows = (
        part.index.to_numpy(copy=True) for part in (train, validation, test)
    )
    people = train["person_id"].to_numpy()
    target = torch.tensor((scans["label"] == "AD").to_numpy(), dtype=torch.float32, device=device)

    std, mean = chunked_std_mean(crops, rows)

    def normalize(part: torch.Tensor) -> torch.Tensor:
        return (part.float() - mean) / std

    def prepare(indices: np.ndarray) -> torch.Tensor:
        return normalize(crops[indices])

    validation_crops = prepare(validation_rows)
    validation_target = target[validation_rows]
    validation_weight_np = person_weights(validation["person_id"])
    validation_weight = torch.tensor(validation_weight_np, dtype=torch.float32, device=device)
    pos_weight = _class_pos_weight(train, device)

    model = HippocampusNet().to(device)
    if pretrained is not None:
        load_backbone(model, pretrained)
    average = copy.deepcopy(model).requires_grad_(False)
    lr_scale = config.backbone_lr_scale if pretrained is not None else 1.0
    optimizer = torch.optim.AdamW(
        parameter_groups(model, config.weight_decay, backbone_lr_scale=lr_scale),
        lr=config.learning_rate,
    )
    scaler = torch.amp.GradScaler(device.type, enabled=crops.is_cuda)

    steps_per_epoch = max(1, math.ceil(len(np.unique(people)) / config.batch_size))
    total_steps = config.epochs * steps_per_epoch
    warmup_steps = config.warmup_epochs * steps_per_epoch
    step = 0
    ema_step = 0

    best_loss, best_epoch, best_state = math.inf, -1, None
    history = []
    for epoch in range(config.epochs):
        if pretrained is not None and config.freeze_epochs > 0:
            _set_backbone_trainable(model, epoch >= config.freeze_epochs)
        model.train()
        losses = []
        picked = rows[pick_one_scan_per_person(people, rng)]
        for start in range(0, len(picked), config.batch_size):
            lr = config.learning_rate * _learning_rate_factor(
                step, total_steps, warmup_steps, config.min_lr_ratio
            )
            for group in optimizer.param_groups:
                group["lr"] = lr * group.get("lr_scale", 1.0)
            step += 1

            batch = picked[start : start + config.batch_size]
            smooth = target[batch] * (1 - config.label_smoothing) + config.label_smoothing / 2
            inputs = augment(prepare(batch), config.voxel_mm)
            inputs, smooth = _apply_mixup(
                inputs, smooth, config.mixup_alpha, config.mixup_prob, rng
            )
            with torch.autocast(device.type, enabled=crops.is_cuda):
                logits = model(inputs)
            loss = functional.binary_cross_entropy_with_logits(
                logits.float(), smooth, pos_weight=pos_weight
            )
            optimizer.zero_grad(set_to_none=True)
            scale_before = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            # Only advance EMA when the optimizer step was not skipped by AMP overflow.
            if not crops.is_cuda or scaler.get_scale() >= scale_before:
                ema_step += 1
                decay = min(config.ema_decay, (1.0 + ema_step) / (10.0 + ema_step))
                with torch.no_grad():
                    for slow, fast in zip(average.parameters(), model.parameters(), strict=True):
                        slow.lerp_(fast, 1.0 - decay)
            losses.append(loss.detach())

        logits = predict(average, validation_crops)
        validation_loss = (
            functional.binary_cross_entropy_with_logits(
                logits, validation_target, weight=validation_weight, reduction="sum"
            )
            / validation_weight.sum()
        )
        val_loss = validation_loss.item()
        history.append(
            {
                "epoch": epoch,
                "train_loss": torch.stack(losses).mean().item(),
                "validation_loss": val_loss,
            }
        )
        if on_epoch is not None:
            on_epoch(history[-1])
        if math.isfinite(val_loss) and val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(average.state_dict())
        elif best_epoch >= 0 and epoch - best_epoch >= config.patience:
            break

    if best_state is None:
        raise RuntimeError("Validation loss was never finite")
    average.load_state_dict(best_state)

    raw_val_logits = predict(average, validation_crops, tta=config.tta)
    temperature, bias = 1.0, 0.0
    if config.calibrate:
        temperature, bias = fit_calibration(
            raw_val_logits.cpu().numpy(),
            validation_target.cpu().numpy(),
            validation_weight_np,
        )
    validation_logit = apply_calibration(raw_val_logits, temperature, bias).cpu().numpy()

    test_logits = apply_calibration(
        predict(average, prepare(test_rows), tta=config.tta), temperature, bias
    )
    probability = test_logits.sigmoid().cpu().numpy()
    test_logit = test_logits.cpu().numpy()

    external_probability, external_logit = None, None
    if external is not None:
        ext_logits = apply_calibration(
            predict(average, normalize(external), tta=config.tta), temperature, bias
        )
        external_probability = ext_logits.sigmoid().cpu().numpy()
        external_logit = ext_logits.cpu().numpy()
    state = {name: value.cpu() for name, value in best_state.items()}
    return FoldResult(
        probability,
        external_probability,
        best_epoch,
        history,
        state
        | {
            "mean": mean.cpu(),
            "std": std.cpu(),
            "temperature": torch.tensor(temperature, dtype=torch.float32),
            "bias": torch.tensor(bias, dtype=torch.float32),
            "tta": torch.tensor(config.tta, dtype=torch.bool),
        },
        validation_logit=validation_logit,
        test_logit=test_logit,
        external_logit=external_logit,
    )
