"""Train the CNN on one cross-validation fold."""

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.nn import functional

from hafiza.data.folds import split_scans
from hafiza.evaluation.metrics import person_weights
from hafiza.models.cnn import HippocampusNet
from hafiza.training.augment import augment


@dataclass(frozen=True)
class Config:
    epochs: int = 150
    warmup_epochs: int = 5
    # Stop when the validation loss has not improved for this many epochs.
    patience: int = 40
    batch_size: int = 16
    learning_rate: float = 3e-4
    weight_decay: float = 0.05
    label_smoothing: float = 0.1
    ema_decay: float = 0.99
    voxel_mm: float = 1.5


@dataclass
class FoldResult:
    probability: np.ndarray
    external_probability: np.ndarray | None
    best_epoch: int
    history: list[dict[str, float]]
    state: dict[str, torch.Tensor]


def pick_one_scan_per_person(person_ids: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return shuffled row numbers with one random scan of every person."""
    order = rng.permutation(len(person_ids))
    _, first = np.unique(person_ids[order], return_index=True)
    return rng.permutation(order[first])


def predict(model: torch.nn.Module, crops: torch.Tensor, batch_size: int = 32) -> torch.Tensor:
    """Return one logit per crop."""
    model.eval()
    with torch.inference_mode(), torch.autocast(crops.device.type, enabled=crops.is_cuda):
        parts = [model(part) for part in crops.split(batch_size)]
    return torch.cat(parts).float()


def _learning_rate_factor(epoch: int, config: Config) -> float:
    if epoch < config.warmup_epochs:
        return (epoch + 1) / config.warmup_epochs
    done = (epoch - config.warmup_epochs) / max(1, config.epochs - config.warmup_epochs)
    return 0.5 * (1 + math.cos(math.pi * done))


def train_fold(
    crops: torch.Tensor,
    scans: pd.DataFrame,
    test_fold: int,
    config: Config,
    seed: int = 0,
    external: torch.Tensor | None = None,
    on_epoch: Callable[[dict[str, float]], None] | None = None,
) -> FoldResult:
    """Train on three folds, choose the epoch on the validation fold, predict the test fold.

    `crops` is shaped (scans, 1, x, y, z), has the same order as `scans`, and is already on
    the device to train on. `external` crops are only predicted, never used for training or
    for choosing the epoch. `on_epoch` is called with the losses after every epoch.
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

    std, mean = torch.std_mean(crops[rows].float())

    def normalize(part: torch.Tensor) -> torch.Tensor:
        return (part.float() - mean) / std

    def prepare(indices: np.ndarray) -> torch.Tensor:
        return normalize(crops[indices])

    validation_crops = prepare(validation_rows)
    validation_target = target[validation_rows]
    validation_weight = torch.tensor(
        person_weights(validation["person_id"]), dtype=torch.float32, device=device
    )

    model = HippocampusNet().to(device)
    average = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scaler = torch.amp.GradScaler(device.type, enabled=crops.is_cuda)

    best_loss, best_epoch, best_state = math.inf, -1, None
    history = []
    for epoch in range(config.epochs):
        for group in optimizer.param_groups:
            group["lr"] = config.learning_rate * _learning_rate_factor(epoch, config)
        model.train()
        losses = []
        picked = rows[pick_one_scan_per_person(people, rng)]
        for start in range(0, len(picked), config.batch_size):
            batch = picked[start : start + config.batch_size]
            smooth = target[batch] * (1 - config.label_smoothing) + config.label_smoothing / 2
            inputs = augment(prepare(batch), config.voxel_mm)
            with torch.autocast(device.type, enabled=crops.is_cuda):
                logits = model(inputs)
            loss = functional.binary_cross_entropy_with_logits(logits.float(), smooth)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                for slow, fast in zip(average.parameters(), model.parameters(), strict=True):
                    slow.lerp_(fast, 1 - config.ema_decay)
            losses.append(loss.detach())

        logits = predict(average, validation_crops)
        validation_loss = (
            functional.binary_cross_entropy_with_logits(
                logits, validation_target, weight=validation_weight, reduction="sum"
            )
            / validation_weight.sum()
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": torch.stack(losses).mean().item(),
                "validation_loss": validation_loss.item(),
            }
        )
        if on_epoch is not None:
            on_epoch(history[-1])
        if history[-1]["validation_loss"] < best_loss:
            best_loss, best_epoch = history[-1]["validation_loss"], epoch
            best_state = copy.deepcopy(average.state_dict())
        elif epoch - best_epoch >= config.patience:
            break

    if best_state is None:
        raise RuntimeError("Validation loss was never finite")
    average.load_state_dict(best_state)
    probability = predict(average, prepare(test_rows)).sigmoid().cpu().numpy()
    external_probability = None
    if external is not None:
        external_probability = predict(average, normalize(external)).sigmoid().cpu().numpy()
    state = {name: value.cpu() for name, value in best_state.items()}
    return FoldResult(
        probability,
        external_probability,
        best_epoch,
        history,
        state | {"mean": mean.cpu(), "std": std.cpu()},
    )
