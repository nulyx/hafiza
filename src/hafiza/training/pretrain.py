"""Pretrain HippocampusNet on healthy older-adult brain-age regression."""

import argparse
import copy
import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.nn import functional

from hafiza.data.pretrain import DEFAULT_PRETRAIN_OUTPUT
from hafiza.data.region import HIPPOCAMPUS, REGIONS, Region
from hafiza.evaluation.metrics import person_weights
from hafiza.models.cnn import HippocampusNet, count_parameters
from hafiza.training.augment import augment
from hafiza.training.fold import (
    _learning_rate_factor,
    chunked_std_mean,
    parameter_groups,
    pick_one_scan_per_person,
    predict,
)
from hafiza.training.progress import Progress

PRETRAIN_FILE = "model.pt"


@dataclass(frozen=True)
class PretrainConfig:
    epochs: int = 150
    warmup_epochs: int = 5
    patience: int = 30
    batch_size: int = 16
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.01
    weight_decay: float = 0.05
    ema_decay: float = 0.99
    val_fraction: float = 0.1
    voxel_mm: float = 1.5


def split_pretrain_people(
    scans: pd.DataFrame, val_fraction: float = 0.1, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Split scans by person_id into train and validation row indices."""
    people = scans.groupby("person_id", sort=False).agg(cohort=("cohort", "first"))
    n_people = len(people)
    if n_people < 2:
        raise ValueError("Pretraining requires at least 2 people")
    val_count = max(1, int(round(n_people * val_fraction)))
    cohorts = people["cohort"].astype(str)
    counts = cohorts.value_counts()
    can_stratify = (
        (counts >= 2).all() and val_count >= len(counts) and n_people - val_count >= len(counts)
    )
    if can_stratify:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_count, random_state=seed)
        train_idx, val_idx = next(splitter.split(people, cohorts))
        train_ids = set(people.index[train_idx])
    else:
        rng = np.random.default_rng(seed)
        order = rng.permutation(n_people)
        train_ids = set(people.index[order[val_count:]])
    is_train = scans["person_id"].isin(train_ids).to_numpy()
    rows = np.arange(len(scans))
    return rows[is_train], rows[~is_train]


def pretrain_arrays(
    crops: torch.Tensor,
    scans: pd.DataFrame,
    config: PretrainConfig,
    seed: int = 0,
    on_epoch: Callable[[dict[str, float]], None] | None = None,
) -> tuple[dict[str, torch.Tensor], dict, list[dict[str, float]]]:
    """Train HippocampusNet to predict age (years) and return best state, metrics and history."""
    device = crops.device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    scans = scans.reset_index(drop=True)
    train_rows, val_rows = split_pretrain_people(scans, config.val_fraction, seed)
    train_people = scans.iloc[train_rows]["person_id"].to_numpy()
    ages = torch.tensor(scans["age"].to_numpy(dtype=np.float32), device=device)

    age_mean = float(ages[train_rows].mean().item())
    age_std = max(float(ages[train_rows].std().item()), 1e-3)
    target = (ages - age_mean) / age_std

    std, mean = chunked_std_mean(crops, train_rows)

    def prepare(indices: np.ndarray) -> torch.Tensor:
        return (crops[indices].float() - mean) / std

    val_crops = prepare(val_rows)
    val_ages = ages[val_rows]
    val_weights = torch.tensor(
        person_weights(scans.iloc[val_rows]["person_id"]), dtype=torch.float32, device=device
    )

    model = HippocampusNet().to(device)
    average = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(
        parameter_groups(model, config.weight_decay), lr=config.learning_rate
    )
    scaler = torch.amp.GradScaler(device.type, enabled=crops.is_cuda)

    steps_per_epoch = max(1, math.ceil(len(np.unique(train_people)) / config.batch_size))
    total_steps = config.epochs * steps_per_epoch
    warmup_steps = config.warmup_epochs * steps_per_epoch
    step = 0
    ema_step = 0

    best_mae, best_epoch, best_state = math.inf, -1, None
    history: list[dict[str, float]] = []
    for epoch in range(config.epochs):
        model.train()
        losses = []
        picked = train_rows[pick_one_scan_per_person(train_people, rng)]
        for start in range(0, len(picked), config.batch_size):
            lr = config.learning_rate * _learning_rate_factor(
                step, total_steps, warmup_steps, config.min_lr_ratio
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            step += 1

            batch = picked[start : start + config.batch_size]
            inputs = augment(prepare(batch), config.voxel_mm)
            with torch.autocast(device.type, enabled=crops.is_cuda):
                preds = model(inputs)
            loss = functional.smooth_l1_loss(preds.float(), target[batch])
            optimizer.zero_grad(set_to_none=True)
            scale_before = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            if not crops.is_cuda or scaler.get_scale() >= scale_before:
                ema_step += 1
                decay = min(config.ema_decay, (1.0 + ema_step) / (10.0 + ema_step))
                with torch.no_grad():
                    for slow, fast in zip(average.parameters(), model.parameters(), strict=True):
                        slow.lerp_(fast, 1.0 - decay)
            losses.append(loss.detach())

        pred_ages = predict(average, val_crops) * age_std + age_mean
        val_mae = float(((pred_ages - val_ages).abs() * val_weights).sum() / val_weights.sum())
        row = {
            "epoch": epoch,
            "train_loss": torch.stack(losses).mean().item(),
            "validation_loss": val_mae,
        }
        history.append(row)
        if on_epoch is not None:
            on_epoch(row)
        if math.isfinite(val_mae) and val_mae < best_mae:
            best_mae, best_epoch = val_mae, epoch
            best_state = copy.deepcopy(average.state_dict())
        elif best_epoch >= 0 and epoch - best_epoch >= config.patience:
            break

    if best_state is None:
        raise RuntimeError("Pretraining validation MAE was never finite")
    average.load_state_dict(best_state)
    final_preds = predict(average, val_crops) * age_std + age_mean
    weighted_mean = (val_ages * val_weights).sum() / val_weights.sum()
    ss_res = float(((final_preds - val_ages).square() * val_weights).sum().item())
    ss_tot = float(((val_ages - weighted_mean).square() * val_weights).sum().item())
    val_r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    state = {name: value.cpu() for name, value in best_state.items()} | {
        "mean": mean.cpu(),
        "std": std.cpu(),
        "age_mean": torch.tensor(age_mean, dtype=torch.float32),
        "age_std": torch.tensor(age_std, dtype=torch.float32),
    }
    summary = {
        "best_epoch": best_epoch,
        "val_mae_years": best_mae,
        "val_r2": val_r2,
        "age_mean": age_mean,
        "age_std": age_std,
        "people_train": int(scans.iloc[train_rows]["person_id"].nunique()),
        "people_val": int(scans.iloc[val_rows]["person_id"].nunique()),
    }
    return state, summary, history


def run_pretrain(
    data_dir: Path,
    output: Path,
    config: PretrainConfig,
    region: Region = HIPPOCAMPUS,
    seed: int = 0,
) -> dict:
    """Pretrain HippocampusNet on brain-age regression and save model.pt + results.json."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scans = pd.read_csv(data_dir / "scans.csv")
    images = region.pad(np.load(data_dir / region.file))
    crops = torch.from_numpy(images).unsqueeze(1).to(device)
    if len(scans) != len(crops):
        raise ValueError(f"{len(scans)} scans do not match {len(crops)} images")
    config = replace(config, voxel_mm=region.voxel_mm)
    output.mkdir(parents=True, exist_ok=True)
    parameters = count_parameters(HippocampusNet())
    print(f"pretrain region {region.name}, device {device}, {parameters:,} parameters", flush=True)

    progress = Progress(1, config.epochs)
    progress.start_model()
    state, metrics, history = pretrain_arrays(crops, scans, config, seed, progress.finish_epoch)
    progress.finish_model()

    torch.save(state, output / PRETRAIN_FILE)
    pd.DataFrame(history).to_csv(output / "history.csv", index=False)
    summary = {
        "region": region.name,
        "config": asdict(config),
        "seed": seed,
        "parameters": parameters,
        "torch": torch.__version__,
    } | metrics
    (output / "results.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    """CLI entrypoint for age-regression pretraining (runs on Colab)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_PRETRAIN_OUTPUT)
    parser.add_argument("--output", type=Path, default=Path("data/runs/pretrain_local"))
    parser.add_argument("--epochs", type=int, default=PretrainConfig.epochs)
    parser.add_argument("--region", choices=list(REGIONS), default=HIPPOCAMPUS.name)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run_pretrain(
        args.data_dir,
        args.output,
        PretrainConfig(epochs=args.epochs),
        REGIONS[args.region],
        args.seed,
    )
