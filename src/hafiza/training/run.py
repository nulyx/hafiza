"""Run person-level cross-validation of the CNN and save the results."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from hafiza.data.folds import N_FOLDS, split_scans
from hafiza.data.region import HIPPOCAMPUS, REGIONS, Region
from hafiza.evaluation.metrics import evaluate_scans, summarize
from hafiza.models.cnn import HippocampusNet, count_parameters
from hafiza.training.fold import Config, train_fold
from hafiza.training.progress import Progress


def load_data(
    folder: Path, prefix: str, region: Region, device: torch.device
) -> tuple[pd.DataFrame, torch.Tensor]:
    """Load a scan table and the images that belong to it."""
    scans = pd.read_csv(folder / f"{prefix}scans.csv")
    images = region.pad(np.load(folder / f"{prefix}{region.file}"))
    crops = torch.from_numpy(images).unsqueeze(1).to(device)
    if len(scans) != len(crops):
        raise ValueError(f"{len(scans)} scans do not match {len(crops)} crops")
    return scans, crops


def run(
    data_dir: Path,
    output: Path,
    config: Config,
    folds: list[int],
    seeds: int,
    region: Region = HIPPOCAMPUS,
    pretrained: Path | None = None,
) -> dict:
    """Train a model for every fold and seed. Seeds of the same fold are averaged."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scans, crops = load_data(data_dir, "", region, device)
    external, external_crops = None, None
    if (data_dir / "external_scans.csv").is_file():
        external, external_crops = load_data(data_dir, "external_", region, device)
    config = replace(config, voxel_mm=region.voxel_mm)
    output.mkdir(parents=True, exist_ok=True)
    parameters = count_parameters(HippocampusNet())
    note = f", pretrained {pretrained.name}" if pretrained is not None else ""
    print(f"region {region.name}, device {device}, {parameters:,} parameters{note}", flush=True)

    progress = Progress(len(folds) * seeds, config.epochs)
    predictions, validation_predictions = [], []
    external_probabilities, external_logits = [], []
    metrics, history = [], []
    for fold in folds:
        _, validation, test = split_scans(scans, fold)
        probabilities, test_logits, val_logits = [], [], []
        for seed in range(seeds):
            progress.start_model()
            result = train_fold(
                crops,
                scans,
                fold,
                config,
                seed,
                external_crops,
                progress.finish_epoch,
                pretrained=pretrained,
            )
            progress.finish_model()
            probabilities.append(result.probability)
            test_logits.append(result.test_logit)
            val_logits.append(result.validation_logit)
            external_probabilities.append(result.external_probability)
            external_logits.append(result.external_logit)
            torch.save(result.state, output / f"fold{fold}_seed{seed}.pt")
            history += [{"fold": fold, "seed": seed, **row} for row in result.history]
        part = test[["person_id", "label", "cohort", "fold"]].assign(
            row=test.index,
            probability=np.mean(probabilities, axis=0),
            logit=np.mean(test_logits, axis=0),
        )
        predictions.append(part)
        mean_val_logit = np.mean(val_logits, axis=0)
        validation_predictions.append(
            validation[["person_id", "label", "cohort", "fold"]].assign(
                test_fold=fold,
                row=validation.index,
                probability=expit(mean_val_logit),
                logit=mean_val_logit,
            )
        )
        metrics.append({"fold": fold} | evaluate_scans(part))
        # Saved after every fold so that a lost connection does not lose finished work.
        pd.concat(predictions).to_csv(output / "predictions.csv", index=False)
        pd.concat(validation_predictions).to_csv(output / "validation_predictions.csv", index=False)
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        if external is not None:
            # All models are averaged, because none of them has seen these people.
            external["probability"] = np.mean(external_probabilities, axis=0)
            external["logit"] = np.mean(external_logits, axis=0)
            external.to_csv(output / "external_predictions.csv", index=False)
        summary = {
            "region": region.name,
            "pretrained": str(pretrained) if pretrained is not None else None,
            "config": asdict(config),
            "seeds": seeds,
            "parameters": parameters,
            "torch": torch.__version__,
        } | summarize(pd.concat(predictions), external, metrics)
        (output / "results.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    """Read the options and train. This is what runs on Colab."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/local"))
    parser.add_argument("--epochs", type=int, default=Config.epochs)
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--region", choices=list(REGIONS), default=HIPPOCAMPUS.name)
    parser.add_argument("--pretrained", type=Path)
    args = parser.parse_args()
    config = Config(epochs=args.epochs)
    run(
        args.data_dir,
        args.output,
        config,
        args.folds,
        args.seeds,
        REGIONS[args.region],
        pretrained=args.pretrained,
    )
