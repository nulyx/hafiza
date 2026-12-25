"""Run person-level cross-validation of the CNN and save the results."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hafiza.data.folds import N_FOLDS, split_scans
from hafiza.evaluation.metrics import compute_metrics, person_weights
from hafiza.models.cnn import HippocampusNet, count_parameters
from hafiza.training.fold import Config, train_fold


def run(data_dir: Path, output: Path, config: Config, folds: list[int], seeds: int) -> None:
    """Train every fold with several seeds and average their predictions."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scans = pd.read_csv(data_dir / "scans.csv")
    crops = torch.from_numpy(np.load(data_dir / "crops.npy")).unsqueeze(1).to(device)
    if len(scans) != len(crops):
        raise ValueError(f"{len(scans)} scans do not match {len(crops)} crops")
    output.mkdir(parents=True, exist_ok=True)
    print(f"device {device}, {count_parameters(HippocampusNet()):,} parameters", flush=True)

    predictions, metrics, history = [], [], []
    for fold in folds:
        test = split_scans(scans, fold)[2]
        probabilities = []
        for seed in range(seeds):
            start = time.monotonic()
            result = train_fold(crops, scans, fold, config, seed)
            probabilities.append(result.probability)
            torch.save(result.state, output / f"fold{fold}_seed{seed}.pt")
            history += [{"fold": fold, "seed": seed, **row} for row in result.history]
            print(
                f"fold {fold} seed {seed}: best epoch {result.best_epoch}, "
                f"validation loss {result.history[result.best_epoch]['validation_loss']:.3f}, "
                f"{len(result.history)} epochs in {time.monotonic() - start:.0f} s",
                flush=True,
            )
        probability = np.mean(probabilities, axis=0)
        predictions.append(
            test[["person_id", "label", "fold"]].assign(row=test.index, probability=probability)
        )
        is_ad = (test["label"] == "AD").to_numpy()
        metrics.append(
            {"fold": fold} | compute_metrics(is_ad, probability, person_weights(test["person_id"]))
        )
        # Saved after every fold so that a lost connection does not lose finished work.
        pd.concat(predictions).to_csv(output / "predictions.csv", index=False)
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        table = pd.DataFrame(metrics).set_index("fold")
        summary = {
            "config": asdict(config),
            "seeds": seeds,
            "parameters": count_parameters(HippocampusNet()),
            "torch": torch.__version__,
            "folds": metrics,
            "mean": table.mean().to_dict(),
            "std": table.std().to_dict() if len(table) > 1 else None,
        }
        (output / "results.json").write_text(json.dumps(summary, indent=2))
    print(table.agg(["mean", "std"]).T.round(3).to_string(), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/cnn"))
    parser.add_argument("--epochs", type=int, default=Config.epochs)
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    parser.add_argument("--seeds", type=int, default=1)
    args = parser.parse_args()
    run(args.data_dir, args.output, Config(epochs=args.epochs), args.folds, args.seeds)
