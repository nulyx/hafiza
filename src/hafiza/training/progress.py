"""Show the training progress, and write it to a file for whoever follows from outside."""

import json
import math
from pathlib import Path

from tqdm import tqdm


class Progress:
    """One progress bar over the epochs of all models."""

    def __init__(self, path: Path, models: int, epochs: int):
        self.path, self.models, self.epochs = path, models, epochs
        self.model, self.best = 0, math.inf
        self.bar = tqdm(total=models * epochs, unit="epoch", desc="Training")

    def start_model(self) -> None:
        """Call this before every model."""
        self.model += 1
        self.best = math.inf
        self.bar.set_description(f"Training model {self.model}/{self.models}")

    def finish_epoch(self, losses: dict[str, float]) -> None:
        """Call this after every epoch."""
        self.best = min(self.best, losses["validation_loss"])
        self.bar.update()
        self.bar.set_postfix(loss=f"{losses['validation_loss']:.3f}", best=f"{self.best:.3f}")
        self._save(losses["epoch"] + 1, losses["validation_loss"])

    def finish_model(self) -> None:
        """Jump over the epochs that were not needed because the model stopped early."""
        self.bar.update(self.model * self.epochs - self.bar.n)
        self._save(self.epochs, self.best)
        if self.model == self.models:
            self.bar.close()

    def _save(self, epoch: int, loss: float) -> None:
        content = {
            "model": self.model,
            "models": self.models,
            "done": self.bar.n,
            "total": self.bar.total,
            "epoch": epoch,
            "epochs": self.epochs,
            "loss": loss,
            "best": self.best,
        }
        # Replacing the file in one step means that nobody can read a half-written one.
        partial = self.path.with_suffix(".part")
        partial.write_text(json.dumps(content))
        partial.replace(self.path)
