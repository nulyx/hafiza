"""Show how far the training is."""

import math

from hafiza.progress import tqdm


class Progress:
    """One progress bar over the epochs of all models."""

    def __init__(self, models: int, epochs: int):
        self.models, self.epochs = models, epochs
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
        self.bar.set_postfix(
            epoch=f"{losses['epoch'] + 1}/{self.epochs}",
            loss=f"{losses['validation_loss']:.3f}",
            best=f"{self.best:.3f}",
            refresh=False,
        )
        self.bar.update()

    def finish_model(self) -> None:
        """Jump over the epochs that were not needed because the model stopped early."""
        self.bar.update(self.model * self.epochs - self.bar.n)
        if self.model == self.models:
            self.bar.close()
