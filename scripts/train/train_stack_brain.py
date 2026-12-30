"""Train the Option B feature-based stacker for the whole-brain model on this computer."""

from hafiza.data.region import BRAIN
from hafiza.stacking.run import train_main

if __name__ == "__main__":
    train_main(BRAIN)
