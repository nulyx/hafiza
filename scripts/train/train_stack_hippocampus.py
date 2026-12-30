"""Train the Option B feature-based stacker for the hippocampus model on this computer."""

from hafiza.data.region import HIPPOCAMPUS
from hafiza.stacking.run import train_main

if __name__ == "__main__":
    train_main(HIPPOCAMPUS)
