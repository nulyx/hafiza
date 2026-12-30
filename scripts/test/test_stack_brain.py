"""Test the Option B feature-based stacker for the whole-brain model on this computer."""

from hafiza.data.region import BRAIN
from hafiza.stacking.run import test_main

if __name__ == "__main__":
    test_main(BRAIN)
