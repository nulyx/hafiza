"""Test the newest whole-brain model on Google Colab."""

from hafiza.data.region import BRAIN
from hafiza.remote.evaluate import main

if __name__ == "__main__":
    main("brain", (BRAIN.name,))
