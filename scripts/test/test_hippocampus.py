"""Test the newest hippocampus model on Google Colab."""

from hafiza.data.region import HIPPOCAMPUS
from hafiza.remote.evaluate import main

if __name__ == "__main__":
    main("hippocampus", (HIPPOCAMPUS.name,))
