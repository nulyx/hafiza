"""Pretrain the whole-brain 3D CNN on healthy brain-age regression on Google Colab."""

from hafiza.data.region import BRAIN
from hafiza.remote.pretrain import main

if __name__ == "__main__":
    main(BRAIN)
