"""Pretrain the hippocampus 3D CNN on healthy brain-age regression on Google Colab."""

from hafiza.data.region import HIPPOCAMPUS
from hafiza.remote.pretrain import main

if __name__ == "__main__":
    main(HIPPOCAMPUS)
