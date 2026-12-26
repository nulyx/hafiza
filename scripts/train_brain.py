"""Train the model that looks at the whole brain, on Google Colab."""

from hafiza.data.region import BRAIN
from hafiza.remote.train import main

if __name__ == "__main__":
    main(BRAIN)
