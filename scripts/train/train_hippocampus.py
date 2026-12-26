"""Train the model that looks at the hippocampus, on Google Colab."""

from hafiza.data.region import HIPPOCAMPUS
from hafiza.remote.train import main

if __name__ == "__main__":
    main(HIPPOCAMPUS)
