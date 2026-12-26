"""Test every model that is trained so far on Google Colab and compare them."""

from hafiza.evaluation.runs import MODELS
from hafiza.remote.evaluate import main

if __name__ == "__main__":
    main("all", MODELS)
