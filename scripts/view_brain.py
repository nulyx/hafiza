"""Show a scan and the decision of the whole-brain model in 3D."""

from hafiza.data.region import BRAIN
from hafiza.explain.view import main

if __name__ == "__main__":
    main(BRAIN)
