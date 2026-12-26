"""Make the turning pictures and 3D pages of the README.

Usage: python scripts/test/make_gifs.py

Averages the heatmaps of all people on Google Colab, then draws them on a public template
brain on this computer. No scan of a real person is shown. The results are saved to docs/views.

    --only-drawing     use the heatmaps of the last time and do not open Colab
    --stop             closes the session without waiting
"""

from pathlib import Path

import numpy as np

from hafiza.data.region import REGIONS
from hafiza.evaluation.runs import choose_runs, model_files
from hafiza.explain.figure import draw, save
from hafiza.explain.spin import draw_frames, save_gif
from hafiza.explain.template import load_template
from hafiza.remote.colab import Session
from hafiza.remote.command import execute, make_parser
from hafiza.remote.job import Job

HEAT = Path("data/heat")
OUTPUT = Path("docs/views")
TITLES = {"hippocampus": "Hipokampus modeli", "brain": "Bütün beyin modeli"}


def make_job(data_dir: Path, runs: dict[str, Path]) -> Job:
    """Describe the work on Colab."""
    return Job(
        session=Session("hafiza-explain"),
        module="hafiza.explain.average",
        results="heat",
        arguments=["--data-dir", "data", "--models", "models", "--output", "heat"],
        data_dir=data_dir,
        images=tuple(REGIONS[name].file for name in runs),
        files={
            f"models/{name}/{path.name}": path
            for name, run in runs.items()
            for path in model_files(name, run)
        },
    )


def draw_all(heat_dir: Path, output: Path) -> None:
    """Draw every heatmap in the folder."""
    for name, region in REGIONS.items():
        if (heat_dir / f"{name}.npy").is_file():
            print(f"Drawing {name}")
            brain, heat = load_template(region), np.load(heat_dir / f"{name}.npy")
            title = f"<b>{TITLES[name]}</b><br>Şablon beyin, bütün kişilerin ortalama haritası"
            save(draw(brain, heat, title, region), output / f"{name}.html", offline=False)
            save_gif(list(draw_frames(brain, heat)), output / f"{name}.gif")


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--only-drawing", action="store_true")
    options = parser.parse_args()
    if options.only_drawing:
        draw_all(HEAT, OUTPUT)
        return
    runs = {} if options.stop else choose_runs(options.data_dir, tuple(REGIONS))
    job = make_job(options.data_dir, runs)

    def action() -> None:
        job.run(HEAT, options.gpu)
        draw_all(HEAT, OUTPUT)

    execute(job.session, options.stop, action)
