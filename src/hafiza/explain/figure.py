"""Draw a scan and its heatmap as two 3D views that turn together."""

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from skimage.measure import marching_cubes

from hafiza.data.crop import BOX_CENTER_MM

VOXEL_MM = 1.5
# Fluid is darker than this and stays open, so folds and ventricles become visible.
TISSUE_LEVEL = 0.5
# Shells around the places with at least this share of the strongest influence.
HEAT_SHELLS = ((0.35, 0.15), (0.55, 0.3), (0.75, 0.55), (0.9, 0.9))
BACKGROUND = "#1e1e24"

# Turn one view when the other one is turned.
LINK_VIEWS = """
const plot = document.getElementById('{plot_id}');
let busy = false;
plot.on('plotly_relayout', (change) => {
  if (busy) return;
  const from = change['scene.camera'] ? 'scene' : change['scene2.camera'] ? 'scene2' : null;
  if (!from) return;
  busy = true;
  const to = from === 'scene' ? 'scene2' : 'scene';
  Plotly.relayout(plot, {[to + '.camera']: change[from + '.camera']}).then(() => busy = false);
});
"""


def _surface(volume: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the corners in voxels, their place in MNI millimetres, and the triangles."""
    # The empty border closes the surface where the box cuts through the brain.
    corners, faces, _, _ = marching_cubes(np.pad(volume, 1), level)
    corners -= 1
    places = (corners - (np.array(volume.shape) - 1) / 2) * VOXEL_MM
    # Voxels run from right to left, but MNI coordinates from left to right.
    places[:, 0] *= -1
    return corners, places + BOX_CENTER_MM, faces


def _mesh(places: np.ndarray, faces: np.ndarray, **style) -> go.Mesh3d:
    x, y, z = places.T.round(2)
    i, j, k = faces.T
    return go.Mesh3d(x=x, y=y, z=z, i=i, j=j, k=k, hoverinfo="skip", **style)


def draw(crop: np.ndarray, heat: np.ndarray, title: str) -> go.Figure:
    """Draw the scan on the left and the influence map (0 to 1) on the right."""
    crop = crop.astype(np.float32)
    figure = make_subplots(
        cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=("Modele giren kısım", "Kararı en çok etkileyen yerler"),
        horizontal_spacing=0.02,
    )
    corners, places, faces = _surface(crop, TISSUE_LEVEL)
    nearest = np.clip(np.rint(corners), 0, np.array(crop.shape) - 1).astype(int)
    brightness = crop[tuple(nearest.T)]
    figure.add_trace(
        _mesh(
            places,
            faces,
            intensity=brightness.round(2),
            colorscale="gray",
            cmin=0.2,
            cmax=1.1,
            showscale=False,
        ),
        col=1,
        row=1,
    )
    figure.add_trace(_mesh(places, faces, color="#8a8a94", opacity=0.12), col=2, row=1)
    for level, opacity in HEAT_SHELLS:
        if heat.max() <= level:
            continue
        _, shell, triangles = _surface(heat, level)
        figure.add_trace(
            _mesh(
                shell,
                triangles,
                intensity=np.full(len(shell), level),
                colorscale="Hot",
                cmin=0,
                cmax=1.1,
                opacity=opacity,
                showscale=level == HEAT_SHELLS[0][0],
                colorbar={"title": "Etki", "tickvals": [0, 0.5, 1]},
            ),
            col=2,
            row=1,
        )
    scene = {
        "xaxis_title": "sol → sağ (mm)",
        "yaxis_title": "arka → ön (mm)",
        "zaxis_title": "alt → üst (mm)",
        "aspectmode": "data",
        "camera": {"eye": {"x": 1.3, "y": 1.5, "z": 0.9}},
    }
    figure.update_layout(
        title={"text": title, "x": 0.5},
        template="plotly_dark",
        paper_bgcolor=BACKGROUND,
        scene=scene,
        scene2=scene,
        margin={"l": 0, "r": 0, "b": 0, "t": 110},
    )
    return figure


def save(figure: go.Figure, path: Path) -> None:
    """Write a page that also works without internet."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(path, include_plotlyjs=True, post_script=LINK_VIEWS)
