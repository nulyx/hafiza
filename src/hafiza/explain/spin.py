"""Draw a turning brain and its heatmap as an animated picture."""

from collections.abc import Iterator
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from hafiza.explain.figure import BACKGROUND, TISSUE_LEVEL

FRAMES = 40
FRAME_MS = 90
SIZE = 300
DEPTH = 110
TILT_DEGREES = 20
# Weaker influence than this stays invisible.
MIN_HEAT = 0.3


def _radius(volume: np.ndarray) -> float:
    """Return how far the brain reaches from the centre while it turns, with a small margin."""
    places = np.argwhere(volume > TISSUE_LEVEL) - (np.array(volume.shape) - 1) / 2
    return 1.04 * float(np.linalg.norm(places, axis=1).max())


def _rays(shape: tuple[int, ...], radius: float, angle: float) -> np.ndarray:
    """Return the voxel positions behind every pixel, from the front to the back."""
    across, up = np.linspace(-radius, radius, SIZE), np.linspace(radius, -radius, SIZE)
    up, across, away = np.meshgrid(up, across, np.linspace(-radius, radius, DEPTH), indexing="ij")
    tilt = np.radians(TILT_DEGREES)
    level = away * np.cos(tilt) + up * np.sin(tilt)
    height = up * np.cos(tilt) - away * np.sin(tilt)
    x = across * np.cos(angle) - level * np.sin(angle)
    y = across * np.sin(angle) + level * np.cos(angle)
    # Voxels run from right to left, but the view from left to right.
    return np.stack([-x, y, height]) + (np.array(shape)[:, None, None, None] - 1) / 2


def _shade(volume: np.ndarray, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return which pixels show the brain, how much light they get and their brightness."""
    # The empty border closes the surface where the box cuts through the brain.
    values = map_coordinates(np.pad(volume, 1), rays + 1, order=1)
    solid = values > TISSUE_LEVEL
    hit = solid.any(axis=-1)
    rows, columns = np.indices(hit.shape)
    first = solid.argmax(axis=-1)
    # The surface lies between two steps of the ray. Without this it would look like stairs.
    after = values[rows, columns, first]
    before = values[rows, columns, np.maximum(first - 1, 0)]
    back = ((after - TISSUE_LEVEL) / np.maximum(after - before, 1e-6)).clip(0, 1)
    step = rays[:, 0, 0, 1] - rays[:, 0, 0, 0]
    corners = rays[:, rows, columns, first] - step[:, None, None] * back
    smooth = gaussian_filter(np.pad(volume, 2), 0.8)
    slopes = np.stack([map_coordinates(part, corners + 2, order=1) for part in np.gradient(smooth)])
    slopes /= np.linalg.norm(slopes, axis=0) + 1e-6
    to_back = rays[:, 0, 0, -1] - rays[:, 0, 0, 0]
    facing = np.tensordot(to_back / np.linalg.norm(to_back), slopes, axes=1).clip(0, 1)
    # Read a little below the surface, because the surface itself is always equally bright.
    inside = corners + step[:, None, None] / np.linalg.norm(step)
    brightness = map_coordinates(volume, inside, order=1, mode="nearest")
    return hit, facing, brightness


def draw_frames(volume: np.ndarray, heat: np.ndarray) -> Iterator[Image.Image]:
    """Draw the input on the left and the influence map (0 to 1) on the right."""
    volume = volume.astype(np.float32)
    background = np.array(matplotlib.colors.to_rgb(BACKGROUND))
    radius = _radius(volume)
    hot = matplotlib.colormaps["hot"]
    for angle in np.linspace(0, 2 * np.pi, FRAMES, endpoint=False):
        rays = _rays(volume.shape, radius, angle)
        hit, facing, brightness = _shade(volume, rays)
        grey = (0.3 + 0.7 * facing) * ((brightness - 0.1) / 0.8).clip(0.35, 1)
        left = np.where(hit[..., None], grey[..., None], background)
        # The edges of the glass brain are brighter than its middle.
        glass = np.where(hit, 0.08 + 0.3 * (1 - facing) ** 2, 0)[..., None]
        right = background * (1 - glass) + 0.75 * glass
        strongest = map_coordinates(heat, rays, order=1).max(axis=-1)
        cover = ((strongest - MIN_HEAT) / (0.75 - MIN_HEAT)).clip(0, 1)[..., None]
        right = right * (1 - cover) + hot(0.8 * strongest)[..., :3] * cover
        picture = np.concatenate([left, right], axis=1)
        yield Image.fromarray((picture.clip(0, 1) * 255).astype(np.uint8))


def save_gif(frames: list[Image.Image], path: Path) -> None:
    """Save the frames with common colours, so that nothing flickers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sample = Image.new("RGB", (frames[0].width, frames[0].height * 4))
    for number in range(4):
        sample.paste(frames[number * len(frames) // 4], (0, number * frames[0].height))
    palette = sample.quantize(96)
    frames = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    frames[0].save(
        path, save_all=True, append_images=frames[1:], duration=FRAME_MS, loop=0, optimize=True
    )
