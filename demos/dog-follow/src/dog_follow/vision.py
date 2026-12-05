"""Find the configured pursuit target and avoid color in camera frames."""

from __future__ import annotations

import colorsys
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Sighting:
    bearing_deg: float  # + = to the left
    width_frac: float  # blob width / frame width: bigger = closer
    pixels: int
    height_frac: float = 0.0  # blob bounding-box height / frame height


def hex_rgb(color: str) -> tuple[int, int, int]:
    """Convert a #RRGGBB color, raising ValueError for malformed input."""
    if len(color) != 7 or color[0] != "#":
        raise ValueError("color must use #RRGGBB format")
    try:
        return tuple(int(color[i : i + 2], 16) for i in (1, 3, 5))
    except ValueError as e:
        raise ValueError("color must use #RRGGBB format") from e


def find_yellow(
    jpeg: bytes, a, debug_path: Path | None = None, out: dict | None = None
) -> Sighting | None:
    from PIL import Image

    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
    if a.rotate:
        img = img.rotate(-a.rotate, expand=True)  # degrees clockwise
    hsv = np.asarray(img.convert("HSV"), dtype=np.int16)  # PIL: H, S, V all 0..255
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = (h >= a.hue_min) & (h <= a.hue_max) & (s >= a.sat_min) & (v >= a.val_min)
    blob = _biggest_blob(_grow(mask, a.join_px)) if a.join_px else _biggest_blob(mask)
    if blob is not None:
        blob &= mask  # measure only the real yellow pixels of the joined patch
    if debug_path is not None or out is not None:
        over = _overlay(img, mask, blob)
        if debug_path is not None:
            over.save(debug_path)
        if out is not None:
            out["overlay"] = over
    if blob is None or blob.sum() < a.min_pixels:
        return None
    ys, xs = np.nonzero(blob)
    if out is not None:
        out["box"] = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    w_img = mask.shape[1]
    x_c = 0.5 * (xs.min() + xs.max())
    bearing = (w_img / 2 - x_c) / w_img * a.camera_fov  # same convention as fly-pursuit
    width = (xs.max() - xs.min() + 1) / w_img
    height = (ys.max() - ys.min() + 1) / mask.shape[0]
    return Sighting(bearing, width, int(blob.sum()), height)


def find_colors(
    jpeg: bytes, a, debug_path: Path | None = None, out: dict | None = None
) -> tuple[Sighting | None, Sighting | None]:
    """Return (target, avoid) sightings using hue around the configured hex colors.

    Hue is tolerant of moderate lighting changes; saturation excludes gray/white pixels.
    The target and avoid masks are evaluated independently.
    """
    from PIL import Image

    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
    if a.rotate:
        img = img.rotate(-a.rotate, expand=True)
    hsv = np.asarray(img.convert("HSV"), dtype=np.float32)
    hue = hsv[..., 0] * (360.0 / 255.0)
    sat, val = hsv[..., 1], hsv[..., 2]
    sat_min = a.color_sat_min
    val_min = a.color_val_min

    def mask_for(hex_color: str) -> np.ndarray:
        rgb = hex_rgb(hex_color)
        center = colorsys.rgb_to_hsv(*(channel / 255 for channel in rgb))[0] * 360
        delta = np.abs(hue - center)
        delta = np.minimum(delta, 360 - delta)
        return (delta <= a.color_hue_tolerance) & (sat >= sat_min) & (val >= val_min)

    target_mask, avoid_mask = mask_for(a.target_color), mask_for(a.avoid_color)
    target_blob = _largest_color_blob(target_mask, a.join_px, a.min_pixels)
    avoid_blob = _largest_color_blob(avoid_mask, a.join_px, a.min_pixels)
    target = _sighting(target_blob, img.width, img.height, a.camera_fov)
    avoid = _sighting(avoid_blob, img.width, img.height, a.camera_fov)
    if debug_path is not None or out is not None:
        over = _color_overlay(
            img,
            target_mask,
            target_blob,
            avoid_mask,
            avoid_blob,
            hex_rgb(a.target_color),
            hex_rgb(a.avoid_color),
        )
        if debug_path is not None:
            over.save(debug_path)
        if out is not None:
            out["overlay"] = over
            if target_blob is not None:
                out["box"] = _box(target_blob)
            if avoid_blob is not None:
                out["avoid_box"] = _box(avoid_blob)
    return target, avoid


def _largest_color_blob(mask: np.ndarray, join_px: int, min_pixels: int) -> np.ndarray | None:
    blob = _biggest_blob(_grow(mask, join_px)) if join_px else _biggest_blob(mask)
    if blob is not None:
        blob &= mask
        if int(blob.sum()) < min_pixels:
            return None
    return blob


def _box(blob: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(blob)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _sighting(
    blob: np.ndarray | None, width_px: int, height_px: int, fov: float
) -> Sighting | None:
    if blob is None:
        return None
    x0, y0, x1, y1 = _box(blob)
    x_c = 0.5 * (x0 + x1)
    bearing = (width_px / 2 - x_c) / width_px * fov
    width = (x1 - x0 + 1) / width_px
    height = (y1 - y0 + 1) / height_px
    return Sighting(bearing, width, int(blob.sum()), height)


def _color_overlay(img, target_mask, target_blob, avoid_mask, avoid_blob, target_rgb, avoid_rgb):
    from PIL import Image

    rgb = np.asarray(img).copy()
    rgb[target_mask] = (rgb[target_mask] * 0.4 + np.array(target_rgb) * 0.6).astype(np.uint8)
    rgb[avoid_mask] = (rgb[avoid_mask] * 0.4 + np.array(avoid_rgb) * 0.6).astype(np.uint8)
    if target_blob is not None:
        rgb[target_blob] = target_rgb
    if avoid_blob is not None:
        rgb[avoid_blob] = avoid_rgb
    return Image.fromarray(rgb)


def _grow(mask: np.ndarray, r: int) -> np.ndarray:
    """Widen yellow patches by r pixels so the separate yellow parts of one robot join up."""
    out = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(np.roll(mask, dy, 0), dx, 1)
    return out


def _biggest_blob(mask: np.ndarray) -> np.ndarray | None:
    """Largest 4-connected region. Works on runs of pixels in each row (a few hundred per
    frame), joined to overlapping runs in the row above with union-find: about 1 ms."""
    if not mask.any():
        return None
    m = mask.astype(np.int8)
    pad = np.zeros((m.shape[0], 1), np.int8)
    edges = np.diff(np.hstack([pad, m, pad]), axis=1)
    runs = []  # (row, start, end exclusive)
    for y in np.flatnonzero(mask.any(axis=1)):
        starts = np.flatnonzero(edges[y] == 1)
        ends = np.flatnonzero(edges[y] == -1)
        runs.extend((int(y), int(a), int(b)) for a, b in zip(starts, ends, strict=True))
    parent = list(range(len(runs)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    prev: list[int] = []  # indices of runs in the row above
    cur: list[int] = []
    row = None
    for k, (y, a, b) in enumerate(runs):
        if y != row:
            prev = cur if row is not None and y == row + 1 else []
            cur, row = [], y
        for q in prev:
            _, qa, qb = runs[q]
            if qa < b and a < qb:  # overlapping columns: 4-connected
                parent[find(k)] = find(q)
        cur.append(k)
    size: dict[int, int] = {}
    for k, (_, a, b) in enumerate(runs):
        r = find(k)
        size[r] = size.get(r, 0) + (b - a)
    best = max(size, key=size.get)
    out = np.zeros(mask.shape, bool)
    for k, (y, a, b) in enumerate(runs):
        if find(k) == best:
            out[y, a:b] = True
    return out


def _overlay(img, mask, blob):
    from PIL import Image

    rgb = np.asarray(img).copy()
    rgb[mask] = (rgb[mask] * 0.4 + np.array([0, 0, 255]) * 0.6).astype(np.uint8)  # yellow: blue
    if blob is not None:
        rgb[blob] = (255, 0, 255)  # the chosen blob: magenta
    return Image.fromarray(rgb)
