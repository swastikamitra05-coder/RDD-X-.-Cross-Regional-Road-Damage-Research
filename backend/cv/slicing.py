"""Scale-aware (sliced / tiled) inference helpers.

Small defects occupy only a few pixels after an image is resized to the
detector's input size (e.g. 640 px). Slicing the full-resolution image into
overlapping tiles, running the detector on each tile, and merging the
results (cf. SAHI, Akyon et al., 2022) keeps small cracks at a usable scale.
"""
from __future__ import annotations

import numpy as np


def tile_grid(width: int, height: int, tile: int = 640, overlap: float = 0.2):
    """Return a list of (x1, y1, x2, y2) tiles covering the image."""
    if tile <= 0:
        raise ValueError("tile must be positive")
    stride = max(1, int(tile * (1 - overlap)))

    def starts(length):
        if length <= tile:
            return [0]
        s = list(range(0, length - tile, stride))
        s.append(length - tile)
        return sorted(set(s))

    return [
        (x, y, min(x + tile, width), min(y + tile, height))
        for y in starts(height)
        for x in starts(width)
    ]


def nms(dets: list[dict], iou_thr: float = 0.5) -> list[dict]:
    """Class-wise non-maximum suppression over dicts with 'box', 'confidence', 'class_id'."""
    from .metrics import iou

    kept: list[dict] = []
    for cls in sorted({d["class_id"] for d in dets}):
        group = sorted((d for d in dets if d["class_id"] == cls),
                       key=lambda d: d["confidence"], reverse=True)
        while group:
            best = group.pop(0)
            kept.append(best)
            group = [d for d in group if iou(best["box"], d["box"]) < iou_thr]
    return sorted(kept, key=lambda d: d["confidence"], reverse=True)


def offset_box(box, dx: float, dy: float):
    x1, y1, x2, y2 = box
    return [x1 + dx, y1 + dy, x2 + dx, y2 + dy]


def clip_box(box, width: int, height: int):
    x1, y1, x2, y2 = box
    return [float(np.clip(x1, 0, width)), float(np.clip(y1, 0, height)),
            float(np.clip(x2, 0, width)), float(np.clip(y2, 0, height))]
