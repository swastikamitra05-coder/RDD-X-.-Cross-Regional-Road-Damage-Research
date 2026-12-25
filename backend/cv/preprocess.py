"""OpenCV preprocessing steps.

Every step is a pure function  BGR uint8 image -> BGR uint8 image  so steps
can be chained in any order and reused by the API and the evaluation script.
Add new steps to STEPS and they automatically appear in the API/UI.
"""
from __future__ import annotations

import time

import cv2
import numpy as np


def clahe(img: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalisation on the L channel (LAB).

    Boosts local contrast so thin, low-contrast cracks stand out, without
    shifting colour balance.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def unsharp(img: np.ndarray, sigma: float = 2.0, amount: float = 0.8) -> np.ndarray:
    """Unsharp masking: emphasises fine edges such as hairline cracks."""
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + amount, blurred, -amount, 0)


def denoise(img: np.ndarray) -> np.ndarray:
    """Edge-preserving bilateral filter: suppresses asphalt texture noise."""
    return cv2.bilateralFilter(img, d=7, sigmaColor=50, sigmaSpace=50)


def gamma(img: np.ndarray, value: float | None = None) -> np.ndarray:
    """Automatic gamma correction towards mid-grey (helps dark / shadowed images)."""
    if value is None:
        mean = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()) / 255.0
        mean = min(max(mean, 0.05), 0.95)
        value = np.log(0.5) / np.log(mean)
    table = np.array([((i / 255.0) ** value) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img, table)


STEPS = {
    "denoise": {
        "fn": denoise,
        "label": "Bilateral denoising",
        "description": "Edge-preserving smoothing to suppress asphalt texture noise.",
    },
    "gamma": {
        "fn": gamma,
        "label": "Auto gamma",
        "description": "Brightness normalisation towards mid-grey for dark or over-exposed images.",
    },
    "clahe": {
        "fn": clahe,
        "label": "CLAHE contrast enhancement",
        "description": "Local histogram equalisation on luminance to reveal low-contrast cracks.",
    },
    "sharpen": {
        "fn": unsharp,
        "label": "Unsharp masking",
        "description": "Emphasises thin edges, which benefits hairline / small cracks.",
    },
}

# Canonical order: denoise before enhancement, sharpen last.
ORDER = ["denoise", "gamma", "clahe", "sharpen"]


def apply_pipeline(img: np.ndarray, steps: list[str]) -> tuple[np.ndarray, list[dict]]:
    """Apply the requested steps in canonical order; return image and a log."""
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        raise ValueError(f"Unknown preprocessing step(s): {', '.join(unknown)}")
    log = []
    out = img
    for name in ORDER:
        if name not in steps:
            continue
        t0 = time.perf_counter()
        out = STEPS[name]["fn"](out)
        log.append({
            "name": name,
            "label": STEPS[name]["label"],
            "description": STEPS[name]["description"],
            "ms": round((time.perf_counter() - t0) * 1000, 2),
        })
    return out, log


def image_quality(img: np.ndarray) -> dict:
    """Simple, real image statistics that help explain failures."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    flags = []
    if brightness < 60:
        flags.append("Image is dark; cracks may be hard to see.")
    elif brightness > 200:
        flags.append("Image is very bright / possibly over-exposed.")
    if contrast < 25:
        flags.append("Low global contrast; CLAHE may help.")
    if sharpness < 50:
        flags.append("Image appears blurry; fine cracks may be lost.")
    return {
        "brightness": round(brightness, 1),
        "contrast": round(contrast, 1),
        "sharpness": round(sharpness, 1),
        "flags": flags,
    }
