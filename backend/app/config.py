"""Central configuration. Values can be overridden with environment variables
(prefix RDR_). No secrets are required by this application."""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DEMO_DIR = DATA_DIR / "demo"          # clearly-labelled demonstration data
RESULTS_DIR = DATA_DIR / "results"    # real outputs written by scripts/evaluate.py
SAMPLES_DIR = BASE_DIR / "samples"    # sample images served at /static/samples
WEIGHTS_DIR = Path(os.getenv("RDR_WEIGHTS_DIR", BASE_DIR / "weights"))
FRONTEND_DIST = BASE_DIR.parent / "frontend" / "dist"

MAX_UPLOAD_MB = int(os.getenv("RDR_MAX_UPLOAD_MB", "10"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_IMAGE_SIDE = int(os.getenv("RDR_MAX_IMAGE_SIDE", "6000"))
MIN_IMAGE_SIDE = 32
# Total pixels decide how much memory an image needs once opened.
MAX_IMAGE_PIXELS = int(os.getenv("RDR_MAX_IMAGE_PIXELS", "25000000"))
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_MIME = {"image/jpeg", "image/png", "image/webp"}

# Misuse protection for the image endpoints (see app/limits.py).
RATE_LIMIT_PER_MINUTE = int(os.getenv("RDR_RATE_LIMIT_PER_MINUTE", "30"))  # 0 = off
MAX_CONCURRENT_JOBS = int(os.getenv("RDR_MAX_CONCURRENT_JOBS", "2"))
MAX_QUEUED_JOBS = int(os.getenv("RDR_MAX_QUEUED_JOBS", "8"))
# Header holding the visitor's address. Set it only behind a proxy that overwrites it.
TRUSTED_IP_HEADER = os.getenv("RDR_TRUSTED_IP_HEADER", "").strip()

CORS_ORIGINS = [o.strip() for o in os.getenv(
    "RDR_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()]

# Model registry. Drop trained weights into backend/weights/ with these file
# names (or edit the paths) and restart the API - inference switches from
# demonstration mode to real model mode automatically.
MODEL_REGISTRY = {
    "baseline": {
        "name": "Baseline YOLO",
        "weights": WEIGHTS_DIR / "baseline.pt",
        "description": "YOLO trained on RDD2022 with standard full-image inference.",
        "default_preprocessing": [],
        "default_sliced": False,
        "imgsz": 640,
    },
    "improved": {
        "name": "Scale-aware YOLO",
        "weights": WEIGHTS_DIR / "improved.pt",
        # If improved.pt is absent but baseline.pt exists, the scale-aware
        # pipeline (CLAHE + tiled inference) is applied to the baseline weights.
        "fallback_weights": WEIGHTS_DIR / "baseline.pt",
        "description": "Scale-aware pipeline: contrast enhancement + tiled (sliced) inference.",
        "default_preprocessing": ["clahe"],
        "default_sliced": True,
        "imgsz": 640,
    },
}

DEFAULT_CONFIDENCE = 0.25
SLICE_TILE = 640
SLICE_OVERLAP = 0.2
