"""Model inference service.

Real inference requires:
  1. `pip install -r requirements-ml.txt` (ultralytics + torch), and
  2. trained weights at the paths in config.MODEL_REGISTRY.

If either is missing the API reports `mode: "demo"` and NEVER invents
predictions for user-uploaded images.
"""
from __future__ import annotations

import importlib.util
import threading
import time

import numpy as np

from cv.classes import CODE_TO_LABEL, code_for_model_name
from cv.preprocess import apply_pipeline
from cv.sizes import size_bucket
from cv.slicing import clip_box, nms, offset_box, tile_grid

from .config import MODEL_REGISTRY, SLICE_OVERLAP, SLICE_TILE

_lock = threading.Lock()
_loaded: dict[str, object] = {}
_load_errors: dict[str, str] = {}


def ultralytics_installed() -> bool:
    return importlib.util.find_spec("ultralytics") is not None


def _weights_for(model_id: str):
    cfg = MODEL_REGISTRY[model_id]
    if cfg["weights"].exists():
        return cfg["weights"], False
    fb = cfg.get("fallback_weights")
    if fb is not None and fb.exists():
        return fb, True
    return None, False


def model_status() -> list[dict]:
    installed = ultralytics_installed()
    out = []
    for mid, cfg in MODEL_REGISTRY.items():
        weights, is_fallback = _weights_for(mid)
        ready = installed and weights is not None and mid not in _load_errors
        reason = None
        if not installed:
            reason = "ultralytics is not installed (pip install -r requirements-ml.txt)."
        elif weights is None:
            reason = f"Weights not found: backend/weights/{cfg['weights'].name}"
        elif mid in _load_errors:
            reason = f"Failed to load weights: {_load_errors[mid]}"
        out.append({
            "id": mid,
            "name": cfg["name"],
            "description": cfg["description"],
            "ready": ready,
            "weights_file": weights.name if weights else cfg["weights"].name,
            "uses_fallback_weights": is_fallback,
            "default_preprocessing": cfg["default_preprocessing"],
            "default_sliced": cfg["default_sliced"],
            "imgsz": cfg["imgsz"],
            "reason": reason,
        })
    return out


def is_ready(model_id: str) -> bool:
    return any(m["id"] == model_id and m["ready"] for m in model_status())


def _get_model(model_id: str):
    with _lock:
        if model_id in _loaded:
            return _loaded[model_id]
        weights, _ = _weights_for(model_id)
        if weights is None:
            raise RuntimeError("weights missing")
        try:
            from ultralytics import YOLO  # imported lazily: heavy dependency
            model = YOLO(str(weights))
        except Exception as exc:  # noqa: BLE001 - surface load failure to the UI
            _load_errors[model_id] = str(exc)[:300]
            raise
        _loaded[model_id] = model
        return model


def _predict_once(model, img: np.ndarray, conf: float, imgsz: int) -> list[dict]:
    res = model.predict(img, conf=conf, imgsz=imgsz, verbose=False)[0]
    names = res.names if hasattr(res, "names") else model.names
    dets = []
    if res.boxes is None:
        return dets
    xyxy = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    clss = res.boxes.cls.cpu().numpy().astype(int)
    for box, c, k in zip(xyxy, confs, clss):
        dets.append({"class_id": int(k), "model_name": str(names.get(int(k), k)),
                     "confidence": float(c), "box": [float(v) for v in box]})
    return dets


def run_inference(model_id: str, img: np.ndarray, conf: float,
                  preprocessing: list[str] | None = None,
                  sliced: bool | None = None) -> dict:
    cfg = MODEL_REGISTRY[model_id]
    preprocessing = cfg["default_preprocessing"] if preprocessing is None else preprocessing
    sliced = cfg["default_sliced"] if sliced is None else sliced
    h, w = img.shape[:2]

    t0 = time.perf_counter()
    processed, steps = apply_pipeline(img, preprocessing)
    t_pre = (time.perf_counter() - t0) * 1000

    model = _get_model(model_id)
    t1 = time.perf_counter()
    if sliced and max(w, h) > SLICE_TILE:
        raw = []
        tiles = tile_grid(w, h, SLICE_TILE, SLICE_OVERLAP)
        for (x1, y1, x2, y2) in tiles:
            for d in _predict_once(model, processed[y1:y2, x1:x2], conf, cfg["imgsz"]):
                d["box"] = clip_box(offset_box(d["box"], x1, y1), w, h)
                raw.append(d)
        # Also run on the full frame so large defects spanning tiles are kept.
        raw.extend(_predict_once(model, processed, conf, cfg["imgsz"]))
        dets = nms(raw, 0.5)
        n_tiles = len(tiles)
    else:
        dets = _predict_once(model, processed, conf, cfg["imgsz"])
        n_tiles = 1
    t_inf = (time.perf_counter() - t1) * 1000

    out = []
    for i, d in enumerate(dets):
        code = code_for_model_name(d["model_name"], d["class_id"])
        out.append({
            "id": f"p{i}",
            "class_id": d["class_id"],
            "code": code,
            "label": CODE_TO_LABEL.get(code, d["model_name"]),
            "confidence": round(d["confidence"], 4),
            "box": [round(v, 1) for v in d["box"]],
            "size_bucket": size_bucket(d["box"]),
        })
    return {
        "detections": out,
        "processed": processed,
        "steps": steps,
        "sliced": bool(sliced and n_tiles > 1),
        "tiles": n_tiles,
        "timing": {"preprocess_ms": round(t_pre, 1), "inference_ms": round(t_inf, 1)},
    }
