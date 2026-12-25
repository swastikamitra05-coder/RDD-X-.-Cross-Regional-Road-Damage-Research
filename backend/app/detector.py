"""Model inference service.

Real inference requires:
  1. `pip install -r requirements-ml.txt` (ultralytics + torch), and
  2. trained weights at the paths in config.MODEL_REGISTRY.

A model counts as ready only after its weights have loaded, its classes match the four
RDD2022 classes, and it has passed a test run.
If anything is missing or broken the API reports `mode: "demo"` and NEVER invents
predictions for user-uploaded images.
"""
from __future__ import annotations

import importlib.util
import logging
import pickle
import threading
import time
import zipfile

import numpy as np

from cv.classes import CLASSES, CODE_TO_LABEL, code_for_model_name
from cv.preprocess import apply_pipeline
from cv.sizes import size_bucket
from cv.slicing import clip_box, nms, offset_box, tile_grid

from .config import MODEL_REGISTRY, SLICE_OVERLAP, SLICE_TILE

log = logging.getLogger(__name__)
_lock = threading.Lock()          # one load at a time
_predict_lock = threading.Lock()  # a YOLO model must not be used by two threads at once
# Keyed by weights file version, so replacing the file triggers a new load.
_loaded: dict[tuple, object] = {}
# version -> (time of the next attempt, reason shown to visitors)
_failed: dict[tuple, tuple[float, str]] = {}
RETRY_RESOURCE_S = 30    # out of memory, file busy: likely to pass
RETRY_UNKNOWN_S = 300    # unclear cause: try again, but not on every request


class WrongClassesError(ValueError):
    """The model was not trained on the four RDD2022 classes in the expected order."""


# These cannot succeed until the weights file is replaced.
_PERMANENT = (WrongClassesError, pickle.UnpicklingError, EOFError, zipfile.BadZipFile)


def is_resource_error(exc: BaseException) -> bool:
    """True for temporary shortages (memory, busy files) rather than a faulty model."""
    text = str(exc).lower()
    return isinstance(exc, (MemoryError, OSError)) or any(
        s in text for s in ("out of memory", "not enough memory", "insufficient memory"))


def _check_classes(names) -> None:
    """The model's class IDs and names must be exactly those in cv/classes.py."""
    def clean(text):
        return str(text).strip().lower().replace("_", " ").replace("-", " ")
    try:
        found = {int(k): clean(v) for k, v in names.items()}
    except (AttributeError, TypeError, ValueError):
        found = {}
    if set(found) != {c["id"] for c in CLASSES} or any(
            found[c["id"]] not in (clean(c["code"]), clean(c["label"])) for c in CLASSES):
        raise WrongClassesError(f"unexpected model classes: {str(names)[:200]}")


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


def _file_version(weights) -> tuple:
    st = weights.stat()
    return str(weights), st.st_mtime_ns, st.st_size


def _load(weights, imgsz: int) -> tuple[object | None, str | None]:
    """Return (model, None), or (None, reason) if this weights file cannot be used now."""
    try:
        version = _file_version(weights)
    except OSError:
        return None, f"The weights file {weights.name} cannot be read."
    with _lock:
        if version in _loaded:
            return _loaded[version], None
        retry_at, reason = _failed.get(version, (0.0, ""))
        if time.monotonic() < retry_at:
            return None, reason
        try:
            from ultralytics import YOLO  # imported lazily: heavy dependency
            model = YOLO(str(weights))
            _check_classes(model.names)
            # A file can load and still not run, so try one blank image.
            _predict_once(model, np.zeros((64, 64, 3), np.uint8), 0.25, imgsz)
        except Exception as exc:  # noqa: BLE001 - any failure means "not usable now"
            log.exception("Could not load model weights %s", weights)
            _forget(version[0])
            if isinstance(exc, WrongClassesError):
                reason = (f"The model in {weights.name} does not have the four RDD2022 damage "
                          "classes in the expected order.")
            else:
                reason = f"The weights file {weights.name} could not be loaded. See the server log."
            wait = float("inf") if isinstance(exc, _PERMANENT) else (
                RETRY_RESOURCE_S if is_resource_error(exc) else RETRY_UNKNOWN_S)
            _failed[version] = (time.monotonic() + wait, reason)
            return None, reason
        _forget(version[0])
        _loaded[version] = model
        return model, None


def _forget(path: str) -> None:
    """Drop what is remembered about earlier versions of this file."""
    for known in (_loaded, _failed):
        for old in [v for v in known if v[0] == path]:
            del known[old]


def model_status() -> list[dict]:
    installed = ultralytics_installed()
    out = []
    for mid, cfg in MODEL_REGISTRY.items():
        weights, is_fallback = _weights_for(mid)
        model, reason = _load(weights, cfg["imgsz"]) if installed and weights else (None, None)
        if not installed:
            reason = "ultralytics is not installed (pip install -r requirements-ml.txt)."
        elif weights is None:
            reason = f"Weights not found: backend/weights/{cfg['weights'].name}"
        out.append({
            "id": mid,
            "name": cfg["name"],
            "description": cfg["description"],
            "ready": model is not None,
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
    weights, _ = _weights_for(model_id)
    model = _load(weights, MODEL_REGISTRY[model_id]["imgsz"])[0] if weights is not None else None
    if model is None:
        raise RuntimeError(f"model '{model_id}' is not available")
    return model


def _predict_once(model, img: np.ndarray, conf: float, imgsz: int) -> list[dict]:
    with _predict_lock:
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
