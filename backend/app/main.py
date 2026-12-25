"""FastAPI application: research data + image processing / inference API.

Run (from backend/):  uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations

import base64
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from cv.classes import CLASSES, CODE_TO_LABEL, COUNTRIES
from cv.preprocess import STEPS, apply_pipeline, image_quality
from cv.sizes import BUCKETS, describe_thresholds, size_bucket

from . import detector, store
from .config import (ALLOWED_EXTENSIONS, ALLOWED_MIME, CORS_ORIGINS, DEFAULT_CONFIDENCE,
                     FRONTEND_DIST, MAX_IMAGE_SIDE, MAX_UPLOAD_BYTES, MAX_UPLOAD_MB,
                     MIN_IMAGE_SIDE, MODEL_REGISTRY, SAMPLES_DIR)

app = FastAPI(title="Road Damage Research API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS,
                   allow_methods=["GET", "POST"], allow_headers=["*"])
app.mount("/static/samples", StaticFiles(directory=SAMPLES_DIR), name="samples")


# --------------------------------------------------------------------------- helpers
async def read_image(file: UploadFile) -> tuple[np.ndarray, int]:
    """Validate extension, MIME type, size and real image content."""
    name = file.filename or ""
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(415, f"Unsupported file type '{ext or 'none'}'. "
                                 f"Use JPG, PNG or WebP.")
    if file.content_type and file.content_type not in ALLOWED_MIME:
        raise HTTPException(415, f"Unsupported content type '{file.content_type}'.")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB.")
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "The file could not be decoded as an image.")
    h, w = img.shape[:2]
    if max(h, w) > MAX_IMAGE_SIDE or min(h, w) < MIN_IMAGE_SIDE:
        raise HTTPException(400, f"Image dimensions {w}x{h} are outside the supported "
                                 f"range ({MIN_IMAGE_SIDE}-{MAX_IMAGE_SIDE} px).")
    return img, len(data)


def to_data_url(img: np.ndarray, max_side: int = 1280) -> str:
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise HTTPException(500, "Failed to encode preview image.")
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def parse_steps(preprocessing: str | None) -> list[str] | None:
    if preprocessing is None:
        return None
    steps = [s.strip() for s in preprocessing.split(",") if s.strip()]
    bad = [s for s in steps if s not in STEPS]
    if bad:
        raise HTTPException(422, f"Unknown preprocessing step(s): {', '.join(bad)}")
    return steps


def summarise(dets: list[dict]) -> dict:
    return {
        "total": len(dets),
        "by_class": dict(Counter(d["code"] for d in dets)),
        "by_size": {b: sum(1 for d in dets if d["size_bucket"] == b) for b in BUCKETS},
        "mean_confidence": round(float(np.mean([d["confidence"] for d in dets])), 3)
        if dets else None,
    }


def demo_annotations(sample: dict, key: str) -> list[dict]:
    out = []
    for i, d in enumerate(sample.get(key, [])):
        out.append({**d, "id": d.get("id", f"{key}{i}"),
                    "label": CODE_TO_LABEL.get(d["code"], d["code"]),
                    "size_bucket": size_bucket(d["box"])})
    return out


def validate_conf(confidence: float) -> float:
    if not 0.01 <= confidence <= 0.99:
        raise HTTPException(422, "confidence must be between 0.01 and 0.99")
    return confidence


# --------------------------------------------------------------------------- meta
@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/status")
def status():
    models = detector.model_status()
    return {
        "mode": "model" if any(m["ready"] for m in models) else "demo",
        "ultralytics_installed": detector.ultralytics_installed(),
        "models": models,
        "data_sources": store.sources(),
        "preprocessing_steps": [{"id": k, "label": v["label"], "description": v["description"]}
                                for k, v in STEPS.items()],
        "classes": CLASSES,
        "countries": COUNTRIES,
        "size_thresholds": describe_thresholds(),
        "upload": {"max_mb": MAX_UPLOAD_MB, "extensions": sorted(ALLOWED_EXTENSIONS)},
    }


@app.get("/api/data/{name}")
def get_dataset(name: str):
    try:
        return store.load(name)
    except KeyError:
        raise HTTPException(404, f"Unknown dataset '{name}'.")
    except FileNotFoundError:
        raise HTTPException(404, f"No data available for '{name}'.")
    except ValueError as exc:  # malformed JSON
        raise HTTPException(500, f"Dataset '{name}' is not valid JSON: {exc}")


# --------------------------------------------------------------------------- inference
@app.post("/api/detect")
async def detect(
    file: UploadFile = File(...),
    model_id: str = Form("improved"),
    confidence: float = Form(DEFAULT_CONFIDENCE),
    preprocessing: str | None = Form(None),
    sliced: bool | None = Form(None),
    sample_id: str | None = Form(None),
):
    if model_id not in MODEL_REGISTRY:
        raise HTTPException(422, f"Unknown model '{model_id}'.")
    validate_conf(confidence)
    steps = parse_steps(preprocessing)
    t0 = time.perf_counter()
    img, nbytes = await read_image(file)
    h, w = img.shape[:2]
    base = {
        "image": {"filename": file.filename, "width": w, "height": h, "bytes": nbytes},
        "image_analysis": image_quality(img),
        "model": next(m for m in detector.model_status() if m["id"] == model_id),
        "confidence_threshold": confidence,
    }

    if detector.is_ready(model_id):
        try:
            r = detector.run_inference(model_id, img, confidence, steps, sliced)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(500, f"Inference failed: {str(exc)[:300]}")
        return {**base, "mode": "model", "illustrative": False,
                "preprocessing": {"steps": r["steps"], "preview": to_data_url(r["processed"]),
                                  "sliced": r["sliced"], "tiles": r["tiles"]},
                "detections": r["detections"], "summary": summarise(r["detections"]),
                "timing": {**r["timing"],
                           "total_ms": round((time.perf_counter() - t0) * 1000, 1)},
                "message": None}

    # ---- Demonstration mode: real preprocessing, no invented predictions ----
    eff_steps = steps if steps is not None else MODEL_REGISTRY[model_id]["default_preprocessing"]
    t1 = time.perf_counter()
    processed, log = apply_pipeline(img, eff_steps)
    t_pre = round((time.perf_counter() - t1) * 1000, 1)
    sample = store.find_sample(sample_id) if sample_id else None
    if sample:
        dets = [d for d in demo_annotations(sample, f"pred_{model_id}")
                if d["confidence"] >= confidence]
        msg = ("Demonstration mode: boxes are pre-authored illustrative annotations for this "
               "synthetic sample image. They are NOT output from a trained model.")
    else:
        dets = []
        msg = ("Demonstration mode: no trained model is connected, so no damage predictions "
               "are shown. Image preprocessing and quality analysis above are real. "
               "See docs/INTEGRATION.md to connect trained weights.")
    return {**base, "mode": "demo", "illustrative": bool(sample),
            "preprocessing": {"steps": log, "preview": to_data_url(processed),
                              "sliced": False, "tiles": 1},
            "detections": dets, "summary": summarise(dets),
            "ground_truth": demo_annotations(sample, "ground_truth") if sample else None,
            "timing": {"preprocess_ms": t_pre, "inference_ms": None,
                       "total_ms": round((time.perf_counter() - t0) * 1000, 1)},
            "message": msg}


@app.post("/api/compare")
async def compare(
    file: UploadFile = File(...),
    confidence: float = Form(DEFAULT_CONFIDENCE),
    sample_id: str | None = Form(None),
):
    """Run baseline and improved models on the same image."""
    validate_conf(confidence)
    img, nbytes = await read_image(file)
    h, w = img.shape[:2]
    sample = store.find_sample(sample_id) if sample_id else None
    base = {"image": {"filename": file.filename, "width": w, "height": h, "bytes": nbytes},
            "confidence_threshold": confidence}

    if detector.is_ready("baseline") and detector.is_ready("improved"):
        runs = {}
        for mid in ("baseline", "improved"):
            try:
                r = detector.run_inference(mid, img, confidence)
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(500, f"Inference failed for {mid}: {str(exc)[:300]}")
            runs[mid] = {"detections": r["detections"], "timing": r["timing"],
                         "summary": summarise(r["detections"]), "sliced": r["sliced"],
                         "preprocessing": [s["name"] for s in r["steps"]]}
        # Ground truth is only known for bundled samples with annotations.
        gt = demo_annotations(sample, "ground_truth") if sample else None
        return {**base, "mode": "model", "illustrative": False, "runs": runs,
                "ground_truth": gt, "message": None}

    if sample:
        runs = {}
        for mid in ("baseline", "improved"):
            dets = [d for d in demo_annotations(sample, f"pred_{mid}")
                    if d["confidence"] >= confidence]
            runs[mid] = {"detections": dets, "timing": None, "summary": summarise(dets),
                         "sliced": mid == "improved", "preprocessing": []}
        return {**base, "mode": "demo", "illustrative": True, "runs": runs,
                "ground_truth": demo_annotations(sample, "ground_truth"),
                "message": "Demonstration mode: illustrative annotations on a synthetic "
                           "image, not model output."}
    return {**base, "mode": "demo", "illustrative": False, "runs": None, "ground_truth": None,
            "message": "Both the baseline and improved models must be connected to compare "
                       "predictions on an uploaded image. Choose a sample image to see a "
                       "labelled demonstration."}


# --------------------------------------------------------------------------- SPA
if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(404)
        candidate = (FRONTEND_DIST / full_path).resolve()
        if full_path and candidate.is_file() and FRONTEND_DIST.resolve() in candidate.parents:
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
