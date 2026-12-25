"""Research data store.

Each dataset is a JSON file. A file in data/results/ (written by the
evaluation pipeline) always takes precedence over the demonstration file of
the same name in data/demo/. The response tells the frontend which source it
came from so the UI can label it honestly.
"""
from __future__ import annotations

import hashlib
import json
import logging
from functools import lru_cache
from pathlib import Path

from . import provenance
from .config import DEMO_DIR, RESULTS_DIR, SAMPLES_DIR

log = logging.getLogger(__name__)

DATASETS = {
    "countries": "Cross-country model performance",
    "size_analysis": "Size-stratified detection statistics",
    "experiments": "Experiment registry and metrics",
    "failures": "Failure cases (false positives / negatives)",
    "samples": "Sample images with annotations",
    "dataset_stats": "RDD2022 dataset statistics",
}

SOURCE_LABELS = {
    "demo": "Demonstration data",
    "experimental": "Experimental result",
    "dataset": "Computed from RDD2022",
}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _real_source(name: str, payload) -> str | None:
    """Source of a results file, or None if it must not be presented as real results."""
    if not isinstance(payload, dict) or not isinstance(payload.get("meta", {}), dict):
        raise ValueError("unexpected structure")
    demo = DEMO_DIR / f"{name}.json"
    reason = provenance.problem(name, payload, _read(demo).get("data") if demo.exists() else None)
    if reason:
        log.warning("Ignoring data/results/%s.json: %s.", name, reason)
        return None
    return payload["meta"]["source"]


@lru_cache(maxsize=32)
def _load_cached(name: str, mtime_key: tuple):
    results = RESULTS_DIR / f"{name}.json"
    source = None
    if results.exists():
        payload = _read(results)
        source = _real_source(name, payload)
    if source is None:
        if not (DEMO_DIR / f"{name}.json").exists():
            raise FileNotFoundError(name)
        payload = _read(DEMO_DIR / f"{name}.json")
        source = "demo"
    return {"dataset": name, "source": source, "source_label": SOURCE_LABELS[source],
            "meta": payload.get("meta", {}), "data": payload.get("data")}


def load(name: str) -> dict:
    if name not in DATASETS:
        raise KeyError(name)
    # Cache keyed by file modification times so edits are picked up live.
    key = tuple(
        (p.stat().st_mtime if p.exists() else 0)
        for p in (RESULTS_DIR / f"{name}.json", DEMO_DIR / f"{name}.json")
    )
    if key == (0, 0):
        raise FileNotFoundError(name)
    return _load_cached(name, key)


def sources() -> dict:
    out = {}
    for name in DATASETS:
        try:
            out[name] = load(name)["source"]  # exactly what the site will show
        except FileNotFoundError:
            out[name] = "missing"
        except (OSError, ValueError):  # ValueError includes malformed JSON
            out[name] = "invalid"
    return out


def find_sample(sample_id: str) -> dict | None:
    try:
        data = load("samples")["data"] or []
    except (KeyError, OSError, ValueError):
        return None
    return next((s for s in data if s.get("id") == sample_id), None)


def matching_sample(sample_id: str | None, upload: bytes) -> dict | None:
    """The sample's annotations, only if `upload` is exactly that sample's image file."""
    sample = find_sample(sample_id) if sample_id else None
    if sample is None:
        return None
    try:
        original = (SAMPLES_DIR / Path(sample["image"]).name).read_bytes()
    except (KeyError, OSError):
        return None
    same = hashlib.sha256(original).digest() == hashlib.sha256(upload).digest()
    return sample if same else None
