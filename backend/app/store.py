"""Research data store.

Each dataset is a JSON file. A file in data/results/ (written by the
evaluation pipeline) always takes precedence over the demonstration file of
the same name in data/demo/. The response tells the frontend which source it
came from so the UI can label it honestly.
"""
from __future__ import annotations

import json
from functools import lru_cache

from .config import DEMO_DIR, RESULTS_DIR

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


@lru_cache(maxsize=None)
def _load_cached(name: str, mtime_key: tuple):
    results = RESULTS_DIR / f"{name}.json"
    if results.exists():
        payload = _read(results)
        source = payload.get("meta", {}).get("source", "experimental")
        if source == "demo":  # never let a results file masquerade as demo or vice-versa
            source = "experimental"
    else:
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
        out[name] = "experimental" if (RESULTS_DIR / f"{name}.json").exists() else (
            "demo" if (DEMO_DIR / f"{name}.json").exists() else "missing")
        if out[name] == "experimental":
            try:
                src = _read(RESULTS_DIR / f"{name}.json").get("meta", {}).get("source")
                if src == "dataset":
                    out[name] = "dataset"
            except (OSError, json.JSONDecodeError):
                out[name] = "invalid"
    return out


def find_sample(sample_id: str) -> dict | None:
    try:
        data = load("samples")["data"] or []
    except (KeyError, FileNotFoundError):
        return None
    return next((s for s in data if s.get("id") == sample_id), None)
