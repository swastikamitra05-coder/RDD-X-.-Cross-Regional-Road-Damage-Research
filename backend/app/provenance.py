"""Where a results file came from, and whether it may be shown as real.

scripts/evaluate.py and scripts/dataset_stats.py record in `meta.provenance` which
script wrote the file, the settings and weights used, and a fingerprint (SHA-256)
of every measurement. The website shows a file as real only if that record is
present, complete and still matches the data.

This catches mistakes: copied demo data, hand-typed or edited numbers, unfinished
files. It is NOT proof of authenticity. Anyone able to edit the file can also
recompute the fingerprints; that would need signatures or independent re-runs.
"""
from __future__ import annotations

import hashlib
import json

SCHEMA = 1
# Which script may write which dataset, and the source label it earns.
WRITERS = {
    "countries": ("scripts/evaluate.py", "experimental"),
    "size_analysis": ("scripts/evaluate.py", "experimental"),
    "experiments": ("scripts/evaluate.py", "experimental"),
    "failures": ("scripts/evaluate.py", "experimental"),
    "dataset_stats": ("scripts/dataset_stats.py", "dataset"),
}
# Fields the team fills in by hand afterwards (docs/INTEGRATION.md, step 6).
EDITABLE = {
    "experiments": {"name", "summary", "notes", "epochs", "batch"},
    "failures": {"title", "cause", "explanation", "suggested_fix"},
}


def fingerprint(value) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _measured(name: str, item: dict) -> dict:
    return {k: v for k, v in item.items() if k not in EDITABLE.get(name, ())}


def record(name: str, data, run: dict, previous: dict | None = None) -> dict:
    """Build `meta.provenance`. `previous` keeps the records of entries carried over."""
    out = {"schema": SCHEMA, "generator": WRITERS[name][0]}
    if not isinstance(data, list):
        return {**out, "run": run, "sha256": fingerprint(data)}
    # One record per entry, so the team can delete entries without losing the rest.
    items = {}
    for e in data:
        sha = fingerprint(_measured(name, e))
        old = ((previous or {}).get("items") or {}).get(e["id"])
        items[e["id"]] = old if old and old["sha256"] == sha else {"sha256": sha, "run": run}
    return {**out, "items": items}


def _filled(item, *keys) -> bool:
    return isinstance(item, dict) and all(item.get(k) not in (None, "", {}, []) for k in keys)


def _complete(name: str, data) -> bool:
    if name in ("countries", "dataset_stats"):
        rows = data.get("countries") if isinstance(data, dict) else None
        keys = ("name", "test_images", "metrics") if name == "countries" else ("name", "images", "by_class")
        if not rows or not isinstance(rows, list) or not all(
                _filled(r, *keys) and r[keys[1]] > 0 for r in rows):
            return False
        return name == "dataset_stats" or all(
            _filled(m, "map50") for r in rows for m in r["metrics"].values())
    if name == "size_analysis":
        return _filled(data, "models", "class_size_recall", "country_small_recall") and all(
            sum(b["gt"] for b in m["by_size"].values()) > 0 for m in data["models"].values())
    if not isinstance(data, list) or not data:
        return False
    if name == "experiments":
        return all(_filled(e, "id", "metrics") and e.get("status") == "completed" and all(
            e["metrics"].get(k) is not None for k in ("precision", "recall", "map50")) for e in data)
    return all(_filled(e, "id", "model", "country", "image")
               and isinstance(e.get("ground_truth"), list)
               and isinstance(e.get("predictions"), list) for e in data)


def problem(name: str, payload: dict, demo) -> str | None:
    """Why this results file must not be shown as real, or None if it may be."""
    if name not in WRITERS:
        return "no script produces real results for this dataset"
    meta, data = payload.get("meta") or {}, payload.get("data")
    script, source = WRITERS[name]
    if meta.get("source") != source:
        return f"meta.source is not '{source}'"
    if not data:
        return "it contains no data"
    if data == demo:
        return "it contains the demonstration data"
    if isinstance(data, list) and isinstance(demo, list):
        demo_ids = {e.get("id") for e in demo}
        if any(isinstance(e, dict) and (e.get("status") == "illustrative" or e.get("id") in demo_ids)
               for e in data):
            return "it contains demonstration entries"
    prov = meta.get("provenance")
    if not isinstance(prov, dict) or prov.get("schema") != SCHEMA or prov.get("generator") != script:
        return f"it has no provenance record from {script}"
    try:
        complete = _complete(name, data)
    except (AttributeError, KeyError, TypeError):  # fields missing or of the wrong kind
        complete = False
    if not complete:
        return "it is incomplete"
    if isinstance(data, list):
        items = prov.get("items")
        if not isinstance(items, dict):
            return "its provenance record is incomplete"
        ids = [e["id"] for e in data]
        if len(set(map(str, ids))) != len(ids):
            return "it contains the same entry twice"
        for e in data:
            entry = items.get(str(e["id"]))
            if not _filled(entry, "sha256", "run"):
                return f"entry {e['id']!r} has no provenance record"
            if entry["sha256"] != fingerprint(_measured(name, e)):
                return f"entry {e['id']!r} was changed after it was generated"
    elif not _filled(prov, "sha256", "run"):
        return "its provenance record is incomplete"
    elif prov["sha256"] != fingerprint(data):
        return "it was changed after it was generated"
    return None
