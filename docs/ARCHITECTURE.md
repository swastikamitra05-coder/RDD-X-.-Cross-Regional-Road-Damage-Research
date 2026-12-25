# Architecture

```
 Browser (React SPA)                      FastAPI (backend/app)                   Research pipeline (backend/scripts)
 ───────────────────                      ─────────────────────                   ───────────────────────────────────
 pages/*  ──fetch /api/data/{name}──▶     store.py ── results/{name}.json ◀────── evaluate.py / dataset_stats.py
                                                   └─ demo/{name}.json (fallback)
 DetectionLab ──POST /api/detect──▶       main.py ─ validate upload ─▶ cv.preprocess ─▶ detector.py ─▶ Ultralytics YOLO
 BattleArena  ──POST /api/compare─▶                                     cv.slicing (tiles + NMS)        (weights/*.pt)
                                                                                    ▲
                                          cv/  (shared library) ───────────────────┘ also imported by the scripts
```

## Key design decisions

1. **One inference code path.** `scripts/evaluate.py` calls the same `app.detector.run_inference` as the website, so the preprocessing and tiling a visitor sees are exactly what was evaluated.
2. **One matching rule.** IoU ≥ 0.5, class-aware, greedy by confidence. It is implemented in `backend/cv/metrics.py` and mirrored in `frontend/src/utils/boxes.js` for live TP/FP/FN highlighting.
3. **Data provenance is structural, not cosmetic.** `store.load()` returns `source: demo | experimental | dataset` with every payload, and the UI renders a badge from that field. A results file is shown as real only if `evaluate.py` or `dataset_stats.py` wrote it: they add a `meta.provenance` record with the script, settings, weights fingerprint and a SHA-256 of the measurements (`app/provenance.py`). Files that are empty, incomplete, demo-derived, unrecorded or changed afterwards are ignored, the reason is logged, and the labelled demo data is shown. This catches mistakes. It does not prove authenticity, because anyone who can edit the file can also recompute the record.
4. **Graceful degradation.** Without `ultralytics` or weights, the API reports `mode: "demo"`. Uploads still get real preprocessing and quality analysis, and the prediction list stays empty.
5. **No external services or secrets.** The world map is drawn locally from the `world-atlas` package; fonts come from Google Fonts with system-font fallbacks.

## API

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | Liveness |
| GET | `/api/status` | Mode, model readiness (+ reason), data sources, preprocessing steps, classes, countries, upload limits |
| GET | `/api/data/{name}` | `countries`, `size_analysis`, `experiments`, `failures`, `samples`, `dataset_stats` |
| POST | `/api/detect` | multipart: `file`, `model_id`, `confidence`, `preprocessing` (comma list), `sliced`, `sample_id` |
| POST | `/api/compare` | multipart: `file`, `confidence`, `sample_id`. Runs baseline and improved models |

Upload validation: size (default 10 MB, `RDR_MAX_UPLOAD_MB`, checked before the form is read), extension and MIME type (JPG/PNG/WebP), dimensions read from the file header (32–6000 px and at most 25 megapixels), at most 50 JPEG scans (each scan costs a pass over the whole picture), then a real decode with OpenCV. The header check and decode run in a worker thread.

Misuse protection (`app/limits.py`): POST requests are limited per visitor (default 30 per minute, reply `429`). Image work runs in 2 worker threads with up to 8 requests waiting (reply `503` when full). Counters are in memory and per server process. Forwarding headers are ignored unless `RDR_TRUSTED_IP_HEADER` names one that the proxy overwrites; a request carrying that header twice is refused (`400`). All limits are listed in `backend/.env.example`.

`sample_id` returns the illustrative boxes only when the uploaded file is exactly that bundled sample. Otherwise the image is treated as an ordinary upload.

A model is reported as `ready` only after its weights have loaded, its class IDs and names match `cv/classes.py`, and it has passed a test run. Corrupt files and wrong classes are not retried until the file changes. Memory or file-access problems are retried after 30 seconds, unclear errors after 5 minutes. A failed prediction never disables a loaded model.

## Result file schemas

The demo files in `backend/data/demo/` are the reference examples. Each file is `{"meta": {...}, "data": ...}`.

- **countries**: `data.protocol {train_countries, unseen_countries, description}`, `data.models {id: name}`, `data.countries[] {name, iso_numeric, role: train|unseen, test_images, metrics {model_id: {map50, precision, recall, small_recall}}}`
- **size_analysis**: `data.models {id: {name, by_size {small|medium|large: {gt, detected, missed, recall, ap50}}}}`, `data.class_size_recall {model: {D00: {small, medium, large}}}`, `data.country_small_recall {model: {country: value}}`
- **experiments**: `data[] {id, name, status, model, preprocessing[], inference, input_size, epochs, batch, train_countries[], eval_split, metrics {precision, recall, map50, map50_95, small_recall, inference_ms}, summary, notes}`
- **failures**: `data[] {id, title, image, width, height, type, cause, model, country, ground_truth[], predictions[], highlight {gt[], pred[]}, explanation, suggested_fix}`
- **dataset_stats**: `data.countries[] {name, images, instances, by_class, by_size}` (or `data: null` if not computed)

## Suggested team split (4 people)

| Role | Owns |
|---|---|
| Data & evaluation | `scripts/prepare_rdd2022.py`, `scripts/dataset_stats.py`, `scripts/evaluate.py`, `cv/metrics.py` |
| Modelling | `scripts/train.py`, `cv/preprocess.py`, `cv/slicing.py`, weights, experiment registry |
| Backend / API | `app/` (validation, detector service, endpoints), tests |
| Frontend & communication | `frontend/`, failure-case curation (causes and explanations), methodology text |
