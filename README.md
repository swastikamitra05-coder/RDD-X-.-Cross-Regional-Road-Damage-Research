# RDD-X: Cross-Regional Road Damage Research Platform

Research platform for the undergraduate project **"Cross-Regional Generalisation of Small Road Damage Detection Using Deep Learning"**, based on the RDD2022 dataset.

It combines a research dashboard (React), a computer-vision API (FastAPI + OpenCV, with optional YOLO inference) and scripts for preparing data, training and evaluating models.

> **Project status:** the platform and pipeline code are in place, but **no model has been trained and no experiments have been completed yet**. Every performance figure currently shown in the dashboard is hand-authored demonstration data. Do not cite it.

## Research question

> How well do deep-learning road damage detectors generalise to countries not seen during training, particularly for small defects, and does scale-aware image processing improve their performance?

- **RQ1, cross-regional generalisation:** how large is the performance drop from training countries to unseen countries?
- **RQ2, small-object detection:** are small defects disproportionately missed, and is this worse on unseen countries?
- **RQ3, scale-aware processing:** do contrast enhancement and tiled inference improve small-defect recall, and at what cost in precision and speed?

### Objectives

1. Prepare reproducible per-country splits of RDD2022 in YOLO format.
2. Train a baseline YOLO detector on a subset of countries.
3. Evaluate on held-out data from every country, separating training and unseen countries.
4. Stratify recall by object size and damage class.
5. Implement and evaluate scale-aware processing (CLAHE, sharpening, tiled inference).
6. Collect, categorise and explain systematic failure cases.

## Implementation status

| Component | Status |
|---|---|
| Dashboard (8 pages, "Variant D" design) | Implemented |
| Frontend-only demo mode | Implemented |
| API: upload validation, OpenCV preprocessing, image-quality analysis | Implemented, with automated tests |
| Metrics: IoU matching, AP, size-stratified recall | Implemented, with automated tests |
| YOLO inference service, including tiled inference | Code written; not yet run with trained weights |
| Dataset statistics, preparation, training and evaluation scripts | Code written; not yet run on RDD2022 |
| Trained baseline and improved models | **Planned** |
| Cross-country, small-object and ablation experiments | **Planned** |
| Reviewed failure cases from real predictions | **Planned** |

### Honest-data policy

- Charts and tables show a **source badge**: *Demonstration data*, *Experimental result* or *Computed from RDD2022*.
- Demonstration values live in `backend/data/demo/`. A file written by the pipeline to `backend/data/results/` replaces the demo file of the same name.
- Without a trained model, uploads get real preprocessing and quality analysis, but the app **never invents predictions**. The bundled sample images are synthetic scenes with illustrative boxes.

## Dataset: RDD2022

RDD2022 (Arya et al., 2022, [arXiv:2209.08538](https://arxiv.org/abs/2209.08538)) contains 47,420 road images from India, Japan, the Czech Republic, Norway, the United States and China, with more than 55,000 annotated damage instances. This project uses four classes:

| Code | Damage type |
|---|---|
| D00 | Longitudinal crack |
| D10 | Transverse crack |
| D20 | Alligator crack |
| D40 | Pothole |

**The dataset is not included in this repository.** Download it from the official source and keep it outside the project folder. Only its training portion has public labels, so the preparation script makes a seeded 80/20 split within each country.

## Technology stack

| Layer | Tools |
|---|---|
| Frontend | React 19, Vite 8, React Router, Recharts, Motion, d3-geo |
| Backend | Python, FastAPI, Uvicorn |
| Image processing | OpenCV, NumPy |
| Detection (optional install) | PyTorch, Ultralytics YOLO |
| Tests | pytest |

## Architecture

```
React dashboard ──/api, /static──▶ FastAPI (backend/app)
                                    ├─ store.py     demo or real result files
                                    ├─ detector.py  YOLO inference, if weights exist
                                    └─ backend/cv   preprocessing, tiling, metrics
                                             ▲
Research scripts (backend/scripts) ──────────┘  same code as the API
```

```
RoadDamageResearch/
├── backend/
│   ├── app/             FastAPI app: config, routes, data store, detector
│   ├── cv/              Preprocessing, tiling, size buckets, metrics, RDD parsing
│   ├── scripts/         Dataset statistics, preparation, training, evaluation, demo generator
│   ├── data/demo/       Labelled demonstration data (do not cite)
│   ├── data/results/    Real pipeline outputs (none yet)
│   ├── samples/         Synthetic sample images
│   ├── weights/         Trained weights go here (git-ignored)
│   └── tests/
├── frontend/
│   ├── src/             api, components, pages, styles, utils
│   ├── public/demo/     Copies of the demo data for the frontend-only site
│   └── vercel.json      Page routing for Vercel
├── design-variants/     variant-d.html, the design reference for the dashboard
└── docs/                ARCHITECTURE.md, INTEGRATION.md
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for API endpoints, result schemas and design decisions.

## Installation and setup

Requirements: **Python 3.10+** and **Node.js 22.12+ (22.x)**.

### 1. Backend

```bash
cd backend
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# macOS / Linux:       source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Frontend

```bash
cd frontend
npm ci
```

## Running the application

Use two terminals.

```bash
# Terminal 1, from backend/ with the virtual environment active
uvicorn app.main:app --reload --port 8000
```

```bash
# Terminal 2, from frontend/
npm run dev
```

Open http://localhost:5173. Vite forwards `/api` and `/static` to the backend. Interactive API docs are at http://127.0.0.1:8000/docs.

**Single-server option:** run `npm run build` in `frontend/`, then start Uvicorn without `--reload` and open http://127.0.0.1:8000. FastAPI serves the built dashboard and the API together.

### Configuration (optional)

No secrets or API keys are needed. The optional settings are listed in [backend/.env.example](backend/.env.example) and [frontend/.env.example](frontend/.env.example). Set them as environment variables in the terminal; `.env` files are not loaded automatically, except that Vite also reads `VITE_DEMO_ONLY` from `frontend/.env.local`.

### Frontend-only demo (for example, on Vercel)

With `VITE_DEMO_ONLY=true`, the site runs without FastAPI. It shows the bundled demonstration data and synthetic images. Uploads, image processing and inference are turned off, and no API requests are made.

| Vercel setting | Value |
|---|---|
| Root Directory | `frontend` |
| Framework Preset | Vite (output `dist`; the build command comes from `frontend/vercel.json`) |
| Environment variable | None needed: demo mode is on by default for production and preview builds |

To connect a backend later, set `VITE_DEMO_ONLY` to `false` in Vercel. The variable is read at build time, so redeploy after changing it. If the backend demo files change, run `npm run demo:sync` in `frontend/` to update the copies.

### Tests

```bash
cd backend
python -m pytest

cd ../frontend
npm test
```

## Running the research pipeline

The full workflow is in [docs/INTEGRATION.md](docs/INTEGRATION.md). In short, from `backend/`:

1. `pip install -r requirements-ml.txt`
2. `python scripts/dataset_stats.py ...` computes real dataset statistics.
3. `python scripts/prepare_rdd2022.py ...` creates per-country YOLO splits.
4. `python scripts/train.py ...` trains a model; copy `best.pt` to `weights/baseline.pt`.
5. `python scripts/evaluate.py ...` writes results that replace the demonstration data.

## Limitations

- There are no experimental results yet, so none of the research questions has been answered.
- RDD2022 samples particular routes and devices. Scores reflect model transfer, not a country's infrastructure quality.
- Country differences are entangled with camera type, resolution and viewpoint, so a drop cannot be attributed to geography alone.
- Test labels are not public, so evaluation uses a held-out part of the training data.
- Absolute pixel-size thresholds interact with image resolution; conclusions should be checked with relative thresholds.
- Annotation conventions vary, and some crack classes are ambiguous.

## Future work

- Compute RDD2022 statistics and prepare the per-country splits.
- Train the baseline, then evaluate it on training and unseen countries.
- Run the ablation of CLAHE, input resolution and tiled inference.
- Replace the demonstration data with reviewed experimental results.
- Review and explain real failure cases.

## Reference

Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., & Sekimoto, Y. (2022). *RDD2022: A multi-national image dataset for automatic road damage detection.* arXiv:2209.08538.
