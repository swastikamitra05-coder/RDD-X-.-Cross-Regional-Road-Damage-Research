# Integrating the dataset, trained model and real results

All commands are run from `backend/` with the virtual environment active.

## 0. Install the ML dependencies

```bash
# With an NVIDIA GPU, first install the matching CUDA build of torch: https://pytorch.org/get-started/locally/
pip install -r requirements-ml.txt
```

## 1. Get RDD2022

Download RDD2022 from the official source listed in Arya et al. (2022), arXiv:2209.08538, and extract it so that it looks like:

```
D:/datasets/RDD2022/
  India/train/images/*.jpg           India/train/annotations/xmls/*.xml
  Japan/...  Czech/...  Norway/...  United_States/...  China_MotorBike/...  (China_Drone/...)
```

The dataset is large; keep it **outside** the repository.

## 2. Dataset statistics (real, no model needed)

```bash
python scripts/dataset_stats.py --rdd-root D:/datasets/RDD2022
```

This writes `data/results/dataset_stats.json`. The Cross-Country and Small Damage pages then show real per-country image, instance and size counts, badged *Computed from RDD2022*.

## 3. Prepare per-country YOLO splits

```bash
python scripts/prepare_rdd2022.py --rdd-root D:/datasets/RDD2022 --out ../datasets/rdd2022_yolo \
    --train-countries Japan India Czech
```

- Creates a seeded 80/20 train/val split **per country** (RDD2022 test labels are not public).
- Writes `data_japan_india_czech.yaml` for Ultralytics.
- To change the generalisation protocol, change `--train-countries`.

## 4. Train

```bash
python scripts/train.py --data ../datasets/rdd2022_yolo/data_japan_india_czech.yaml --model yolov8n.pt --epochs 100 --name baseline
```

Copy the weights into place:

```
runs/detect/baseline/weights/best.pt  ->  backend/weights/baseline.pt
```

Optionally train a second model (e.g. with CLAHE-preprocessed images or a higher `--imgsz`) and save it as `backend/weights/improved.pt`. If `improved.pt` is absent, the "Scale-aware YOLO" entry applies the scale-aware pipeline (CLAHE + tiled inference) to `baseline.pt`.

Model settings (file names, default preprocessing, tiling, input size) live in `backend/app/config.py` → `MODEL_REGISTRY`.

**Class order matters.** The model must use the class order `0:D00 1:D10 2:D20 3:D40` (`backend/cv/classes.py`). `prepare_rdd2022.py` already writes this order. A model with any other classes or order is reported as not ready.

## 5. Restart the API

The header pill switches from *Demo mode* to *Model connected*. The Detection Lab and Battle Arena now return real predictions. The tiled-inference option becomes available.

## 6. Evaluate and publish results to the dashboard

```bash
python scripts/evaluate.py --data ../datasets/rdd2022_yolo --train-countries Japan India Czech \
    --models baseline improved --export-failures 20
```

This writes to `data/results/`:

| File | Page |
|---|---|
| `countries.json` | Cross-Country Comparison |
| `size_analysis.json` | Small Damage Intelligence |
| `experiments.json` | Experiment Playground and Arena (dataset-level comparison) |
| `failures.json` + images in `samples/failures/` | Failure Gallery |

Then:

1. **Review the failures.** Each exported case has `"cause": "unreviewed"` and an empty `explanation`. Edit `data/results/failures.json` to set `cause` (`small_object`, `shadow`, `road_marking`, `low_light`, `repair_patch`, `class_confusion`, `fragmented`), an `explanation` and a `suggested_fix`. Delete uninformative cases.
2. **Annotate experiments.** Add a plain-language `summary`, plus `epochs` and `batch`, to each entry in `data/results/experiments.json`. Re-running `evaluate.py` with a different `--experiment-id` adds entries instead of overwriting them.

The dashboard reloads files on change; no restart is needed.

Only the fields named above (plus `name`, `title` and `notes`) may be edited by hand. If a measurement is changed, or an entry is typed in, the website goes back to the labelled demonstration data and the API log says why. Re-run the script instead.

## Reverting to demonstration mode

Delete or move files out of `data/results/` and `weights/`. The demo data in `data/demo/` is never modified by the pipeline. Regenerate the synthetic samples with `python scripts/generate_demo_samples.py`.
