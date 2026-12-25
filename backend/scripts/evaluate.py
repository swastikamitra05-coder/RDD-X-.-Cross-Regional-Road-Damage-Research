"""Evaluate connected models per country and write the website's result files.

This is the bridge between the experiments and the platform. It uses the
SAME inference code path as the API (app.detector.run_inference), so
preprocessing and tiled inference are identical to what the website shows.

Writes (backend/data/results/):
    countries.json       per-country P / R / mAP@0.5 / small-object recall
    size_analysis.json   size-stratified recall, per-class and per-country
    experiments.json     upserts one entry per model (--experiment-id prefix)
    failures.json        (with --export-failures N) worst images per model,
                         for the team to review and annotate with causes

Usage (from backend/, weights in backend/weights/):
    python scripts/evaluate.py --data ../datasets/rdd2022_yolo \
        --train-countries Japan India Czech --models baseline improved \
        --export-failures 20
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import detector, provenance  # noqa: E402
from app.config import DEMO_DIR, MODEL_REGISTRY, RESULTS_DIR, SAMPLES_DIR  # noqa: E402
from cv.classes import CLASSES, COUNTRIES, ID_TO_CODE  # noqa: E402
from cv.metrics import Evaluator  # noqa: E402
from cv.rdd import read_yolo_labels  # noqa: E402
from cv.sizes import BUCKETS, describe_thresholds, size_bucket  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png"}


RUN: dict = {}  # settings of this evaluation, recorded in every file it writes


def describe_run(args) -> dict:
    """What produced the numbers: settings and the exact weights files."""
    models = {}
    for mid in args.models:
        path, fallback = detector._weights_for(mid)
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(1024 * 1024):  # in parts: weights files can be large
                digest.update(chunk)
        models[mid] = {"weights_file": path.name, "uses_fallback_weights": fallback,
                       "sha256": digest.hexdigest()}
    return {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "split": args.split, "confidence": args.conf, "limit_per_country": args.limit,
            "train_countries": args.train_countries, "models": models}


def read_experiments() -> dict:
    """The existing experiments file, which must itself be a genuine results file."""
    path = RESULTS_DIR / "experiments.json"
    if not path.exists():
        return {"meta": {}, "data": []}
    payload = json.loads(path.read_text(encoding="utf-8"))
    demo = json.loads((DEMO_DIR / "experiments.json").read_text(encoding="utf-8"))["data"]
    reason = provenance.problem("experiments", payload, demo) if isinstance(payload, dict) else "not an object"
    if reason:
        raise SystemExit(f"{path} cannot be extended: {reason}. Move it elsewhere and run again.")
    return payload


def meta(desc: str) -> dict:
    return {"source": "experimental", "description": desc,
            "generated": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="output dir of prepare_rdd2022.py")
    ap.add_argument("--split", default="val")
    ap.add_argument("--models", nargs="+", default=["baseline", "improved"], choices=list(MODEL_REGISTRY))
    ap.add_argument("--train-countries", nargs="+", required=True,
                    help="folder keys used for training, e.g. Japan India Czech")
    ap.add_argument("--conf", type=float, default=0.25, help="operating threshold for P/R")
    ap.add_argument("--limit", type=int, default=0, help="max images per country (0 = all)")
    ap.add_argument("--export-failures", type=int, default=0)
    ap.add_argument("--experiment-id", default="EVAL")
    args = ap.parse_args()

    for mid in args.models:
        if not detector.is_ready(mid):
            st = next(m for m in detector.model_status() if m["id"] == mid)
            raise SystemExit(f"Model '{mid}' is not ready: {st['reason']}")

    read_experiments()  # stop now rather than after a long evaluation
    RUN.update(describe_run(args))

    countries_out, failures = [], []
    overall = {m: Evaluator(len(CLASSES)) for m in args.models}
    country_small = {m: {} for m in args.models}
    timing = {m: [] for m in args.models}

    for c in COUNTRIES:
        img_dir = args.data / c["key"] / "images" / args.split
        lbl_dir = args.data / c["key"] / "labels" / args.split
        if not img_dir.exists():
            print(f"  ! {c['key']}: {img_dir} missing, skipped")
            continue
        images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
        if args.limit:
            images = images[:args.limit]
        per_model = {}
        for mid in args.models:
            ev = Evaluator(len(CLASSES))
            worst = []
            for ip in images:
                img = cv2.imread(str(ip))
                if img is None:
                    continue
                h, w = img.shape[:2]
                gts = read_yolo_labels(lbl_dir / f"{ip.stem}.txt", w, h)
                t0 = time.perf_counter()
                # conf 0.001 so AP is computed over the full PR curve.
                r = detector.run_inference(mid, img, 0.001)
                timing[mid].append((time.perf_counter() - t0) * 1000)
                preds = r["detections"]
                m = ev.add(preds, gts, (w, h), conf_thr=args.conf)
                overall[mid].add(preds, gts, (w, h), conf_thr=args.conf)
                if args.export_failures and (m["fp"] or m["fn"]):
                    kept = [p for p in preds if p["confidence"] >= args.conf]
                    worst.append((len(m["fp"]) + len(m["fn"]), ip, w, h, gts, kept, m))
            s = ev.summary()
            per_model[mid] = {"map50": s["map50"], "precision": s["precision"],
                              "recall": s["recall"], "small_recall": s["by_size"]["small"]["recall"]}
            country_small[mid][c["name"]] = s["by_size"]["small"]["recall"]
            print(f"{c['name']:<15} {mid:<9} mAP50={s['map50']} P={s['precision']} R={s['recall']}")
            for _, ip, w, h, gts, kept, m in sorted(worst, key=lambda t: -t[0])[:args.export_failures]:
                failures.append(export_failure(ip, w, h, gts, kept, m, mid, c["name"]))
        countries_out.append({
            "name": c["name"], "iso_numeric": c["iso_numeric"], "iso3": c["iso3"],
            "role": "train" if c["key"] in args.train_countries else "unseen",
            "test_images": len(images), "metrics": per_model})

    names = {m: MODEL_REGISTRY[m]["name"] for m in args.models}
    train_names = [c["name"] for c in COUNTRIES if c["key"] in args.train_countries]
    write("countries", meta("Per-country evaluation on held-out validation splits."), {
        "protocol": {"name": "Leave-countries-out generalisation", "train_countries": train_names,
                     "unseen_countries": [c["name"] for c in countries_out if c["role"] == "unseen"],
                     "description": f"Trained on {', '.join(train_names)}; evaluated on each "
                                    f"country's '{args.split}' split at confidence {args.conf}."},
        "models": names, "countries": countries_out})

    summaries = {m: overall[m].summary() for m in args.models}
    write("size_analysis", meta("Size-stratified recall pooled over all evaluated countries."), {
        "thresholds": describe_thresholds(),
        "models": {m: {"name": names[m], "by_size": {
            b: {**summaries[m]["by_size"][b], "ap50": None} for b in BUCKETS}} for m in args.models},
        "class_size_recall": {m: {ID_TO_CODE[c]: v for c, v in summaries[m]["class_size_recall"].items()}
                              for m in args.models},
        "country_small_recall": country_small})

    upsert_experiments(args, summaries, timing, train_names)
    if args.export_failures:
        write("failures", meta("Images with errors at the operating threshold. Causes must be "
                               "reviewed and annotated by the team."), failures)
    print(f"Results written to {RESULTS_DIR}")


def export_failure(ip, w, h, gts, preds, m, mid, country):
    dst_dir = SAMPLES_DIR / "failures"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / f"{country.replace(' ', '_')}_{mid}_{ip.name}"
    shutil.copy2(ip, dst)
    g = [{"id": f"g{i}", "code": ID_TO_CODE.get(x["class_id"], "?"), "box": x["box"],
          "size_bucket": size_bucket(x["box"])} for i, x in enumerate(gts)]
    p = [{"id": f"p{i}", "code": x["code"], "box": x["box"], "confidence": x["confidence"],
          "size_bucket": x["size_bucket"]} for i, x in enumerate(preds)]
    ftype = "false_negative" if m["fn"] and not m["fp"] else (
        "false_positive" if m["fp"] and not m["fn"] else "mixed")
    return {"id": f"{mid}-{country}-{ip.stem}", "title": f"{ip.name} ({country})",
            "image": f"/static/samples/failures/{dst.name}", "width": w, "height": h,
            "type": ftype, "cause": "unreviewed", "model": mid, "country": country,
            "ground_truth": g, "predictions": p,
            "highlight": {"gt": [f"g{i}" for i in m["fn"]], "pred": [f"p{i}" for i in m["fp"]]},
            "explanation": "", "suggested_fix": ""}


def upsert_experiments(args, summaries, timing, train_names):
    before = read_experiments()
    existing = before["data"]
    for mid, s in summaries.items():
        cfg = MODEL_REGISTRY[mid]
        eid = f"{args.experiment_id}-{mid}"
        entry = {
            "id": eid, "name": cfg["name"], "status": "completed",
            "model": Path(detector._weights_for(mid)[0]).name,
            "preprocessing": cfg["default_preprocessing"],
            "inference": "Sliced tiles" if cfg["default_sliced"] else "Full image",
            "input_size": cfg["imgsz"], "epochs": None, "batch": None,
            "train_countries": train_names, "eval_split": f"Per-country '{args.split}' split",
            "metrics": {"precision": s["precision"], "recall": s["recall"], "map50": s["map50"],
                        "map50_95": None, "small_recall": s["by_size"]["small"]["recall"],
                        "inference_ms": round(sum(timing[mid]) / max(len(timing[mid]), 1), 1)},
            "summary": "", "notes": "Written by scripts/evaluate.py - add a plain-language summary.",
        }
        existing = [e for e in existing if e["id"] != eid] + [entry]
    write("experiments", meta("Experiment registry (evaluation outputs)."), existing,
          before["meta"].get("provenance"))


def write(name, meta_, data, previous=None):
    data = json.loads(json.dumps(data))  # fingerprint exactly what is stored
    meta_ = {**meta_, "provenance": provenance.record(name, data, RUN, previous)}
    reason = provenance.problem(name, {"meta": meta_, "data": data}, None)
    if reason:
        print(f"  ! The website will not show {name}.json: {reason}.")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{name}.json").write_text(json.dumps({"meta": meta_, "data": data}, indent=2))


if __name__ == "__main__":
    main()
