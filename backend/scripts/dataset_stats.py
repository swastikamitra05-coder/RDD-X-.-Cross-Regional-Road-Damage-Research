"""Compute real RDD2022 dataset statistics (images, instances, classes, object sizes).

Reads the RAW RDD2022 annotations, so it can be run before any training.
Writes backend/data/results/dataset_stats.json (source: "dataset"), which the
website shows instead of the "not computed yet" placeholder.

Usage (from backend/):
    python scripts/dataset_stats.py --rdd-root D:/datasets/RDD2022
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import provenance  # noqa: E402
from cv.classes import CLASSES, COUNTRIES  # noqa: E402
from cv.rdd import parse_voc  # noqa: E402
from cv.sizes import BUCKETS, describe_thresholds, size_bucket  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rdd-root", required=True, type=Path)
    ap.add_argument("--size-mode", choices=["absolute", "relative"], default="absolute")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "results" / "dataset_stats.json")
    args = ap.parse_args()

    countries = []
    for c in COUNTRIES:
        xml_dir = args.rdd_root / c["key"] / "train" / "annotations" / "xmls"
        if not xml_dir.exists():
            print(f"  ! {c['key']} not found, skipped")
            continue
        n_img = n_empty = 0
        cls, size, res = Counter(), Counter(), Counter()
        for xp in xml_dir.glob("*.xml"):
            ann = parse_voc(xp)
            n_img += 1
            res[f"{ann['width']}x{ann['height']}"] += 1
            if not ann["objects"]:
                n_empty += 1
            for o in ann["objects"]:
                cls[o["code"]] += 1
                size[size_bucket(o["box"], (ann["width"], ann["height"]), args.size_mode)] += 1
        countries.append({
            "name": c["name"], "folder": c["key"], "iso_numeric": c["iso_numeric"],
            "images": n_img, "images_without_damage": n_empty,
            "instances": sum(cls.values()),
            "by_class": {k["code"]: cls.get(k["code"], 0) for k in CLASSES},
            "by_size": {b: size.get(b, 0) for b in BUCKETS},
            "resolutions": dict(res.most_common(3)),
        })
        print(f"{c['name']}: {n_img} images, {sum(cls.values())} instances")

    payload = {"meta": {"source": "dataset",
                        "description": "Computed from labelled RDD2022 training annotations "
                                       "(four benchmark classes only).",
                        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "size_thresholds": describe_thresholds(args.size_mode)},
               "data": {"countries": countries}}
    payload["meta"]["provenance"] = provenance.record(
        "dataset_stats", payload["data"], {"size_mode": args.size_mode})
    reason = provenance.problem("dataset_stats", payload, None)
    if reason:
        print(f"  ! The website will not show this file: {reason}.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
