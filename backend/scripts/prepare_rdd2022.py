"""Convert RDD2022 (Pascal VOC) into per-country YOLO datasets.

RDD2022 only publishes labels for its training images, so this script makes
a reproducible train/validation split (default 80/20, seeded) PER COUNTRY.
Per-country splits are essential: they let the evaluation script measure
performance on each country separately, including countries the model never
saw during training.

Usage (from backend/):
    python scripts/prepare_rdd2022.py --rdd-root D:/datasets/RDD2022 \
        --out ../datasets/rdd2022_yolo --train-countries Japan India Czech

Output layout:
    <out>/<Country>/{images,labels}/{train,val}/...
    <out>/data_<tag>.yaml   (Ultralytics data file for the chosen train countries)
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cv.classes import CLASSES, COUNTRIES  # noqa: E402
from cv.rdd import parse_voc, to_yolo_lines  # noqa: E402

KEYS = [c["key"] for c in COUNTRIES] + ["China_Drone"]


def convert_country(rdd_root: Path, out: Path, key: str, val_frac: float, seed: int,
                    copy: bool) -> dict:
    src = rdd_root / key / "train"
    xml_dir, img_dir = src / "annotations" / "xmls", src / "images"
    if not xml_dir.exists():
        print(f"  ! {key}: {xml_dir} not found - skipped")
        return {}
    xmls = sorted(xml_dir.glob("*.xml"))
    random.Random(seed).shuffle(xmls)
    n_val = int(len(xmls) * val_frac)
    counts = {"train": 0, "val": 0, "objects": 0, "missing_images": 0}
    for i, xp in enumerate(xmls):
        split = "val" if i < n_val else "train"
        ann = parse_voc(xp)
        img = img_dir / (ann["filename"] or xp.with_suffix(".jpg").name)
        if not img.exists():
            counts["missing_images"] += 1
            continue
        if not ann["width"] or not ann["height"]:
            import cv2
            im = cv2.imread(str(img))
            ann["height"], ann["width"] = im.shape[:2]
        di = out / key / "images" / split
        dl = out / key / "labels" / split
        di.mkdir(parents=True, exist_ok=True)
        dl.mkdir(parents=True, exist_ok=True)
        dst = di / img.name
        if not dst.exists():
            (shutil.copy2 if copy else _link)(img, dst)
        (dl / (img.stem + ".txt")).write_text("\n".join(to_yolo_lines(ann)))
        counts[split] += 1
        counts["objects"] += len(ann["objects"])
    return counts


def _link(src: Path, dst: Path):
    try:
        dst.hardlink_to(src)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rdd-root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--countries", nargs="+", default=[c["key"] for c in COUNTRIES], choices=KEYS)
    ap.add_argument("--train-countries", nargs="+", default=["Japan", "India", "Czech"], choices=KEYS)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--copy", action="store_true", help="copy images instead of hard-linking")
    args = ap.parse_args()

    for key in args.countries:
        print(f"{key}:", convert_country(args.rdd_root, args.out, key, args.val_frac, args.seed, args.copy))

    tag = "_".join(k.lower() for k in args.train_countries)
    names = "\n".join(f"  {c['id']}: {c['code']}" for c in CLASSES)
    train = "\n".join(f"  - {k}/images/train" for k in args.train_countries)
    val = "\n".join(f"  - {k}/images/val" for k in args.train_countries)
    yaml = f"path: {args.out.resolve().as_posix()}\ntrain:\n{train}\nval:\n{val}\nnames:\n{names}\n"
    (args.out / f"data_{tag}.yaml").write_text(yaml)
    print(f"Wrote {args.out / f'data_{tag}.yaml'}")


if __name__ == "__main__":
    main()
