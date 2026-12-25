"""RDD2022 annotation handling.

Expected raw layout after extracting the official RDD2022 archive:

    <RDD_ROOT>/
        India/train/images/*.jpg
        India/train/annotations/xmls/*.xml
        Japan/train/...
        China_MotorBike/train/...
        Czech/train/...
        Norway/train/...
        United_States/train/...

Annotations are Pascal-VOC XML. Only the four benchmark classes in
cv.classes are kept; other labels (e.g. D43, D44, D50, Repair) are skipped.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from .classes import CODE_TO_ID


def parse_voc(xml_path: Path) -> dict:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    width = int(float(size.findtext("width", "0"))) if size is not None else 0
    height = int(float(size.findtext("height", "0"))) if size is not None else 0
    objects = []
    for obj in root.iter("object"):
        code = (obj.findtext("name") or "").strip().upper()
        if code not in CODE_TO_ID:
            continue
        bb = obj.find("bndbox")
        if bb is None:
            continue
        box = [float(bb.findtext(k, "0")) for k in ("xmin", "ymin", "xmax", "ymax")]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        objects.append({"class_id": CODE_TO_ID[code], "code": code, "box": box})
    return {"filename": root.findtext("filename"), "width": width, "height": height,
            "objects": objects}


def to_yolo_lines(ann: dict) -> list[str]:
    w, h = ann["width"], ann["height"]
    lines = []
    for o in ann["objects"]:
        x1, y1, x2, y2 = o["box"]
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"{o['class_id']} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def read_yolo_labels(label_path: Path, width: int, height: int) -> list[dict]:
    """Read a YOLO .txt label file back into pixel-space boxes."""
    gts = []
    if not label_path.exists():
        return gts
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
        gts.append({
            "class_id": c,
            "box": [(cx - bw / 2) * width, (cy - bh / 2) * height,
                    (cx + bw / 2) * width, (cy + bh / 2) * height],
        })
    return gts
