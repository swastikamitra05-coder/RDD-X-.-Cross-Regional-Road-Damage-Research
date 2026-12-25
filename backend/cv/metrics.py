"""Detection evaluation metrics.

Implemented from scratch (rather than relying only on Ultralytics' val())
so that the team can compute size-stratified and per-country metrics with
the exact same matching rule everywhere.

Matching rule: predictions are sorted by confidence and greedily matched to
the unmatched ground-truth box of the same class with the highest IoU,
provided IoU >= iou_thr (default 0.5, i.e. mAP@0.5).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .sizes import BUCKETS, size_bucket


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def match(preds: list[dict], gts: list[dict], iou_thr: float = 0.5,
          class_aware: bool = True) -> dict:
    """Match predictions to ground truth for ONE image.

    preds: [{'box': [x1,y1,x2,y2], 'class_id': int, 'confidence': float}, ...]
    gts:   [{'box': [x1,y1,x2,y2], 'class_id': int}, ...]
    Returns indices of true positives, false positives and false negatives
    plus the matched pairs.
    """
    order = sorted(range(len(preds)), key=lambda i: preds[i]["confidence"], reverse=True)
    gt_used = [False] * len(gts)
    tp, fp, pairs = [], [], []
    for pi in order:
        p = preds[pi]
        best, best_iou = -1, iou_thr
        for gi, g in enumerate(gts):
            if gt_used[gi] or (class_aware and g["class_id"] != p["class_id"]):
                continue
            v = iou(p["box"], g["box"])
            if v >= best_iou:
                best, best_iou = gi, v
        if best >= 0:
            gt_used[best] = True
            tp.append(pi)
            pairs.append((pi, best, round(best_iou, 3)))
        else:
            fp.append(pi)
    fn = [gi for gi, used in enumerate(gt_used) if not used]
    return {"tp": tp, "fp": fp, "fn": fn, "pairs": pairs}


def average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    """All-point interpolated AP (VOC 2010+ / COCO style area under PR curve)."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


class Evaluator:
    """Accumulates predictions over a dataset and reports metrics.

    Usage:
        ev = Evaluator(num_classes=4)
        for each image: ev.add(preds, gts, image_wh)
        report = ev.summary()
    """

    def __init__(self, num_classes: int, iou_thr: float = 0.5, size_mode: str = "absolute"):
        self.num_classes = num_classes
        self.iou_thr = iou_thr
        self.size_mode = size_mode
        self.records = defaultdict(list)        # class -> [(conf, is_tp)]
        self.gt_count = defaultdict(int)        # class -> n
        self.size_gt = defaultdict(int)         # bucket -> n
        self.size_found = defaultdict(int)      # bucket -> matched gt
        self.class_size_gt = defaultdict(int)   # (class, bucket) -> n
        self.class_size_found = defaultdict(int)
        self.tp = self.fp = self.fn = 0
        self.images = 0

    def add(self, preds, gts, image_wh, conf_thr: float = 0.25):
        self.images += 1
        for g in gts:
            self.gt_count[g["class_id"]] += 1
        # AP uses all predictions (no confidence threshold).
        m_all = match(preds, gts, self.iou_thr)
        tp_set = set(m_all["tp"])
        for i, p in enumerate(preds):
            self.records[p["class_id"]].append((p["confidence"], i in tp_set))
        # P/R and size recall use the operating confidence threshold.
        kept = [p for p in preds if p["confidence"] >= conf_thr]
        m = match(kept, gts, self.iou_thr)
        self.tp += len(m["tp"])
        self.fp += len(m["fp"])
        self.fn += len(m["fn"])
        matched = {gi for _, gi, _ in m["pairs"]}
        for gi, g in enumerate(gts):
            b = size_bucket(g["box"], image_wh, self.size_mode)
            self.size_gt[b] += 1
            self.class_size_gt[(g["class_id"], b)] += 1
            if gi in matched:
                self.size_found[b] += 1
                self.class_size_found[(g["class_id"], b)] += 1
        return m

    def summary(self) -> dict:
        aps = {}
        for c in range(self.num_classes):
            n = self.gt_count.get(c, 0)
            recs = sorted(self.records.get(c, []), key=lambda r: r[0], reverse=True)
            if n == 0:
                continue
            if not recs:
                aps[c] = 0.0
                continue
            flags = np.array([r[1] for r in recs], dtype=float)
            ctp = np.cumsum(flags)
            cfp = np.cumsum(1 - flags)
            recall = ctp / n
            precision = ctp / np.maximum(ctp + cfp, 1e-9)
            aps[c] = average_precision(recall, precision)
        precision = self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 0.0
        recall = self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        by_size = {}
        for b in BUCKETS:
            n = self.size_gt.get(b, 0)
            found = self.size_found.get(b, 0)
            by_size[b] = {"gt": n, "detected": found, "missed": n - found,
                          "recall": round(found / n, 4) if n else None}
        class_size = {}
        for c in range(self.num_classes):
            class_size[c] = {}
            for b in BUCKETS:
                n = self.class_size_gt.get((c, b), 0)
                f = self.class_size_found.get((c, b), 0)
                class_size[c][b] = round(f / n, 4) if n else None
        return {
            "images": self.images,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "map50": round(float(np.mean(list(aps.values()))), 4) if aps else None,
            "ap_per_class": {c: round(v, 4) for c, v in aps.items()},
            "by_size": by_size,
            "class_size_recall": class_size,
            "tp": self.tp, "fp": self.fp, "fn": self.fn,
        }
