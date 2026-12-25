import numpy as np

from cv.metrics import Evaluator, iou, match
from cv.preprocess import apply_pipeline, image_quality
from cv.sizes import size_bucket
from cv.slicing import nms, tile_grid


def test_iou():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert abs(iou([0, 0, 10, 10], [5, 0, 15, 10]) - 1 / 3) < 1e-9


def test_size_buckets():
    assert size_bucket([0, 0, 20, 20]) == "small"
    assert size_bucket([0, 0, 50, 50]) == "medium"
    assert size_bucket([0, 0, 100, 100]) == "large"


def test_match_class_aware_and_greedy():
    gts = [{"box": [0, 0, 10, 10], "class_id": 0}, {"box": [50, 50, 60, 60], "class_id": 1}]
    preds = [
        {"box": [0, 0, 10, 10], "class_id": 0, "confidence": 0.9},   # TP
        {"box": [1, 1, 10, 10], "class_id": 0, "confidence": 0.8},   # duplicate -> FP
        {"box": [50, 50, 60, 60], "class_id": 0, "confidence": 0.7},  # wrong class -> FP
    ]
    m = match(preds, gts)
    assert m["tp"] == [0] and sorted(m["fp"]) == [1, 2] and m["fn"] == [1]


def test_evaluator_perfect():
    ev = Evaluator(num_classes=2)
    gts = [{"box": [0, 0, 10, 10], "class_id": 0}, {"box": [0, 0, 200, 200], "class_id": 1}]
    preds = [{**g, "confidence": 0.9} for g in gts]
    ev.add(preds, gts, (640, 640))
    s = ev.summary()
    assert s["precision"] == 1 and s["recall"] == 1 and s["map50"] == 1
    assert s["by_size"]["small"]["recall"] == 1 and s["by_size"]["medium"]["gt"] == 0


def test_tile_grid_covers_image():
    tiles = tile_grid(1500, 900, 640, 0.2)
    assert max(t[2] for t in tiles) == 1500 and max(t[3] for t in tiles) == 900
    assert tile_grid(500, 400, 640) == [(0, 0, 500, 400)]


def test_nms_keeps_best():
    dets = [{"box": [0, 0, 10, 10], "class_id": 0, "confidence": 0.5},
            {"box": [1, 0, 10, 10], "class_id": 0, "confidence": 0.9},
            {"box": [1, 0, 10, 10], "class_id": 1, "confidence": 0.4}]
    kept = nms(dets)
    assert len(kept) == 2 and kept[0]["confidence"] == 0.9


def test_preprocess_pipeline_shapes():
    img = (np.random.default_rng(0).random((120, 160, 3)) * 255).astype(np.uint8)
    out, log = apply_pipeline(img, ["sharpen", "clahe", "denoise", "gamma"])
    assert out.shape == img.shape and out.dtype == np.uint8
    assert [s["name"] for s in log] == ["denoise", "gamma", "clahe", "sharpen"]
    q = image_quality(img)
    assert set(q) == {"brightness", "contrast", "sharpness", "flags"}
