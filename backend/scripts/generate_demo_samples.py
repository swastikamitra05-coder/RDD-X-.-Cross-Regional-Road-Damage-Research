"""Generate SYNTHETIC demonstration images and annotations.

Why synthetic?  The platform must be demonstrable before the team's trained
model and curated RDD2022 failure cases exist, without misrepresenting
anything. These procedurally drawn road scenes:
  * have exact ground-truth boxes (we drew the defects ourselves),
  * carry hand-authored, ILLUSTRATIVE "predictions" that show what the UI
    looks like - they are NOT model outputs and are labelled as such.

Outputs
  backend/samples/*.jpg
  backend/data/demo/samples.json
  backend/data/demo/failures.json

Run from backend/:   python scripts/generate_demo_samples.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cv.sizes import size_bucket  # noqa: E402

SAMPLES = ROOT / "samples"
DEMO = ROOT / "data" / "demo"
W, H, HORIZON = 960, 600, 150


# ----------------------------------------------------------------- rendering
def road_edges(y: float) -> tuple[float, float]:
    t = (y - HORIZON) / (H - HORIZON)
    return W * 0.43 + (-W * 0.08 - W * 0.43) * t, W * 0.57 + (W * 1.08 - W * 0.57) * t


def base_scene(rng: np.random.Generator, dashed=True, edge_lines=True, worn=False):
    img = np.zeros((H, W, 3), np.float32)
    for y in range(HORIZON):
        img[y] = (215 - y * 0.25, 205 - y * 0.25, 192 - y * 0.3)
    verge = rng.normal(0, 10, (H - HORIZON, W)).astype(np.float32)
    img[HORIZON:] = np.stack([60 + verge, 88 + verge, 80 + verge], -1)

    asphalt = rng.normal(96, 15, (H, W)).astype(np.float32)
    asphalt = cv2.GaussianBlur(asphalt, (3, 3), 0)
    low = cv2.resize(rng.normal(0, 7, (H // 30, W // 30)).astype(np.float32), (W, H),
                     interpolation=cv2.INTER_CUBIC)
    asphalt += low
    poly = np.array([[road_edges(HORIZON)[0], HORIZON], [road_edges(HORIZON)[1], HORIZON],
                     [road_edges(H)[1], H], [road_edges(H)[0], H]], np.int32)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    for c, tint in enumerate((1.0, 1.02, 1.05)):
        img[..., c] = np.where(mask > 0, asphalt * tint, img[..., c])

    paint = (225, 228, 230)
    if edge_lines:
        for side in (0, 1):
            pts = []
            for y in (HORIZON + 4, H):
                l, r = road_edges(y)
                inset = (r - l) * 0.04
                pts.append((l + inset) if side == 0 else (r - inset))
            cv2.line(img, (int(pts[0]), HORIZON + 4), (int(pts[1]), H), paint, 6, cv2.LINE_AA)
    if dashed:
        y = HORIZON + 8
        while y < H:
            t = (y - HORIZON) / (H - HORIZON)
            seg = 10 + 70 * t
            gap = 12 + 80 * t
            wid = max(1, int(2 + 10 * t))
            cx0 = sum(road_edges(y)) / 2
            cx1 = sum(road_edges(y + seg)) / 2
            col = tuple(v * (0.75 if worn else 1.0) for v in paint)
            cv2.line(img, (int(cx0), int(y)), (int(cx1), int(min(H, y + seg))), col, wid,
                     cv2.LINE_AA)
            y += seg + gap
    return img, mask


def persp(y: float) -> float:
    return max(0.08, (y - HORIZON) / (H - HORIZON))


def darken(img, m, factor):
    m = (m.astype(np.float32) / 255.0)[..., None]
    img[:] = img * (1 - m) + img * factor * m


def crack(img, rng, x, y, angle, length, thick=None, wobble=0.35):
    """Random-walk crack. Returns tight bounding box."""
    s = persp(y)
    thick = thick or max(1, int(round(1 + 3 * s)))
    pts = [(x, y)]
    a = np.deg2rad(angle)
    step = 4 + 6 * s
    for _ in range(int(length / step)):
        a += rng.normal(0, wobble)
        a = 0.7 * a + 0.3 * np.deg2rad(angle)
        x, y = x + np.cos(a) * step, y + np.sin(a) * step
        pts.append((x, y))
    arr = np.array(pts, np.int32)
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.polylines(m, [arr], False, 255, thick, cv2.LINE_AA)
    darken(img, m, 0.42)
    pad = thick + 2
    return [float(arr[:, 0].min() - pad), float(arr[:, 1].min() - pad),
            float(arr[:, 0].max() + pad), float(arr[:, 1].max() + pad)]


def alligator(img, rng, x1, y1, x2, y2):
    s = persp((y1 + y2) / 2)
    m = np.zeros(img.shape[:2], np.uint8)
    cell = 14 + 26 * s
    for gy in np.arange(y1, y2, cell):
        for gx in np.arange(x1, x2, cell):
            jx, jy = gx + rng.uniform(0, cell * 0.4), gy + rng.uniform(0, cell * 0.4)
            j = cell * 0.35
            pts = np.array([[jx, jy],
                            [jx + cell * 0.55 + rng.uniform(-j, j), jy + rng.uniform(-j, j)],
                            [jx + cell + rng.uniform(-j, j), jy + rng.uniform(-j, j)],
                            [jx + cell + rng.uniform(-j, j), jy + cell + rng.uniform(-j, j)],
                            [jx + rng.uniform(-j, j), jy + cell + rng.uniform(-j, j)]], np.int32)
            pts[:, 0] = np.clip(pts[:, 0], x1, x2)
            pts[:, 1] = np.clip(pts[:, 1], y1, y2)
            cv2.polylines(m, [pts], True, 255, max(1, int(1 + 2 * s)), cv2.LINE_AA)
    darken(img, m, 0.45)
    return [float(x1), float(y1), float(x2), float(y2)]


def pothole(img, rng, cx, cy, ax, ay):
    rim = np.zeros(img.shape[:2], np.uint8)
    cv2.ellipse(rim, (int(cx), int(cy)), (int(ax * 1.2), int(ay * 1.25)), 0, 0, 360, 255, -1)
    rim = cv2.GaussianBlur(rim, (0, 0), 3)
    darken(img, rim, 1.18)
    hole = np.zeros(img.shape[:2], np.uint8)
    pts = []
    for t in np.linspace(0, 2 * np.pi, 24, endpoint=False):
        r = rng.uniform(0.8, 1.05)
        pts.append((cx + np.cos(t) * ax * r, cy + np.sin(t) * ay * r))
    cv2.fillPoly(hole, [np.array(pts, np.int32)], 255)
    hole = cv2.GaussianBlur(hole, (0, 0), 1.5)
    darken(img, hole, 0.38)
    gravel = (rng.random(img.shape[:2]) > 0.93).astype(np.uint8) * 255 & (hole > 200).astype(np.uint8) * 255
    darken(img, gravel, 1.6)
    return [float(cx - ax * 1.15), float(cy - ay * 1.2), float(cx + ax * 1.15), float(cy + ay * 1.2)]


def shadow(img, pts, strength=0.5, blur=9):
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.array(pts, np.int32)], 255)
    m = cv2.GaussianBlur(m, (0, 0), blur)
    darken(img, m, strength)


def sealant(img, rng, x, y, angle, length):
    """A sealed (repaired) crack: wide, smooth, uniformly dark - NOT damage."""
    pts, a = [(x, y)], np.deg2rad(angle)
    for _ in range(int(length / 8)):
        a += rng.normal(0, 0.08)
        x, y = x + np.cos(a) * 8, y + np.sin(a) * 8
        pts.append((x, y))
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.polylines(m, [np.array(pts, np.int32)], False, 255, 9, cv2.LINE_AA)
    darken(img, m, 0.55)
    arr = np.array(pts)
    return [float(arr[:, 0].min() - 6), float(arr[:, 1].min() - 6),
            float(arr[:, 0].max() + 6), float(arr[:, 1].max() + 6)]


def finish(img, rng, light=1.0, path=None):
    img = img * light + rng.normal(0, 3, img.shape)
    img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0.6)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])


def jitter(box, rng, amount=4):
    d = rng.uniform(-amount, amount, 4)
    return [round(float(v), 1) for v in np.array(box) + d]


# ----------------------------------------------------------------- scenes
def gt(i, code, box):
    return {"id": f"g{i}", "code": code, "box": [round(v, 1) for v in box]}


def pred(i, code, box, conf, rng, note=None):
    d = {"id": f"p{i}", "code": code, "box": jitter(box, rng), "confidence": conf}
    if note:
        d["note"] = note
    return d


def build_samples():
    out = []

    # S1 - mixed urban road
    rng = np.random.default_rng(11)
    img, _ = base_scene(rng)
    g = [gt(0, "D20", alligator(img, rng, 250, 470, 470, 580)),
         gt(1, "D00", crack(img, rng, 560, 330, 82, 120)),
         gt(2, "D10", crack(img, rng, 470, 205, 4, 30)),
         gt(3, "D40", pothole(img, rng, 545, 238, 12, 5))]
    finish(img, rng, path=SAMPLES / "sample_urban.jpg")
    out.append({
        "id": "urban", "title": "Mixed urban road", "image": "/static/samples/sample_urban.jpg",
        "width": W, "height": H,
        "description": "One large, one medium and two small (distant) defects.",
        "ground_truth": g,
        "pred_baseline": [pred(0, "D20", g[0]["box"], 0.88, rng), pred(1, "D00", g[1]["box"], 0.71, rng)],
        "pred_improved": [pred(0, "D20", g[0]["box"], 0.90, rng), pred(1, "D00", g[1]["box"], 0.74, rng),
                          pred(2, "D10", g[2]["box"], 0.47, rng), pred(3, "D40", g[3]["box"], 0.39, rng)],
    })

    # S2 - highway with lane markings
    rng = np.random.default_rng(22)
    img, _ = base_scene(rng)
    g = [gt(0, "D40", pothole(img, rng, 300, 520, 60, 26)),
         gt(1, "D10", crack(img, rng, 520, 400, 2, 150)),
         gt(2, "D00", crack(img, rng, 455, 190, 95, 40))]
    finish(img, rng, path=SAMPLES / "sample_highway.jpg")
    lane_fp = [471.0, 236.0, 490.0, 262.0]
    out.append({
        "id": "highway", "title": "Highway with lane markings",
        "image": "/static/samples/sample_highway.jpg", "width": W, "height": H,
        "description": "Medium pothole, large transverse crack and a small distant longitudinal crack.",
        "ground_truth": g,
        "pred_baseline": [pred(0, "D40", g[0]["box"], 0.93, rng), pred(1, "D10", g[1]["box"], 0.66, rng)],
        "pred_improved": [pred(0, "D40", g[0]["box"], 0.92, rng), pred(1, "D10", g[1]["box"], 0.70, rng),
                          pred(2, "D00", g[2]["box"], 0.44, rng),
                          pred(3, "D10", lane_fp, 0.31, rng, "Lane-marking edge (false positive)")],
    })

    # S3 - shadowed residential street
    rng = np.random.default_rng(33)
    img, _ = base_scene(rng, dashed=False)
    g = [gt(0, "D20", alligator(img, rng, 560, 400, 720, 500)),
         gt(1, "D00", crack(img, rng, 420, 250, 100, 45))]
    shadow(img, [(120, 600), (330, 330), (380, 340), (300, 600)], 0.5)
    finish(img, rng, path=SAMPLES / "sample_shadow.jpg")
    shadow_fp = [300.0, 330.0, 390.0, 600.0]
    out.append({
        "id": "shadow", "title": "Shadowed residential street",
        "image": "/static/samples/sample_shadow.jpg", "width": W, "height": H,
        "description": "A pole shadow crosses the road next to real cracking.",
        "ground_truth": g,
        "pred_baseline": [pred(0, "D20", g[0]["box"], 0.81, rng),
                          pred(1, "D00", shadow_fp, 0.52, rng, "Shadow edge (false positive)")],
        "pred_improved": [pred(0, "D20", g[0]["box"], 0.84, rng), pred(1, "D00", g[1]["box"], 0.49, rng),
                          pred(2, "D00", shadow_fp, 0.33, rng, "Shadow edge (false positive)")],
    })

    # S4 - hairline cracks
    rng = np.random.default_rng(44)
    img, _ = base_scene(rng)
    g = [gt(0, "D00", crack(img, rng, 430, 220, 90, 34)),
         gt(1, "D10", crack(img, rng, 520, 260, 0, 30)),
         gt(2, "D00", crack(img, rng, 600, 300, 85, 40)),
         gt(3, "D10", crack(img, rng, 330, 360, 5, 80))]
    finish(img, rng, path=SAMPLES / "sample_hairline.jpg")
    out.append({
        "id": "hairline", "title": "Hairline cracks",
        "image": "/static/samples/sample_hairline.jpg", "width": W, "height": H,
        "description": "Several thin, small cracks - the hardest case for full-image inference.",
        "ground_truth": g,
        "pred_baseline": [pred(3, "D10", g[3]["box"], 0.58, rng)],
        "pred_improved": [pred(0, "D00", g[0]["box"], 0.41, rng), pred(1, "D10", g[1]["box"], 0.36, rng),
                          pred(3, "D10", g[3]["box"], 0.63, rng)],
    })
    return out


def build_failures():
    cases = []

    def case(cid, title, fname, ftype, cause, model, g, p, hl, explanation, fix, light=1.0,
             img=None, rng=None):
        finish(img, rng, light=light, path=SAMPLES / fname)
        cases.append({"id": cid, "title": title, "image": f"/static/samples/{fname}",
                      "width": W, "height": H, "type": ftype, "cause": cause, "model": model,
                      "country": None, "ground_truth": g, "predictions": p, "highlight": hl,
                      "explanation": explanation, "suggested_fix": fix})

    rng = np.random.default_rng(101)
    img, _ = base_scene(rng)
    g = [gt(0, "D00", crack(img, rng, 500, 215, 92, 28)),
         gt(1, "D10", crack(img, rng, 380, 470, 3, 170))]
    case("f-small-crack", "Distant hairline crack missed", "fail_small_crack.jpg",
         "false_negative", "small_object", "baseline", g,
         [pred(1, "D10", g[1]["box"], 0.77, rng)], {"gt": ["g0"], "pred": []},
         "The missed crack covers roughly 15x30 px of a 960x600 frame. After the image is resized "
         "to the 640 px network input it is only a few pixels wide, below what the detector's "
         "coarse feature maps can resolve.",
         "Tiled (sliced) inference or a higher input resolution keeps small cracks at a usable scale.",
         img=img, rng=rng)

    rng = np.random.default_rng(102)
    img, _ = base_scene(rng, dashed=False)
    shadow(img, [(560, 600), (610, 260), (640, 262), (650, 600)], 0.45, blur=4)
    case("f-shadow", "Pole shadow detected as longitudinal crack", "fail_shadow.jpg",
         "false_positive", "shadow", "baseline", [],
         [pred(0, "D00", [550, 255, 655, 600], 0.56, rng)], {"gt": [], "pred": ["p0"]},
         "A long, thin, dark shadow edge has the same visual signature as a longitudinal crack: "
         "a high-contrast dark line roughly parallel to the driving direction.",
         "Add shadow-heavy negatives to training, and use photometric augmentation "
         "(brightness / shadow simulation).", img=img, rng=rng)

    rng = np.random.default_rng(103)
    img, _ = base_scene(rng, worn=True)
    case("f-marking", "Worn lane marking detected as transverse crack", "fail_marking.jpg",
         "false_positive", "road_marking", "improved", [],
         [pred(0, "D10", [455, 300, 505, 345], 0.34, rng)], {"gt": [], "pred": ["p0"]},
         "Edges of worn paint create sharp intensity transitions. Contrast enhancement (CLAHE) "
         "amplifies these edges as well as real cracks, which can increase false positives.",
         "Include road-marking negatives; consider masking painted regions before enhancement.",
         img=img, rng=rng)

    rng = np.random.default_rng(104)
    img, _ = base_scene(rng)
    g = [gt(0, "D40", pothole(img, rng, 520, 232, 11, 4))]
    case("f-small-pothole", "Small distant pothole missed", "fail_small_pothole.jpg",
         "false_negative", "small_object", "baseline", g, [], {"gt": ["g0"], "pred": []},
         "The pothole is near the horizon and occupies under 30x12 px. Potholes are usually "
         "learned from close-range examples, so a distant one looks like a dark smudge.",
         "Scale-aware training (multi-scale augmentation) and sliced inference.",
         img=img, rng=rng)

    rng = np.random.default_rng(105)
    img, _ = base_scene(rng, dashed=False)
    g = [gt(0, "D20", alligator(img, rng, 380, 380, 520, 470))]
    case("f-confusion", "Alligator cracking classified as longitudinal crack", "fail_confusion.jpg",
         "misclassification", "class_confusion", "baseline", g,
         [pred(0, "D00", g[0]["box"], 0.48, rng)], {"gt": ["g0"], "pred": ["p0"]},
         "The defect was localised correctly but given the wrong class. Early-stage alligator "
         "cracking is dominated by a few connected longitudinal lines, so the classes overlap "
         "visually. Under class-aware matching this counts as one false positive and one false negative.",
         "Review class balance; per-class confusion analysis on the validation split.",
         img=img, rng=rng)

    rng = np.random.default_rng(106)
    img, _ = base_scene(rng, dashed=False)
    seal_box = sealant(img, rng, 600, 330, 98, 220)
    case("f-sealant", "Sealed (repaired) crack detected as damage", "fail_sealant.jpg",
         "false_positive", "repair_patch", "improved", [],
         [pred(0, "D00", seal_box, 0.62, rng)], {"gt": [], "pred": ["p0"]},
         "Crack sealant leaves a dark linear band that follows the old crack path. RDD2022's "
         "four benchmark classes do not include repairs, so the model has no 'repaired' class "
         "to assign it to.",
         "Add repair examples as hard negatives or as an explicit class.", img=img, rng=rng)

    rng = np.random.default_rng(107)
    img, _ = base_scene(rng)
    g = [gt(0, "D00", crack(img, rng, 430, 330, 88, 110)),
         gt(1, "D10", crack(img, rng, 560, 270, 2, 45))]
    case("f-lowlight", "Cracks missed in a low-light image", "fail_lowlight.jpg",
         "false_negative", "low_light", "baseline", g,
         [], {"gt": ["g0", "g1"], "pred": []},
         "Under low illumination the intensity difference between crack and asphalt shrinks, "
         "and sensor noise dominates. Image-quality analysis would flag this frame as dark.",
         "Auto-gamma / CLAHE preprocessing; low-light augmentation during training.",
         light=0.38, img=img, rng=rng)

    rng = np.random.default_rng(108)
    img, _ = base_scene(rng, dashed=False)
    long_box = crack(img, rng, 470, 220, 92, 360, wobble=0.25)
    g = [gt(0, "D00", long_box)]
    mid = (long_box[1] + long_box[3]) / 2
    case("f-fragment", "Long crack split into fragmented detections", "fail_fragment.jpg",
         "false_positive", "fragmented", "improved", g,
         [pred(0, "D00", [long_box[0], long_box[1], long_box[2], mid + 10], 0.58, rng),
          pred(1, "D00", [long_box[0], mid - 10, long_box[2], long_box[3]], 0.55, rng)],
         {"gt": ["g0"], "pred": ["p0", "p1"]},
         "Tiled inference sees the crack in two tiles. Each half overlaps the ground truth with "
         "IoU below 0.5, so both count as false positives and the crack as a false negative, "
         "even though the damage was found.",
         "Merge collinear same-class boxes after tiling, or evaluate with a box-merging step.",
         img=img, rng=rng)
    return cases


def annotate_sizes(items, keys):
    for it in items:
        for k in keys:
            for d in it.get(k, []):
                d["size_bucket"] = size_bucket(d["box"])


def main():
    SAMPLES.mkdir(parents=True, exist_ok=True)
    DEMO.mkdir(parents=True, exist_ok=True)
    samples = build_samples()
    failures = build_failures()
    annotate_sizes(samples, ["ground_truth", "pred_baseline", "pred_improved"])
    annotate_sizes(failures, ["ground_truth", "predictions"])
    note = ("SYNTHETIC images generated by scripts/generate_demo_samples.py. Ground-truth boxes "
            "are exact; prediction boxes are hand-authored illustrations, NOT model output.")
    (DEMO / "samples.json").write_text(json.dumps(
        {"meta": {"source": "demo", "description": note}, "data": samples}, indent=2))
    (DEMO / "failures.json").write_text(json.dumps(
        {"meta": {"source": "demo", "description": note}, "data": failures}, indent=2))
    print(f"Wrote {len(samples)} samples and {len(failures)} failure cases.")


if __name__ == "__main__":
    main()
