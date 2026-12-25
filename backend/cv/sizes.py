"""Object-size bucketing.

Default thresholds follow the MS-COCO convention (Lin et al., 2014):
    small  : area <  32^2  px
    medium : 32^2 <= area < 96^2 px
    large  : area >= 96^2 px
Areas are measured in the ORIGINAL image resolution. Because RDD2022 images
vary in resolution between countries (e.g. 600x600 vs 1080x1080 or larger),
the research team may prefer relative thresholds; set SIZE_MODE="relative"
to bucket by box area as a fraction of the image area instead.
"""
from __future__ import annotations

SMALL_MAX_AREA = 32 * 32
MEDIUM_MAX_AREA = 96 * 96

# Relative thresholds (fraction of image area) used when mode == "relative".
REL_SMALL_MAX = 0.005
REL_MEDIUM_MAX = 0.03

BUCKETS = ("small", "medium", "large")


def box_area(box) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def size_bucket(box, image_wh=None, mode: str = "absolute") -> str:
    area = box_area(box)
    if mode == "relative":
        if not image_wh:
            raise ValueError("image_wh is required for relative size mode")
        frac = area / float(image_wh[0] * image_wh[1])
        if frac < REL_SMALL_MAX:
            return "small"
        return "medium" if frac < REL_MEDIUM_MAX else "large"
    if area < SMALL_MAX_AREA:
        return "small"
    return "medium" if area < MEDIUM_MAX_AREA else "large"


def describe_thresholds(mode: str = "absolute") -> dict:
    if mode == "relative":
        return {
            "mode": "relative",
            "small": f"< {REL_SMALL_MAX * 100:.1f}% of image area",
            "medium": f"{REL_SMALL_MAX * 100:.1f}% - {REL_MEDIUM_MAX * 100:.1f}%",
            "large": f">= {REL_MEDIUM_MAX * 100:.1f}%",
        }
    return {
        "mode": "absolute",
        "small": "area < 32x32 px",
        "medium": "32x32 <= area < 96x96 px",
        "large": "area >= 96x96 px",
    }
