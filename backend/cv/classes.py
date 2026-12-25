"""RDD2022 damage categories.

RDD2022 annotates several damage types; the commonly used benchmark subset
(and the one used in the CRDDC'2022 challenge) is the four classes below.
The YOLO class index order here MUST match the order used when the model
was trained (see scripts/prepare_rdd2022.py, which writes data.yaml).
"""

CLASSES = [
    {"id": 0, "code": "D00", "label": "Longitudinal crack"},
    {"id": 1, "code": "D10", "label": "Transverse crack"},
    {"id": 2, "code": "D20", "label": "Alligator crack"},
    {"id": 3, "code": "D40", "label": "Pothole"},
]

CODE_TO_ID = {c["code"]: c["id"] for c in CLASSES}
ID_TO_CODE = {c["id"]: c["code"] for c in CLASSES}
CODE_TO_LABEL = {c["code"]: c["label"] for c in CLASSES}

# RDD2022 country folder names as distributed in the official archive.
COUNTRIES = [
    {"key": "India", "name": "India", "iso3": "IND", "iso_numeric": "356"},
    {"key": "Japan", "name": "Japan", "iso3": "JPN", "iso_numeric": "392"},
    {"key": "China_MotorBike", "name": "China", "iso3": "CHN", "iso_numeric": "156"},
    {"key": "Czech", "name": "Czech Republic", "iso3": "CZE", "iso_numeric": "203"},
    {"key": "Norway", "name": "Norway", "iso3": "NOR", "iso_numeric": "578"},
    {"key": "United_States", "name": "United States", "iso3": "USA", "iso_numeric": "840"},
]


def code_for_model_name(name: str, idx: int) -> str:
    """Map a model's class name (e.g. 'D00' or 'longitudinal_crack') to an RDD code."""
    upper = str(name).strip().upper()
    if upper in CODE_TO_ID:
        return upper
    return ID_TO_CODE.get(int(idx), f"C{idx}")
