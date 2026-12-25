"""Shared computer-vision utilities used by both the API (app/) and the
research pipeline (scripts/).

Modules
-------
classes     RDD2022 damage categories used throughout the project.
sizes       Small / medium / large object bucketing.
preprocess  OpenCV image-processing steps (CLAHE, sharpening, denoising).
slicing     Scale-aware tiled ("sliced") inference helpers + NMS merging.
metrics     IoU, prediction-to-ground-truth matching, precision/recall/AP.
rdd         RDD2022 Pascal-VOC annotation parsing and YOLO conversion.
"""
