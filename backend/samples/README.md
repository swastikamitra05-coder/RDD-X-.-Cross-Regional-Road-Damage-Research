# Synthetic sample images

**The images bundled in this folder are synthetic. They are not RDD2022 images or real road photographs.**

They are drawn by `backend/scripts/generate_demo_samples.py` to demonstrate the interface:

- `sample_*.jpg`: scenes for the Detection Lab and Model Battle Arena
- `fail_*.jpg`: scenes for the Failure Gallery

Their ground-truth boxes come from the drawing script. Their "prediction" boxes are hand-authored illustrations, not model output. Do not use either as research results.

`scripts/evaluate.py --export-failures` copies real dataset images into `failures/`, which is git-ignored.
