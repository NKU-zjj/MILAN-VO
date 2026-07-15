# MILAN-VO: Map-in-the-Loop Anchor Mining for Visual Odometry

Official implementation. Code and models for the anonymous submission.

## Environment
- Ubuntu 20.04
- NVIDIA RTX 4090

## Data
Download TartanAir / EuRoC / TUM-RGBD from their official sites
and set the paths in `configs/paths.yaml`.

## Training
Stage 1: structural edge detector (SAM-distilled)
Stage 2: AnchorNet with frozen VO tracking network

## Evaluation
python scripts/eval_tartanair.py --config configs/tartanair.yaml
