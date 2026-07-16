# MILAN-VO: Map-in-the-Loop Anchor Mining for Visual Odometry

Official implementation. Code and models for the anonymous submission.

## Setup and Installation
The code was tested on Ubuntu 20/22 and Cuda 11/12.</br>

Clone the repo

Create and activate the anaconda environment
```
conda env create -f environment.yml
conda activate milan-vo
```

Next install the DPVO package
```bash
wget https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.zip
unzip eigen-3.4.0.zip -d thirdparty

# install milan-vo
pip install .

```bash
https://theairlab.org/tartanair-dataset/
```

## Environment
- Ubuntu 20.04
- NVIDIA RTX 4090

## Data
Download TartanAir / EuRoC / TUM-RGBD from their official sites

### TartanAir
Download a sequence from [TartanAir](https://theairlab.org/tartanair-dataset/) (several samples are availabe from download directly from the webpage)
```bash
TORCHDYNAMO_DISABLE=1 CUDA_VISIBLE_DEVICES=3 python evaluate_tartan.py --trials 20 --save_trajectory
```

### EuRoC
Download a sequence from [EuRoC](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets) (download ASL format)
```bash
TORCHDYNAMO_DISABLE=1 CUDA_VISIBLE_DEVICES=2 python evaluate_euroc.py --trials 20 --save_trajectory
```

### TUM-RGBD:
```bash
TORCHDYNAMO_DISABLE=1 CUDA_VISIBLE_DEVICES=1 python evaluate_tum.py --trials 20 --save_trajectory
```

## Training
Stage 1: structural edge detector (SAM-distilled)
Stage 2: AnchorNet with frozen VO tracking network

## Evaluation
python scripts/eval_tartanair.py --config configs/tartanair.yaml
