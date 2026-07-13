# **MicroCharNet:** Less is More for License Plate Character Detection

MicroCharNet is an ultra-lightweight object detector designed specifically for license plate character detection on resource-constrained and embedded devices. It combines a compact C2f-based backbone, Coordinate Attention, a lightweight C3k2 neck, and a single-level anchor-free NMS-free detection head.

Despite having only **82.5K parameters** and requiring **0.096 GFLOPs**, MicroCharNet achieves competitive accuracy on the **UFPR-ALPR** dataset while outperforming several recent YOLO-based baselines in efficiency.

### Setup

```bash
git clone https://github.com/chequanghuy/MicroCharNet.git
pip install ultralytics
```

### Dataset Preparation

Download the pre-cropped UFPR-ALPR dataset from [here](https://drive.google.com/file/d/1BjZyQgm5iBrnfFy6kB55xzIkpVHn9iVx/view?usp=sharing).

Example structure:

```text
datasets/
└── character-UFPR-ALPR/
    ├── train/
    └── val/
    └── test/
```




### Training

```bash
python train.py
```

### Evaluation

```bash
python val.py
```

### Quantitative Results

Results on the **UFPR-ALPR dataset**:

| Model | NMS-Free | mAP@50 | mAP@50–95 | Parameters | GFLOPs | Inference | Post-process |
|---|:---:|---:|---:|---:|---:|---:|---:|
| CTM | No | 0.78 | 0.48 | 1.26M | 0.186 | 1.298 ms | 0.163 ms |
| YOLOv8 | No | 0.77 | 0.48 | 3.01M | 0.325 | 1.465 ms | 0.171 ms |
| YOLOv9 | No | 0.75 | 0.45 | 1.98M | 0.306 | 2.443 ms | 0.163 ms |
| YOLOv10 | Yes | 0.78 | 0.48 | 2.27M | 0.263 | 1.477 ms | 0.023 ms |
| YOLOv11 | No | 0.82 | 0.51 | 2.59M | 0.254 | 1.653 ms | 0.169 ms |
| YOLOv12 | No | 0.83 | 0.51 | 2.56M | 0.254 | 1.990 ms | 0.176 ms |
| YOLO26 | Yes | 0.81 | 0.50 | 2.38M | 0.209 | 1.778 ms | 0.023 ms |
| **MicroCharNet** | **Yes** | **0.85** | **0.51** | **0.08M** | **0.096** | **1.023 ms** | **0.021 ms** |


## Citation

```
@INPROCEEDINGS{9924897,
  author={Huy Che and Dinh-Duy Phan and Duc-Lung Vu},
  booktitle={2026 International Conference on Multimedia Analysis and Pattern Recognition (MAPR)}, 
  title={MicroCharNet: Less is More for License Plate Character Detection}, 
  year={2026}
 }
```
