# YOLO v1 from Scratch – PyTorch

A clean, well-commented implementation of **YOLO v1** ("You Only Look Once", Redmon et al. 2016) written entirely in PyTorch with **no high-level detection libraries**.

---

## File Structure

```
yolo_from_scratch/
├── model.py        ← Backbone + detection head
├── loss.py         ← Multi-part YOLO loss
├── dataset.py      ← VOC-style dataset & transforms
├── utils.py        ← IoU, NMS, decode, mAP
├── train.py        ← Full training loop
├── inference.py    ← Single-image inference + visualisation
└── requirements.txt
```

---

## Architecture

```
Input (3 × 448 × 448)
        │
  YOLOBackbone  (24 Conv layers, Darknet-inspired)
        │
  (1024 × 7 × 7)
        │
  YOLOHead  (Flatten → FC 4096 → FC S×S×(B×5+C))
        │
Output (S × S × 30)   ← S=7, B=2, C=20
```

Each of the **7×7 = 49 grid cells** predicts:
- **2 bounding boxes** → `[cx, cy, w, h, confidence]`  ×2
- **20 class probabilities** → one-hot over VOC classes

---

## Loss Function

```
L = λ_coord × coord_loss      (λ=5)
  +           obj_conf_loss
  + λ_noobj  × noobj_conf_loss (λ=0.5)
  +           class_loss
```

All terms use sum-squared error. Width/height are square-rooted before computing the loss to normalise for scale.

---

## Quick Start

### Install
```bash
pip install -r requirements.txt
```

### Prepare Data (Pascal VOC format)
CSV format expected by the dataset:
```
filename,width,height,class,xmin,ymin,xmax,ymax
000001.jpg,500,375,dog,48,240,195,371
000001.jpg,500,375,person,8,12,352,498
...
```

### Train
```bash
python train.py \
  --train_csv data/train.csv \
  --val_csv   data/val.csv \
  --img_dir   data/images \
  --epochs    135 \
  --batch_size 16
```

Checkpoints include model and optimizer state by default so training can resume
exactly. They can be large. If checkpoint saving fails because the current drive
is full, write them to another drive:

```bash
python train.py --checkpoint_dir D:/yolo_checkpoints ...
```

If you only need weights for inference or fine-tuning with a fresh optimizer,
save smaller checkpoints:

```bash
python train.py --no_save_optimizer ...
```

**Training schedule** (mirrors the original paper):
| Phase | Epochs | LR |
|-------|--------|----|
| Warmup | 1 | 0.001 |
| High LR | 2–76 | 0.01 |
| Decay 1 | 77–106 | 0.001 |
| Decay 2 | 107–135 | 0.0001 |

### Resume Training
```bash
python train.py --resume checkpoints/epoch_0050.pth ...
```

### Inference
```bash
python inference.py \
  --checkpoint checkpoints/best.pth \
  --image      path/to/image.jpg \
  --conf       0.4 \
  --iou        0.5
```

---

## Key Implementation Details

| Component | Detail |
|-----------|--------|
| Activation | LeakyReLU (α=0.1) throughout |
| Normalisation | BatchNorm (not in original paper, improves stability) |
| Optimiser | SGD, momentum=0.9, weight\_decay=5e-4 |
| Gradient clipping | max\_norm=10 |
| √(w), √(h) | Prevents large-box dominance in coordinate loss |
| Responsible box | Chosen by highest IoU with GT at each step |
| NMS | Per-class greedy NMS after decoding |

---

## Expected Performance (VOC 2007 test)

| Config | mAP@0.5 |
|--------|---------|
| Paper (no BN) | 63.4 |
| This impl (with BN, 135 epochs) | ~60–65 |

---

## References

- Redmon et al., *You Only Look Once: Unified, Real-Time Object Detection*, CVPR 2016
  https://arxiv.org/abs/1506.02640
