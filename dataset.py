"""
YOLO Dataset & Transforms
===========================
Supports the Pascal VOC annotation format (CSV-style label files).

Label file format (one row per object):
    filename,width,height,class,xmin,ymin,xmax,ymax

Produces tensors of shape (S, S, B*5 + C) per image.
"""

from __future__ import annotations
import os
import csv
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF


# ---------------------------------------------------------------------------
# VOC-style Dataset
# ---------------------------------------------------------------------------

class VOCDataset(Dataset):
    """
    Loads images and bounding-box annotations in VOC CSV format.

    Args:
        csv_file  : path to CSV with columns
                    [filename, width, height, class_name, xmin, ymin, xmax, ymax]
        img_dir   : root directory for images
        label_dir : root directory for label .txt files  (optional)
        class_names : ordered list of class names  (len == C)
        S, B, C   : YOLO grid / box / class parameters
        transforms : torchvision transform applied to the PIL image
    """

    def __init__(
        self,
        csv_file:    str,
        img_dir:     str,
        class_names: list[str],
        S: int = 7,
        B: int = 2,
        C: int = 20,
        transforms=None,
    ):
        self.img_dir     = img_dir
        self.class_names = class_names
        self.class_to_idx = {c: i for i, c in enumerate(class_names)}
        self.S = S
        self.B = B
        self.C = C
        self.transforms = transforms or default_transforms()

        # Group rows by filename
        self.samples: dict[str, list] = {}
        with open(csv_file, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                fname = row["filename"]
                self.samples.setdefault(fname, []).append(row)

        self.filenames = list(self.samples.keys())

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname  = self.filenames[idx]
        rows   = self.samples[fname]

        img    = Image.open(os.path.join(self.img_dir, fname)).convert("RGB")
        W, H   = img.size

        # Build boxes: [[class_idx, cx_norm, cy_norm, w_norm, h_norm], ...]
        boxes = []
        for row in rows:
            cls   = self.class_to_idx.get(row["class"], 0)
            xmin  = float(row["xmin"]) / W
            ymin  = float(row["ymin"]) / H
            xmax  = float(row["xmax"]) / W
            ymax  = float(row["ymax"]) / H
            cx    = (xmin + xmax) / 2
            cy    = (ymin + ymax) / 2
            w     = xmax - xmin
            h     = ymax - ymin
            boxes.append([cls, cx, cy, w, h])

        if self.transforms:
            img = self.transforms(img)

        label_matrix = self._encode_target(boxes)
        return img, label_matrix

    # ------------------------------------------------------------------
    def _encode_target(self, boxes: list) -> torch.Tensor:
        """
        Encode a list of boxes into a (S, S, B*5+C) label matrix.
        Only one box is placed per cell (first-come, first-served).
        """
        S, B, C = self.S, self.B, self.C
        label = torch.zeros(S, S, B * 5 + C)

        for box in boxes:
            cls_idx, cx, cy, w, h = box
            cls_idx = int(cls_idx)

            row = int(cy * S)
            col = int(cx * S)
            row = min(row, S - 1)
            col = min(col, S - 1)

            if label[row, col, 4] == 0:   # cell not yet assigned
                # Cell-relative coordinates
                x_cell = cx * S - col
                y_cell = cy * S - row
                w_cell = w * S
                h_cell = h * S

                # Box 1 (boxes 2..B copy the same GT during training)
                label[row, col, 0]    = x_cell
                label[row, col, 1]    = y_cell
                label[row, col, 2]    = w_cell
                label[row, col, 3]    = h_cell
                label[row, col, 4]    = 1.0       # objectness

                # Box 2 (same GT – the loss picks the responsible one by IoU)
                if B > 1:
                    label[row, col, 5]  = x_cell
                    label[row, col, 6]  = y_cell
                    label[row, col, 7]  = w_cell
                    label[row, col, 8]  = h_cell
                    label[row, col, 9]  = 1.0

                # One-hot class
                label[row, col, B * 5 + cls_idx] = 1.0

        return label


# ---------------------------------------------------------------------------
# Default transforms
# ---------------------------------------------------------------------------

def default_transforms(img_size: int = 448):
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std =[0.229, 0.224, 0.225]),
    ])


def eval_transforms(img_size: int = 448):
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std =[0.229, 0.224, 0.225]),
    ])


# ---------------------------------------------------------------------------
# Collate helper
# ---------------------------------------------------------------------------

def yolo_collate(batch):
    imgs, labels = zip(*batch)
    return torch.stack(imgs), torch.stack(labels)
