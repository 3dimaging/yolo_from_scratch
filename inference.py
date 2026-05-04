"""
YOLO v1 Inference & Visualization
===================================
Usage:
    python inference.py --checkpoint checkpoints/best.pth \
                        --image path/to/image.jpg

Draws bounding boxes on the image and saves the result.
"""

from __future__ import annotations
import argparse
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from model   import YOLO
from utils   import decode_predictions, non_max_suppression
from dataset import eval_transforms

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird",  "boat",      "bottle",
    "bus",       "car",     "cat",   "chair",     "cow",
    "diningtable","dog",    "horse", "motorbike", "person",
    "pottedplant","sheep",  "sofa",  "train",     "tvmonitor",
]

# Distinct colours per class
COLORS = [
    "#e6194b","#3cb44b","#ffe119","#4363d8","#f58231",
    "#911eb4","#46f0f0","#f032e6","#bcf60c","#fabebe",
    "#008080","#e6beff","#9a6324","#fffac8","#800000",
    "#aaffc3","#808000","#ffd8b1","#000075","#808080",
]


def hex_to_rgb(h: str) -> tuple:
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))


@torch.no_grad()
def predict(
    model:   YOLO,
    image:   Image.Image,
    device:  torch.device,
    iou_thresh:  float = 0.5,
    conf_thresh: float = 0.4,
) -> list:
    """
    Run inference on a single PIL image.

    Returns:
        List of [class_id, confidence, cx, cy, w, h] in [0,1] coords.
    """
    tfm   = eval_transforms(model.input_size)
    tensor = tfm(image).unsqueeze(0).to(device)

    raw   = model(tensor)
    boxes = decode_predictions(raw, S=model.S, B=model.B, C=model.C)[0]
    boxes = non_max_suppression(boxes, iou_threshold=iou_thresh,
                                conf_threshold=conf_thresh)
    return boxes


def draw_boxes(
    image:   Image.Image,
    boxes:   list,
    classes: list[str] = VOC_CLASSES,
    line_width: int = 3,
) -> Image.Image:
    """Draw bounding boxes and labels onto a PIL image."""
    img = image.copy()
    draw = ImageDraw.Draw(img)
    W, H = img.size

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except OSError:
        font = ImageFont.load_default()

    for box in boxes:
        cls_id, conf, cx, cy, w, h = box
        cls_id = int(cls_id)

        x1 = int((cx - w / 2) * W)
        y1 = int((cy - h / 2) * H)
        x2 = int((cx + w / 2) * W)
        y2 = int((cy + h / 2) * H)

        color = hex_to_rgb(COLORS[cls_id % len(COLORS)])
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)

        label = f"{classes[cls_id]} {conf:.2f}"
        bbox  = draw.textbbox((x1, y1 - 16), label, font=font)
        draw.rectangle(bbox, fill=color)
        draw.text((x1, y1 - 16), label, fill=(255, 255, 255), font=font)

    return img


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = YOLO(S=7, B=2, C=len(VOC_CLASSES)).to(device)
    ckpt  = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Loaded checkpoint from {args.checkpoint}")

    image  = Image.open(args.image).convert("RGB")
    boxes  = predict(model, image, device,
                     iou_thresh=args.iou, conf_thresh=args.conf)

    print(f"Detected {len(boxes)} object(s):")
    for b in boxes:
        print(f"  {VOC_CLASSES[int(b[0])]:15s} conf={b[1]:.3f}  "
              f"[cx={b[2]:.3f} cy={b[3]:.3f} w={b[4]:.3f} h={b[5]:.3f}]")

    result = draw_boxes(image, boxes)
    out_path = args.output or args.image.replace(".", "_pred.")
    result.save(out_path)
    print(f"Result saved → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image",      required=True)
    parser.add_argument("--output",     default="",
                        help="Output path (default: <input>_pred.<ext>)")
    parser.add_argument("--iou",        type=float, default=0.5)
    parser.add_argument("--conf",       type=float, default=0.4)
    main(parser.parse_args())
