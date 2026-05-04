"""
YOLO Utility Functions
========================
  - intersection_over_union
  - non_max_suppression
  - decode_predictions (grid offsets → absolute box coords)
  - mean_average_precision (mAP)
"""

from __future__ import annotations
import torch
from typing import List, Tuple


# ---------------------------------------------------------------------------
# IoU
# ---------------------------------------------------------------------------

def intersection_over_union(
    boxes_pred: torch.Tensor,
    boxes_label: torch.Tensor,
    box_format: str = "midpoint",
) -> torch.Tensor:
    """
    Compute IoU between two sets of boxes.

    Args:
        boxes_pred  : (..., 4)
        boxes_label : (..., 4)
        box_format  : "midpoint" (cx,cy,w,h) or "corners" (x1,y1,x2,y2)

    Returns:
        iou : (..., 1)
    """
    if box_format == "midpoint":
        b1_x1 = boxes_pred[..., 0:1] - boxes_pred[..., 2:3] / 2
        b1_y1 = boxes_pred[..., 1:2] - boxes_pred[..., 3:4] / 2
        b1_x2 = boxes_pred[..., 0:1] + boxes_pred[..., 2:3] / 2
        b1_y2 = boxes_pred[..., 1:2] + boxes_pred[..., 3:4] / 2

        b2_x1 = boxes_label[..., 0:1] - boxes_label[..., 2:3] / 2
        b2_y1 = boxes_label[..., 1:2] - boxes_label[..., 3:4] / 2
        b2_x2 = boxes_label[..., 0:1] + boxes_label[..., 2:3] / 2
        b2_y2 = boxes_label[..., 1:2] + boxes_label[..., 3:4] / 2
    else:
        b1_x1, b1_y1, b1_x2, b1_y2 = (boxes_pred[..., i:i+1] for i in range(4))
        b2_x1, b2_y1, b2_x2, b2_y2 = (boxes_label[..., i:i+1] for i in range(4))

    x1 = torch.max(b1_x1, b2_x1)
    y1 = torch.max(b1_y1, b2_y1)
    x2 = torch.min(b1_x2, b2_x2)
    y2 = torch.min(b1_y2, b2_y2)

    intersection = (x2 - x1).clamp(0) * (y2 - y1).clamp(0)

    area1 = (b1_x2 - b1_x1).abs() * (b1_y2 - b1_y1).abs()
    area2 = (b2_x2 - b2_x1).abs() * (b2_y2 - b2_y1).abs()
    union = area1 + area2 - intersection + 1e-6

    return intersection / union


# ---------------------------------------------------------------------------
# Non-Maximum Suppression
# ---------------------------------------------------------------------------

def non_max_suppression(
    bboxes: List[List[float]],
    iou_threshold: float = 0.5,
    conf_threshold: float = 0.4,
    box_format: str = "midpoint",
) -> List[List[float]]:
    """
    Apply NMS to a list of bounding boxes for a *single* image.

    Args:
        bboxes : list of [class_id, confidence, x, y, w, h]
        iou_threshold  : suppress boxes with IoU > this
        conf_threshold : discard boxes with confidence < this
        box_format : "midpoint" or "corners"

    Returns:
        List of kept boxes in the same format.
    """
    bboxes = [b for b in bboxes if b[1] > conf_threshold]
    bboxes = sorted(bboxes, key=lambda x: x[1], reverse=True)
    kept = []

    while bboxes:
        chosen = bboxes.pop(0)
        kept.append(chosen)
        bboxes = [
            b for b in bboxes
            if b[0] != chosen[0]   # different class → keep
            or intersection_over_union(
                torch.tensor(chosen[2:]),
                torch.tensor(b[2:]),
                box_format=box_format,
            ).item() < iou_threshold
        ]

    return kept


# ---------------------------------------------------------------------------
# Decode raw predictions → list of boxes
# ---------------------------------------------------------------------------

def decode_predictions(
    predictions: torch.Tensor,
    S: int = 7,
    B: int = 2,
    C: int = 20,
    conf_threshold: float = 0.0,
) -> List[List[List[float]]]:
    """
    Convert raw model output to per-image lists of boxes.

    Args:
        predictions : (batch, S, S, B*5 + C)
        S, B, C     : grid/box/class counts

    Returns:
        List[batch] of List[boxes]  where each box is
        [class_id, confidence, cx, cy, w, h]  (all in [0,1] range)
    """
    batch = predictions.size(0)
    predictions = predictions.cpu()

    all_boxes = []
    for img_idx in range(batch):
        boxes = []
        pred = predictions[img_idx]  # (S, S, B*5+C)

        for row in range(S):
            for col in range(S):
                cell = pred[row, col]
                class_scores = cell[B * 5:]
                class_id = int(class_scores.argmax())

                for b in range(B):
                    offset = b * 5
                    conf  = cell[offset + 4].item()
                    if conf < conf_threshold:
                        continue

                    # Cell-relative → image-relative
                    cx = (cell[offset + 0].item() + col) / S
                    cy = (cell[offset + 1].item() + row) / S
                    w  = cell[offset + 2].item() / S
                    h  = cell[offset + 3].item() / S

                    class_conf = conf * class_scores[class_id].item()
                    boxes.append([class_id, class_conf, cx, cy, w, h])

        all_boxes.append(boxes)
    return all_boxes


# ---------------------------------------------------------------------------
# Mean Average Precision
# ---------------------------------------------------------------------------

def mean_average_precision(
    pred_boxes:  List[List[float]],   # [img_idx, class_id, conf, x,y,w,h]
    true_boxes:  List[List[float]],
    iou_threshold: float = 0.5,
    num_classes:   int   = 20,
) -> float:
    """
    Compute mAP at a given IoU threshold.

    Args:
        pred_boxes  : list of [img_idx, class_id, confidence, x, y, w, h]
        true_boxes  : list of [img_idx, class_id, confidence, x, y, w, h]
        iou_threshold
        num_classes

    Returns:
        mAP (float)
    """
    average_precisions = []
    eps = 1e-6

    for cls in range(num_classes):
        detections = [b for b in pred_boxes if b[1] == cls]
        ground_truths = [b for b in true_boxes if b[1] == cls]

        if not ground_truths:
            continue

        # count GT per image
        amount_gts: dict[int, torch.Tensor] = {}
        for gt in ground_truths:
            img_idx = gt[0]
            amount_gts[img_idx] = amount_gts.get(img_idx, 0) + 1
        visited = {img_idx: torch.zeros(n) for img_idx, n in amount_gts.items()}

        detections.sort(key=lambda x: -x[2])
        TP = torch.zeros(len(detections))
        FP = torch.zeros(len(detections))
        total_gt = len(ground_truths)

        for det_idx, det in enumerate(detections):
            img_gts = [gt for gt in ground_truths if gt[0] == det[0]]
            if not img_gts:
                FP[det_idx] = 1
                continue

            best_iou = 0.0
            best_gt_idx = -1
            for gt_idx, gt in enumerate(img_gts):
                iou = intersection_over_union(
                    torch.tensor(det[3:]),
                    torch.tensor(gt[3:]),
                ).item()
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx

            if best_iou > iou_threshold and visited[det[0]][best_gt_idx] == 0:
                TP[det_idx] = 1
                visited[det[0]][best_gt_idx] = 1
            else:
                FP[det_idx] = 1

        cum_TP = torch.cumsum(TP, dim=0)
        cum_FP = torch.cumsum(FP, dim=0)
        recalls    = cum_TP / (total_gt + eps)
        precisions = cum_TP / (cum_TP + cum_FP + eps)

        # Prepend (0,1) point
        recalls    = torch.cat([torch.tensor([0.0]), recalls])
        precisions = torch.cat([torch.tensor([1.0]), precisions])

        ap = torch.trapz(precisions, recalls).item()
        average_precisions.append(ap)

    return sum(average_precisions) / (len(average_precisions) + eps)
