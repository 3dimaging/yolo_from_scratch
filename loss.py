"""
YOLO v1 Loss Function from Scratch
=====================================
Implements the multi-part loss described in Section 2 of the original paper.

Loss = λ_coord * Σ_ij [obj]  * [(xi-x̂i)² + (yi-ŷi)²]
     + λ_coord * Σ_ij [obj]  * [(√wi - √ŵi)² + (√hi - √ĥi)²]
     +           Σ_ij [obj]  * (Ci - Ĉi)²
     + λ_noobj  * Σ_ij [noobj] * (Ci - Ĉi)²
     +           Σ_i  [obj]  * Σ_c (pi(c) - p̂i(c))²
"""

import torch
import torch.nn as nn
from utils import intersection_over_union


class YOLOLoss(nn.Module):
    """
    Multi-part YOLO v1 loss.

    Args:
        S         : grid size  (default 7)
        B         : boxes per cell  (default 2)
        C         : number of classes  (default 20)
        lambda_coord : weight for coordinate losses  (paper: 5)
        lambda_noobj : weight for no-object confidence  (paper: 0.5)
    """

    def __init__(self, S=7, B=2, C=20, lambda_coord=5.0, lambda_noobj=0.5):
        super().__init__()
        self.S = S
        self.B = B
        self.C = C
        self.lambda_coord = lambda_coord
        self.lambda_noobj = lambda_noobj
        self.mse = nn.MSELoss(reduction="sum")

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor):
        """
        Args:
            predictions : (batch, S, S, B*5 + C)
            targets     : (batch, S, S, B*5 + C)
                Layout – each cell: [x,y,w,h,conf] × B  +  [class × C]
                For ground truth only one box per cell is non-zero.

        Returns:
            Scalar loss value.
        """
        batch = predictions.size(0)

        # ---- reshape for convenient indexing ----
        # predictions[..., 0:5]  → box 1  (x,y,w,h,conf)
        # predictions[..., 5:10] → box 2
        # predictions[..., 10:]  → class scores
        pred_box1 = predictions[..., 0:5]
        pred_box2 = predictions[..., 5:10]
        pred_cls  = predictions[..., 10:]

        tgt_box1  = targets[..., 0:5]
        tgt_cls   = targets[..., 10:]

        # object / no-object masks  (shape: batch,S,S,1)
        obj_mask   = targets[..., 4:5]          # 1 where GT object exists
        noobj_mask = 1 - obj_mask

        # ----------------------------------------------------------
        # 1. Choose the responsible box (highest IoU with GT)
        # ----------------------------------------------------------
        iou1 = intersection_over_union(
            pred_box1[..., :4], tgt_box1[..., :4]
        )   # (batch, S, S, 1)
        iou2 = intersection_over_union(
            pred_box2[..., :4], tgt_box1[..., :4]
        )

        # best_box: 0 → box1 is responsible, 1 → box2 is responsible
        best_box = (iou2 > iou1).float()         # (batch, S, S, 1)

        # Responsible prediction: weighted sum
        pred_box_resp = (1 - best_box) * pred_box1 + best_box * pred_box2

        # ----------------------------------------------------------
        # 2. Coordinate loss  (only for responsible box in obj cells)
        # ----------------------------------------------------------
        # x, y
        xy_loss = self.mse(
            obj_mask * pred_box_resp[..., :2],
            obj_mask * tgt_box1[..., :2],
        )

        # √w, √h  (clamp to avoid NaN gradient at 0)
        pred_wh = obj_mask * pred_box_resp[..., 2:4]
        tgt_wh  = obj_mask * tgt_box1[..., 2:4]

        pred_wh_sqrt = torch.sign(pred_wh) * torch.sqrt(torch.abs(pred_wh) + 1e-6)
        tgt_wh_sqrt  = torch.sqrt(torch.clamp(tgt_wh, min=0) + 1e-6)

        wh_loss = self.mse(pred_wh_sqrt, tgt_wh_sqrt)

        coord_loss = self.lambda_coord * (xy_loss + wh_loss)

        # ----------------------------------------------------------
        # 3. Confidence loss
        # ----------------------------------------------------------
        pred_conf1 = pred_box1[..., 4:5]
        pred_conf2 = pred_box2[..., 4:5]

        # Object cells – responsible box confidence → iou with GT
        tgt_conf_resp = (1 - best_box) * iou1 + best_box * iou2
        pred_conf_resp = (1 - best_box) * pred_conf1 + best_box * pred_conf2

        obj_conf_loss = self.mse(
            obj_mask * pred_conf_resp,
            obj_mask * tgt_conf_resp,
        )

        # No-object cells – both boxes penalised toward 0
        noobj_conf_loss = self.lambda_noobj * (
            self.mse(noobj_mask * pred_conf1, noobj_mask * tgt_box1[..., 4:5]) +
            self.mse(noobj_mask * pred_conf2, noobj_mask * tgt_box1[..., 4:5])
        )

        # ----------------------------------------------------------
        # 4. Class loss  (only for cells with an object)
        # ----------------------------------------------------------
        class_loss = self.mse(
            obj_mask * pred_cls,
            obj_mask * tgt_cls,
        )

        # ----------------------------------------------------------
        # Total
        # ----------------------------------------------------------
        total_loss = (coord_loss + obj_conf_loss +
                      noobj_conf_loss + class_loss) / batch

        return total_loss, {
            "coord":   coord_loss.item() / batch,
            "obj_conf":   obj_conf_loss.item() / batch,
            "noobj_conf": noobj_conf_loss.item() / batch,
            "class":   class_loss.item() / batch,
            "total":   total_loss.item(),
        }
