"""
YOLO v1 Training Script
========================
Usage:
    # Train from scratch (paper schedule, 135 epochs):
    python train.py --train_csv data/train.csv --val_csv data/val.csv \
                    --img_dir data/images --epochs 135 --batch_size 16

    # Train with pretrained ResNet-50 backbone (~50 epochs is enough):
    python train.py --pretrained --lr 0.001 --epochs 50 --freeze_epochs 5 \
                    --train_csv data/train.csv --val_csv data/val.csv \
                    --img_dir data/images --batch_size 16 --no_save_optimizer

Checkpoint is saved to checkpoints/ after each epoch.
"""

from __future__ import annotations
import os
import time
import argparse
import shutil
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from model   import YOLO
from loss    import YOLOLoss
from dataset import VOCDataset, default_transforms, eval_transforms, yolo_collate
from utils   import decode_predictions, non_max_suppression, mean_average_precision

# ---------------------------------------------------------------------------
# VOC 20 classes  (change for your dataset)
# ---------------------------------------------------------------------------
VOC_CLASSES = [
    "aeroplane", "bicycle", "bird",  "boat",      "bottle",
    "bus",       "car",     "cat",   "chair",     "cow",
    "diningtable","dog",    "horse", "motorbike", "person",
    "pottedplant","sheep",  "sofa",  "train",     "tvmonitor",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def validate_dataset_paths(args):
    """Fail early with a useful data setup message."""
    missing = []
    for label, path in (
        ("training CSV", args.train_csv),
        ("validation CSV", args.val_csv),
        ("image directory", args.img_dir),
    ):
        exists = os.path.isdir(path) if label == "image directory" else os.path.isfile(path)
        if not exists:
            missing.append(f"{label}: {path}")

    if missing:
        missing_list = "\n  - ".join(missing)
        raise FileNotFoundError(
            "Dataset files were not found.\n"
            f"Missing:\n  - {missing_list}\n\n"
            "Create these paths or pass your dataset locations explicitly, for example:\n"
            "  python train.py --train_csv path/to/train.csv "
            "--val_csv path/to/val.csv --img_dir path/to/images\n\n"
            "CSV columns must be:\n"
            "  filename,width,height,class,xmin,ymin,xmax,ymax"
        )


def get_bboxes_for_map(loader, model, iou_thresh, conf_thresh, S, B, C, device):
    """Collect all predictions and GTs for mAP computation."""
    model.eval()
    all_pred, all_true = [], []
    img_idx = 0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs   = imgs.to(device)
            preds  = model(imgs)

            pred_boxes_batch = decode_predictions(preds, S=S, B=B, C=C)
            true_boxes_batch = decode_predictions(labels, S=S, B=B, C=C)

            for pred_boxes, true_boxes in zip(pred_boxes_batch, true_boxes_batch):
                nms_boxes = non_max_suppression(
                    pred_boxes, iou_threshold=iou_thresh, conf_threshold=conf_thresh
                )
                for b in nms_boxes:
                    all_pred.append([img_idx] + b)
                for b in true_boxes:
                    all_true.append([img_idx] + b)
                img_idx += 1

    model.train()
    return all_pred, all_true


def save_checkpoint(state, path):
    checkpoint_dir = os.path.dirname(path) or "."
    os.makedirs(checkpoint_dir, exist_ok=True)

    tmp_path = f"{path}.tmp"
    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    try:
        torch.save(state, tmp_path)
        os.replace(tmp_path, path)
    except Exception as exc:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

        usage = shutil.disk_usage(os.path.abspath(checkpoint_dir))
        free_gb = usage.free / (1024 ** 3)
        raise RuntimeError(
            f"Failed to write checkpoint to {path}. "
            f"Free space on this drive: {free_gb:.2f} GB. "
            "Use --checkpoint_dir on a drive with more space, delete old checkpoints, "
            "or pass --no_save_optimizer to write smaller inference-only checkpoints."
        ) from exc

    size_gb = os.path.getsize(path) / (1024 ** 3)
    print(f"  ✓ Checkpoint saved → {path} ({size_gb:.2f} GB)")


def load_checkpoint(path, model, optimizer):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    else:
        print("Checkpoint has no optimizer state; resuming with a fresh optimizer.")
    return ckpt.get("epoch", 0), ckpt.get("best_map", 0.0)


# ---------------------------------------------------------------------------
# LR schedule  —  pretrained backbone (shorter, lower LR)
# ---------------------------------------------------------------------------

def build_lr_schedule_pretrained(optimizer, warmup_epochs=1, peak_epochs=20,
                                  decay1_epochs=15, decay2_epochs=14):
    """
    Schedule for pretrained backbone (total ~50 epochs):
      epoch 1         : warm-up  LR * 0.1
      epochs 2..20    : LR  (peak)
      epochs 21..35   : LR * 0.1
      epochs 36..50   : LR * 0.01
    """
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return 0.1
        elif epoch < warmup_epochs + peak_epochs:
            return 1.0
        elif epoch < warmup_epochs + peak_epochs + decay1_epochs:
            return 0.1
        else:
            return 0.01
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_one_epoch(loader, model, optimizer, criterion, device, epoch):
    model.train()
    total_loss = 0.0
    t0 = time.time()

    for batch_idx, (imgs, labels) in enumerate(loader):
        imgs   = imgs.to(device)
        labels = labels.to(device)

        preds = model(imgs)
        loss, parts = criterion(preds, labels)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()

        total_loss += loss.item()

        if (batch_idx + 1) % 20 == 0:
            elapsed = time.time() - t0
            print(
                f"  Epoch {epoch} | Step {batch_idx+1}/{len(loader)} | "
                f"Loss {loss.item():.4f}  "
                f"[coord {parts['coord']:.3f} | "
                f"obj {parts['obj_conf']:.3f} | "
                f"noobj {parts['noobj_conf']:.3f} | "
                f"cls {parts['class']:.3f}]  "
                f"({elapsed:.1f}s)"
            )
            t0 = time.time()

    return total_loss / len(loader)


# ---------------------------------------------------------------------------
# LR schedule  (from the original paper)
# ---------------------------------------------------------------------------

def build_lr_schedule(optimizer, warmup_epochs=1, high_lr_epochs=75,
                       decay1_epochs=30, decay2_epochs=30):
    """
    Paper schedule:
      epoch 1         : warm-up  0.001 → 0.01
      epochs 2..75    : 0.01
      epochs 76..105  : 0.001
      epochs 106..135 : 0.0001
    We use StepLR as an approximation.
    """
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return 0.1
        elif epoch < warmup_epochs + high_lr_epochs:
            return 1.0
        elif epoch < warmup_epochs + high_lr_epochs + decay1_epochs:
            return 0.1
        else:
            return 0.01

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    S, B, C = args.S, args.B, len(VOC_CLASSES)

    validate_dataset_paths(args)

    # Model
    model = YOLO(S=S, B=B, C=C, pretrained=args.pretrained).to(device)
    print(f"Parameters      : {model.num_parameters():,}")
    print(f"Backbone        : {'ResNet-50 (pretrained)' if args.pretrained else 'Darknet (scratch)'}")

    # Optimizer — differential LR for pretrained: backbone gets LR/10
    if args.pretrained:
        backbone_params = list(model.backbone.features.parameters())
        backbone_ids    = {id(p) for p in backbone_params}
        other_params    = [p for p in model.parameters() if id(p) not in backbone_ids]
        optimizer = optim.SGD(
            [
                {'params': backbone_params, 'lr': args.lr * 0.1},
                {'params': other_params,    'lr': args.lr},
            ],
            momentum=0.9, weight_decay=5e-4,
        )
        if args.freeze_epochs > 0:
            model.backbone.freeze_features()
            print(f"Backbone frozen for first {args.freeze_epochs} epoch(s).")
    else:
        optimizer = optim.SGD(
            model.parameters(), lr=args.lr,
            momentum=0.9, weight_decay=5e-4,
        )
    criterion = YOLOLoss(S=S, B=B, C=C)

    # Optionally resume
    start_epoch = 0
    best_map    = 0.0
    if args.resume and os.path.isfile(args.resume):
        start_epoch, best_map = load_checkpoint(args.resume, model, optimizer)
        print(f"Resumed from epoch {start_epoch}, best mAP {best_map:.4f}")

    if args.pretrained:
        scheduler = build_lr_schedule_pretrained(optimizer)
    else:
        scheduler = build_lr_schedule(optimizer)

    # Datasets
    train_dataset = VOCDataset(
        args.train_csv, args.img_dir, VOC_CLASSES,
        S=S, B=B, C=C,
        transforms=default_transforms(model.input_size),
    )
    val_dataset = VOCDataset(
        args.val_csv, args.img_dir, VOC_CLASSES,
        S=S, B=B, C=C,
        transforms=eval_transforms(model.input_size),
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True, collate_fn=yolo_collate,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True, collate_fn=yolo_collate,
    )

    print(f"Train: {len(train_dataset)} samples | Val: {len(val_dataset)} samples")

    for epoch in range(start_epoch + 1, args.epochs + 1):
        # Unfreeze backbone after freeze_epochs
        if args.pretrained and args.freeze_epochs > 0 and epoch == args.freeze_epochs + 1:
            model.backbone.unfreeze_features()
            print(f"  Backbone unfrozen — fine-tuning all layers from epoch {epoch}.")

        lr = optimizer.param_groups[-1]["lr"]   # head LR (last group or only group)
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{args.epochs}  |  LR: {lr:.6f}")

        avg_loss = train_one_epoch(train_loader, model, optimizer, criterion, device, epoch)
        scheduler.step()

        print(f"  → Avg train loss: {avg_loss:.4f}")

        # Validation mAP every N epochs
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            print("  Computing mAP …")
            pred_boxes, true_boxes = get_bboxes_for_map(
                val_loader, model,
                iou_thresh=0.5, conf_thresh=0.4,
                S=S, B=B, C=C, device=device,
            )
            map_val = mean_average_precision(pred_boxes, true_boxes,
                                             iou_threshold=0.5, num_classes=C)
            print(f"  → mAP@0.5 : {map_val:.4f}")

            if map_val > best_map:
                best_map = map_val
                checkpoint = {"epoch": epoch, "model": model.state_dict(),
                              "best_map": best_map}
                if args.save_optimizer:
                    checkpoint["optimizer"] = optimizer.state_dict()
                save_checkpoint(
                    checkpoint,
                    os.path.join(args.checkpoint_dir, "best.pth"),
                )

        # Periodic checkpoint
        if epoch % 10 == 0:
            checkpoint = {"epoch": epoch, "model": model.state_dict(),
                          "best_map": best_map}
            if args.save_optimizer:
                checkpoint["optimizer"] = optimizer.state_dict()
            save_checkpoint(
                checkpoint,
                os.path.join(args.checkpoint_dir, f"epoch_{epoch:04d}.pth"),
            )

    print(f"\nTraining complete. Best mAP: {best_map:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLO v1 from scratch")
    parser.add_argument("--train_csv",   default="data/train.csv")
    parser.add_argument("--val_csv",     default="data/val.csv")
    parser.add_argument("--img_dir",     default="data/images")
    parser.add_argument("--epochs",      type=int,   default=135)
    parser.add_argument("--batch_size",  type=int,   default=16)
    parser.add_argument("--workers",     type=int,   default=4)
    parser.add_argument("--eval_every",  type=int,   default=5,
                        help="Compute mAP every N epochs")
    parser.add_argument("--resume",      default="",
                        help="Path to checkpoint to resume from")
    parser.add_argument("--checkpoint_dir", default="checkpoints",
                        help="Directory where checkpoints are written")
    parser.add_argument("--save_optimizer", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Save optimizer state for exact resume; use --no_save_optimizer for smaller checkpoints")
    parser.add_argument("--S",           type=int,   default=7)
    parser.add_argument("--B",           type=int,   default=2)
    parser.add_argument("--lr",          type=float, default=0.01,
                        help="Initial learning rate. Recommended: 0.001 for --pretrained")
    parser.add_argument("--pretrained",  action="store_true", default=False,
                        help="Use ResNet-50 ImageNet backbone instead of Darknet")
    parser.add_argument("--freeze_epochs", type=int, default=5,
                        help="Freeze ResNet backbone for this many epochs (pretrained only)")
    args = parser.parse_args()
    main(args)
