"""
Debug script to inspect raw model outputs during inference.
"""
import torch
from PIL import Image
from model import YOLO
from dataset import eval_transforms

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird",  "boat",      "bottle",
    "bus",       "car",     "cat",   "chair",     "cow",
    "diningtable","dog",    "horse", "motorbike", "person",
    "pottedplant","sheep",  "sofa",  "train",     "tvmonitor",
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = YOLO(S=7, B=2, C=len(VOC_CLASSES)).to(device)

ckpt = torch.load("checkpoints/best.pth", map_location=device)
model.load_state_dict(ckpt["model"])
model.eval()
print(f"Checkpoint epoch: {ckpt.get('epoch', 'unknown')}")
print(f"Checkpoint best_map: {ckpt.get('best_map', 'unknown')}")

image_path = "data/_raw/VOCdevkit/VOC2007/JPEGImages/000008.jpg"
image = Image.open(image_path).convert("RGB")
tfm = eval_transforms(model.input_size)
tensor = tfm(image).unsqueeze(0).to(device)

with torch.no_grad():
    raw = model(tensor)

print(f"Raw output shape: {raw.shape}")
print(f"Output min: {raw.min().item():.4f}")
print(f"Output max: {raw.max().item():.4f}")
print(f"Output mean: {raw.mean().item():.4f}")

# Look at a single cell
cell = raw[0, 3, 3]
print(f"\nCell [3,3] values: {cell.tolist()}")

# Inspect box confidences and class scores
for b in range(2):
    offset = b * 5
    conf = cell[offset + 4].item()
    print(f"  Box {b}: x={cell[offset+0].item():.4f}, y={cell[offset+1].item():.4f}, w={cell[offset+2].item():.4f}, h={cell[offset+3].item():.4f}, conf={conf:.4f}")

class_scores = cell[10:]
class_id = int(class_scores.argmax())
print(f"  Class scores max: {class_scores.max().item():.4f} (class {class_id}: {VOC_CLASSES[class_id]})")
print(f"  Class scores min: {class_scores.min().item():.4f}")

# Check all cells for high confidence
S = 7
high_conf = []
for row in range(S):
    for col in range(S):
        c = raw[0, row, col]
        for b in range(2):
            conf = c[b*5 + 4].item()
            if conf > 0.1:
                cls_scores = c[10:]
                cls_id = int(cls_scores.argmax())
                high_conf.append((row, col, b, conf, cls_id, cls_scores[cls_id].item()))

print(f"\nCells with conf > 0.1: {len(high_conf)}")
for item in high_conf[:20]:
    row, col, b, conf, cls_id, cls_score = item
    print(f"  [{row},{col}] box{b}: conf={conf:.4f}, class={cls_id}({VOC_CLASSES[cls_id]}), cls_score={cls_score:.4f}, combined={conf*cls_score:.4f}")
