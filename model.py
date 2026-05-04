"""
YOLO v1 Model Architecture from Scratch
========================================
Implements the original YOLO (You Only Look Once) paper:
"You Only Look Once: Unified, Real-Time Object Detection" - Redmon et al. 2016
"""

import torch
import torch.nn as nn
import torchvision.models as tv_models


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    """Conv2d → BatchNorm → LeakyReLU"""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size,
                      stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


# ---------------------------------------------------------------------------
# Backbone – 24 convolutional layers (YOLO v1 paper, Table 1)
# ---------------------------------------------------------------------------

class YOLOBackbone(nn.Module):
    """
    Darknet-like backbone that takes 448×448 RGB images and produces a
    7×7 feature map with 1024 channels.
    """

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            # Block 1
            ConvBlock(3,   64,  7, stride=2, padding=3),   # → 224×224
            nn.MaxPool2d(2, 2),                              # → 112×112

            # Block 2
            ConvBlock(64,  192, 3, padding=1),
            nn.MaxPool2d(2, 2),                              # → 56×56

            # Block 3
            ConvBlock(192, 128, 1),
            ConvBlock(128, 256, 3, padding=1),
            ConvBlock(256, 256, 1),
            ConvBlock(256, 512, 3, padding=1),
            nn.MaxPool2d(2, 2),                              # → 28×28

            # Block 4  (×4 bottleneck pairs)
            *self._make_block4(),
            ConvBlock(512, 1024, 3, padding=1),
            nn.MaxPool2d(2, 2),                              # → 14×14

            # Block 5  (×2 bottleneck pairs)
            *self._make_block5(),
            ConvBlock(1024, 1024, 3, padding=1),
            ConvBlock(1024, 1024, 3, stride=2, padding=1),  # → 7×7

            # Block 6
            ConvBlock(1024, 1024, 3, padding=1),
            ConvBlock(1024, 1024, 3, padding=1),
        )

    @staticmethod
    def _make_block4():
        layers = []
        for _ in range(4):
            layers += [ConvBlock(512, 256, 1), ConvBlock(256, 512, 3, padding=1)]
        return layers

    @staticmethod
    def _make_block5():
        layers = []
        for _ in range(2):
            layers += [ConvBlock(1024, 512, 1), ConvBlock(512, 1024, 3, padding=1)]
        return layers

    def forward(self, x):
        return self.layers(x)


# ---------------------------------------------------------------------------
# Pretrained Backbone  (ResNet-50, ImageNet weights)
# ---------------------------------------------------------------------------

class PretrainedBackbone(nn.Module):
    """
    ResNet-50 (ImageNet pretrained) backbone → 7×7×1024 feature map.

    For 448×448 input ResNet-50 produces (B, 2048, 14, 14) before avgpool.
    An adapter neck compresses channels to 1024 and halves spatial size so
    the detection head receives the same (B, 1024, 7, 7) tensor it expects.
    """

    def __init__(self):
        super().__init__()
        base = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V1)
        # Drop avgpool + fc  →  (B, 2048, 14, 14) for 448×448 input
        self.features = nn.Sequential(*list(base.children())[:-2])
        # Adapter neck: match YOLOBackbone output (B, 1024, 7, 7)
        self.adapt = nn.Sequential(
            ConvBlock(2048, 1024, 1),                        # channel compress
            ConvBlock(1024, 1024, 3, stride=2, padding=1),  # 14×14 → 7×7
            ConvBlock(1024, 1024, 3, padding=1),
            ConvBlock(1024, 1024, 3, padding=1),
        )

    def forward(self, x):
        return self.adapt(self.features(x))

    def freeze_features(self):
        """Freeze ResNet weights (train adapter + head only)."""
        for p in self.features.parameters():
            p.requires_grad = False

    def unfreeze_features(self):
        """Unfreeze ResNet weights for end-to-end fine-tuning."""
        for p in self.features.parameters():
            p.requires_grad = True


# ---------------------------------------------------------------------------
# Detection Head
# ---------------------------------------------------------------------------

class YOLOHead(nn.Module):
    """
    Fully-connected detection head.
    Outputs: (batch, S*S*(B*5 + C))
    """

    def __init__(self, S: int, B: int, C: int):
        super().__init__()
        self.S = S
        self.B = B
        self.C = C
        out_size = S * S * (B * 5 + C)

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(S * S * 1024, 4096),
            nn.Dropout(0.5),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(4096, out_size),
        )

    def forward(self, x):
        # x: (batch, 1024, S, S)
        out = self.head(x)                              # (batch, S*S*(B*5+C))
        return out.view(-1, self.S, self.S, self.B * 5 + self.C)


# ---------------------------------------------------------------------------
# Full YOLO Model
# ---------------------------------------------------------------------------

class YOLO(nn.Module):
    """
    YOLO v1  –  full model.

    Args:
        S  (int): Grid size.  Paper uses S=7.
        B  (int): Bounding boxes per cell.  Paper uses B=2.
        C  (int): Number of classes.  VOC uses C=20.
        input_size (int): Expected input image size (square). Default 448.
    """

    def __init__(self, S: int = 7, B: int = 2, C: int = 20, input_size: int = 448,
                 pretrained: bool = False):
        super().__init__()
        self.S = S
        self.B = B
        self.C = C
        self.input_size = input_size
        self.pretrained = pretrained

        if pretrained:
            self.backbone = PretrainedBackbone()
        else:
            self.backbone = YOLOBackbone()
        self.head = YOLOHead(S, B, C)

    def forward(self, x):
        """
        Args:
            x: (batch, 3, H, W)  –  H = W = input_size

        Returns:
            predictions: (batch, S, S, B*5 + C)
              Layout per cell: [x, y, w, h, conf] × B  +  [class_probs × C]
        """
        features = self.backbone(x)   # (batch, 1024, S, S)
        return self.head(features)    # (batch, S, S, B*5+C)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def num_trainable_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    model = YOLO(S=7, B=2, C=20)
    print(f"Parameters : {model.num_parameters():,}")
    dummy = torch.randn(2, 3, 448, 448)
    out = model(dummy)
    print(f"Input  shape : {dummy.shape}")
    print(f"Output shape : {out.shape}")   # expected (2, 7, 7, 30)
