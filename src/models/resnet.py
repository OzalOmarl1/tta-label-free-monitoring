"""
ResNet-18 CIFAR-10 Model

Standard ResNet-18 architecture adapted for CIFAR-10 (32x32 images):
- The input layer uses a 3x3 conv (stride=1, padding=1) instead of the ImageNet 7x7 conv.
- The first maxpool layer is removed (to keep 32x32 inputs from shrinking to 4x4 too early).
- The Batch Normalization layers are TTA-compatible (TENT, BN-adapt).
"""

import torch
import torch.nn as nn
import torchvision.models as models


def get_cifar_resnet18(num_classes: int = 10, pretrained: bool = False) -> nn.Module:
    """
    Returns the ResNet-18 model optimized for CIFAR-10.
    """
    model = models.resnet18(weights=None)
    
    # 32x32 CIFAR adaptation
    model.conv1 = nn.Conv2d(
        in_channels=3,
        out_channels=64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False,
    )
    # Disable the first max pooling layer (identity)
    model.maxpool = nn.Identity()
    
    # Map the final fully connected (fc) layer to 10 classes
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    
    return model

