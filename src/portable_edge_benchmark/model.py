"""Model loading for the Portable Edge Image Benchmark."""

import torch
from torchvision.models import (
    MobileNet_V3_Small_Weights,
    mobilenet_v3_small,
)


def load_model() -> tuple[torch.nn.Module, MobileNet_V3_Small_Weights]:
    """Load pretrained MobileNetV3 Small for CPU inference.

    Returns:
        The evaluation-mode model and its explicit ImageNet weight definition.
    """
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = mobilenet_v3_small(weights=weights)
    model.eval()

    return model, weights