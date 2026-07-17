"""Image preprocessing and PyTorch inference."""

from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision.models import MobileNet_V3_Small_Weights


@dataclass(frozen=True)
class Prediction:
    """One image-classification prediction."""

    class_index: int
    label: str
    probability: float


@dataclass(frozen=True)
class InferenceResult:
    """Outputs from one PyTorch inference run."""

    logits: torch.Tensor
    top_predictions: tuple[Prediction, ...]


def prepare_input(
    image_path: Path,
    weights: MobileNet_V3_Small_Weights,
) -> torch.Tensor:
    """Load and preprocess one image for model inference.

    Args:
        image_path: Path to the input image.
        weights: TorchVision weights defining the preprocessing pipeline.

    Returns:
        A float tensor with shape [1, 3, height, width].

    Raises:
        FileNotFoundError: If the image does not exist.
        ValueError: If Pillow cannot decode the image.
    """
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    try:
        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image)
            rgb_image = image.convert("RGB")
            input_tensor = weights.transforms()(rgb_image)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Could not read image: {image_path}") from exc

    return input_tensor.unsqueeze(0)


@torch.inference_mode()
def run_pytorch_inference(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    weights: MobileNet_V3_Small_Weights,
    top_k: int = 5,
) -> InferenceResult:
    """Run one PyTorch inference pass and return ranked predictions.

    Args:
        model: Evaluation-mode image-classification model.
        input_tensor: Batched model input.
        weights: Weights containing the output category labels.
        top_k: Number of predictions to return.

    Returns:
        Raw model logits and the highest-probability predictions.

    Raises:
        ValueError: If an input or output has an unexpected shape.
    """
    if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
        raise ValueError(
            "Expected one batched image with shape [1, C, H, W], "
            f"but received {tuple(input_tensor.shape)}."
        )

    categories = list(weights.meta["categories"])

    if not 1 <= top_k <= len(categories):
        raise ValueError(
            f"top_k must be between 1 and {len(categories)}, "
            f"but received {top_k}."
        )

    logits = model(input_tensor).cpu()

    if logits.shape != (1, len(categories)):
        raise ValueError(
            f"Expected output shape (1, {len(categories)}), "
            f"but received {tuple(logits.shape)}."
        )

    probabilities = torch.softmax(logits[0], dim=0)
    top_probabilities, top_indices = torch.topk(probabilities, k=top_k)

    predictions = tuple(
        Prediction(
            class_index=class_index,
            label=categories[class_index],
            probability=probability,
        )
        for probability, class_index in zip(
            top_probabilities.tolist(),
            top_indices.tolist(),
        )
    )

    return InferenceResult(
        logits=logits,
        top_predictions=predictions,
    )