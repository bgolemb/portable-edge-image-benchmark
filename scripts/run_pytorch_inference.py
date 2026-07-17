"""Run the single-image PyTorch inference baseline."""

from pathlib import Path
import sys

from portable_edge_benchmark.inference import (
    prepare_input,
    run_pytorch_inference,
)
from portable_edge_benchmark.model import load_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE_PATH = PROJECT_ROOT / "assets" / "images" / "banana.jpg"


def main() -> int:
    """Run inference on the repository's sample image."""
    try:
        model, weights = load_model()
        input_tensor = prepare_input(DEFAULT_IMAGE_PATH, weights)
        result = run_pytorch_inference(
            model=model,
            input_tensor=input_tensor,
            weights=weights,
            top_k=5,
        )
    except (FileNotFoundError, ValueError, OSError, RuntimeError) as exc:
        print(f"Inference failed: {exc}", file=sys.stderr)
        return 1

    print("PyTorch inference baseline")
    print("--------------------------")
    print(f"Image:        {DEFAULT_IMAGE_PATH}")
    print(f"Weights:      {weights}")
    print(f"Input shape:  {tuple(input_tensor.shape)}")
    print(f"Input dtype:  {input_tensor.dtype}")
    print(f"Output shape: {tuple(result.logits.shape)}")
    print()
    print("Top predictions")

    for rank, prediction in enumerate(result.top_predictions, start=1):
        print(
            f"{rank}. {prediction.label:<25} "
            f"index={prediction.class_index:<4} "
            f"probability={prediction.probability:.4f}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())