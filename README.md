# Portable Edge Image Benchmark

A portable inference-engineering project comparing PyTorch and ONNX Runtime
for resource-conscious image classification.

## Project question

How do model architecture, inference runtime, and numerical precision affect
accuracy, latency, throughput, and model size for resource-conscious image
classification?

## Current milestone

The first milestone will:

- load a pretrained MobileNetV3 model,
- apply its weight-specific preprocessing,
- run inference on one labeled image in PyTorch,
- export and validate the model in ONNX,
- run the same preprocessed input with ONNX Runtime,
- compare numerical outputs and prediction parity.

## Status

The PyTorch single-image baseline is complete. MobileNetV3 Small correctly
classifies the repository sample image using the preprocessing associated with
its TorchVision weights. ONNX export and runtime parity validation are next.