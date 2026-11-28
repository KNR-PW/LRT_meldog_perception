#!/usr/bin/env bash
# Builds a TensorRT engine from an .onnx model and prints its mean inference time.
# Run it on the Jetson: an engine only works on the GPU and TensorRT version it was built with.
#
#   scripts/build_engine.sh models/yolo26n.onnx          # FP16 -> models/yolo26n.engine
#   scripts/build_engine.sh models/yolo26n.onnx --fp32   # FP32 -> models/yolo26n.fp32.engine
set -euo pipefail

onnx="$1"
if [[ "${2:-}" == "--fp32" ]]; then
    engine="${onnx%.onnx}.fp32.engine"
    precision=""
else
    engine="${onnx%.onnx}.engine"
    precision="--fp16"
fi

echo "Building $engine (a few minutes)..."
# shellcheck disable=SC2086
output="$(/usr/src/tensorrt/bin/trtexec --onnx="$onnx" --saveEngine="$engine" $precision 2>&1)" \
    || { echo "$output" | tail -n 20; exit 1; }

latency="$(echo "$output" | grep -oP '\[I\] Latency: .*?mean = \K[0-9.]+')"
echo "$engine: $latency ms per image"
