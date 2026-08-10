# SPDX-FileCopyrightText: Copyright (c) 2026 CVS Health Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# All three pipeline steps (ONNX export, engine build, validation) run in this
# image. It is based on the standard Triton server — not the TRT-LLM variant —
# because only the standard image ships the tensorrt Triton backend that loads
# .plan files produced by trtexec.
#
# IMPORTANT: The TRT version in this image determines the binary format of the
# .plan file. Your Triton serving container must use the same image tag.
#
# Build:
#   docker build -t qwen-embedding-trt .
#
# Export:
#   docker run --rm --gpus all -v "$(pwd)":/work -w /work \
#     qwen-embedding-trt \
#     python3 scripts/01_export_onnx.py --weights ./weights --out ./model.onnx
#
# Engine build:
#   docker run --rm --gpus all -v "$(pwd)":/work -w /work \
#     qwen-embedding-trt \
#     bash scripts/02_build_engine.sh ./model.onnx ./model.plan

FROM nvcr.io/nvidia/tritonserver:25.12-py3

COPY requirements.txt requirements-dev.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements-dev.txt \
    && rm /tmp/requirements.txt /tmp/requirements-dev.txt

WORKDIR /work
