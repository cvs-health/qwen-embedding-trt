# SPDX-FileCopyrightText: Copyright (c) 2026 CVS Health Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convert Qwen3-Embedding HuggingFace checkpoints to TensorRT engines."""

from qwen_embedding_trt.export import export_onnx
from qwen_embedding_trt.validate import cosine_per_row, run_engine_via_triton
from qwen_embedding_trt.wrapper import (
    QwenLastTokenEmbeddings,
    last_token_pool,
    patch_masking_for_export,
)

__version__ = "0.1.0"

__all__ = [
    "QwenLastTokenEmbeddings",
    "last_token_pool",
    "patch_masking_for_export",
    "export_onnx",
    "cosine_per_row",
    "run_engine_via_triton",
]
