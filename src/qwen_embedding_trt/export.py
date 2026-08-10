# SPDX-FileCopyrightText: Copyright (c) 2026 CVS Health Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ONNX export for the wrapped Qwen3 embedding model.

Defaults are tuned for the failure modes we hit on PyTorch 2.5 + transformers
4.53.3 + onnxscript 0.7:

* ``dynamo=False`` — forces the TorchScript exporter. The dynamo path emits
  at opset ~21 then asks ``onnxscript`` to downconvert to 17, which fails
  with a C-API assertion in ``onnxscript 0.7`` and silently writes a 10 MB
  stub instead of the full model.

* Pre-export call to ``patch_masking_for_export()`` to swap transformers'
  vmap-based mask builder for a broadcast-only equivalent — see
  ``wrapper.py`` for why.

* Auto-conversion to external data format if the resulting ONNX > 2 GB.
  Single-file protobuf can't be reloaded above ~2 GB; the external data
  variant splits weights into a sidecar ``.onnx.data`` file. TRT's
  ``OnnxParser.parse_from_file`` reads both natively.
"""

from __future__ import annotations

from pathlib import Path

import torch

from qwen_embedding_trt.wrapper import QwenLastTokenEmbeddings, patch_masking_for_export


def export_onnx(
    weights_dir: str | Path,
    onnx_path: str | Path,
    max_seq_len: int = 384,
    opset_version: int = 17,
    embedding_dim: int | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> Path:
    """Export a wrapped Qwen3 embedding model to ONNX.

    Args:
        weights_dir: HuggingFace checkpoint directory (must contain config.json,
            tokenizer files, and model weights).
        onnx_path: Where to write the ``.onnx`` file. If the resulting model
            is > 2 GB, a sidecar ``<name>.onnx.data`` is written alongside.
        max_seq_len: Sequence length used for the dummy export inputs. The
            exported graph has dynamic batch but fixed seq_len, so this also
            sets the seq_len the engine will accept at inference time.
        opset_version: ONNX opset version. Default 17 because the TorchScript
            tracer can emit it natively (no downconversion needed).
        embedding_dim: If set, assert the model's hidden_size matches before
            export. Fails fast if you're pointing at the wrong checkpoint.

    Returns:
        Resolved Path to the written ``.onnx`` file.

    Raises:
        FileNotFoundError: weights_dir doesn't exist.
        ValueError: embedding_dim was specified and doesn't match the model config.
        RuntimeError: ONNX export produced a stub (< 1 MB), suggesting the
            export silently failed.
    """
    weights_dir = Path(weights_dir).resolve()
    onnx_path = Path(onnx_path).resolve()

    if not weights_dir.exists():
        raise FileNotFoundError(f"weights_dir not found: {weights_dir}")
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA not available — Qwen3 in BF16 needs a GPU for export. "
            "Run inside an NGC container with --gpus all."
        )

    model = QwenLastTokenEmbeddings(str(weights_dir), dtype=dtype).eval().cuda()

    if embedding_dim is not None:
        actual = model.backbone.config.hidden_size
        if actual != embedding_dim:
            raise ValueError(
                f"embedding_dim mismatch: expected {embedding_dim}, "
                f"but model at {weights_dir} has hidden_size={actual}."
            )

    # Dummy inputs: short attention so the last-token gather index isn't
    # constant-folded away by the tracer.
    dummy_input_ids = torch.zeros((1, max_seq_len), dtype=torch.int32).cuda()
    dummy_attention_mask = torch.cat(
        [
            torch.ones((1, 100), dtype=torch.int32),
            torch.zeros((1, max_seq_len - 100), dtype=torch.int32),
        ],
        dim=1,
    ).cuda()

    patch_masking_for_export(dtype=dtype)

    torch.onnx.export(
        model,
        (dummy_input_ids, dummy_attention_mask),
        str(onnx_path),
        dynamo=False,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input_ids", "attention_mask"],
        output_names=["embeddings"],
        dynamic_axes={
            "input_ids": {0: "batch_size"},
            "attention_mask": {0: "batch_size"},
            "embeddings": {0: "batch_size"},
        },
    )

    onnx_size = onnx_path.stat().st_size
    if onnx_size < 1024 * 1024:
        raise RuntimeError(
            f"ONNX export produced a {onnx_size / 1024:.0f} KB stub at {onnx_path}. "
            "This usually means the dynamo exporter ran and onnxscript downconversion "
            "failed silently. Check that wrapper.patch_masking_for_export() ran "
            "before torch.onnx.export."
        )

    if onnx_size > 2 * 1024**3:
        _convert_to_external_data(onnx_path)

    return onnx_path


def _convert_to_external_data(onnx_path: Path) -> None:
    """Split a >2 GB ONNX file into descriptor + sidecar weights file.

    Required for any model that exceeds protobuf's single-message limit
    (2 GB). After conversion, ``<name>.onnx`` holds the graph descriptor
    (~5 MB) and ``<name>.onnx.data`` holds the weights.
    """
    import onnx
    from onnx.external_data_helper import convert_model_to_external_data

    data_filename = onnx_path.name + ".data"
    model_proto = onnx.load(str(onnx_path), load_external_data=True)
    convert_model_to_external_data(
        model_proto,
        all_tensors_to_one_file=True,
        location=data_filename,
        size_threshold=1024,
        convert_attribute=False,
    )
    onnx.save(model_proto, str(onnx_path))
