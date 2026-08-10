# SPDX-FileCopyrightText: Copyright (c) 2026 CVS Health Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU integration test for the real Qwen3 architecture and exported ONNX graph."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

torch = pytest.importorskip("torch")
onnxruntime = pytest.importorskip("onnxruntime")
transformers = pytest.importorskip("transformers")

from qwen_embedding_trt.wrapper import (  # noqa: E402
    QwenLastTokenEmbeddings,
    patch_masking_for_export,
)


def _tiny_qwen_wrapper() -> QwenLastTokenEmbeddings:
    config = transformers.Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        use_cache=False,
    )
    config._attn_implementation = "eager"

    wrapper = QwenLastTokenEmbeddings.__new__(QwenLastTokenEmbeddings)
    torch.nn.Module.__init__(wrapper)
    wrapper.backbone = transformers.Qwen3Model(config)
    return wrapper.eval()


@pytest.fixture
def patched_masking():
    import transformers.masking_utils as masking_utils
    import transformers.models.qwen3.modeling_qwen3 as qwen3_module

    originals = {
        (module, name): getattr(module, name)
        for module in (masking_utils, qwen3_module)
        for name in ("create_causal_mask", "create_sliding_window_causal_mask")
    }
    patch_masking_for_export(dtype=torch.float32)
    try:
        yield
    finally:
        for (module, name), function in originals.items():
            setattr(module, name, function)


def test_tiny_qwen_onnx_matches_pytorch_for_both_padding_sides(tmp_path, patched_masking):
    del patched_masking
    torch.manual_seed(0)
    model = _tiny_qwen_wrapper()
    input_ids = torch.tensor(
        [[0, 0, 3, 4, 5], [6, 7, 8, 0, 0], [9, 10, 11, 12, 13]],
        dtype=torch.int32,
    )
    attention_mask = torch.tensor(
        [[0, 0, 1, 1, 1], [1, 1, 1, 0, 0], [1, 1, 1, 1, 1]],
        dtype=torch.int32,
    )

    with torch.no_grad():
        expected = model(input_ids, attention_mask).numpy()

    onnx_path = tmp_path / "tiny-qwen.onnx"
    export_options = {
        "opset_version": 17,
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["embeddings"],
        "dynamic_axes": {
            "input_ids": {0: "batch_size"},
            "attention_mask": {0: "batch_size"},
            "embeddings": {0: "batch_size"},
        },
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_options["dynamo"] = False
    torch.onnx.export(model, (input_ids, attention_mask), onnx_path, **export_options)

    session = onnxruntime.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )
    actual = session.run(
        ["embeddings"],
        {
            "input_ids": input_ids.numpy(),
            "attention_mask": attention_mask.numpy(),
        },
    )[0]

    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
