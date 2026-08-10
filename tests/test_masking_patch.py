# SPDX-FileCopyrightText: Copyright (c) 2026 CVS Health Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the production masking functions installed during ONNX export."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from qwen_embedding_trt.wrapper import (  # noqa: E402
    _create_export_causal_mask,
    _create_export_sliding_window_causal_mask,
    patch_masking_for_export,
)


def _mask_inputs(attention_mask: torch.Tensor, *, sliding_window: int | None = None):
    config = transformers.PretrainedConfig()
    config._attn_implementation = "eager"
    config.sliding_window = sliding_window
    batch_size, sequence_length = attention_mask.shape
    return {
        "config": config,
        "input_embeds": torch.zeros((batch_size, sequence_length, 8), dtype=torch.float32),
        "attention_mask": attention_mask,
        "cache_position": torch.arange(sequence_length),
        "past_key_values": None,
    }


@pytest.mark.parametrize(
    "attention_mask",
    [
        torch.ones((2, 5), dtype=torch.long),
        torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]], dtype=torch.long),
        torch.tensor([[0, 0, 1, 1, 1], [0, 1, 1, 1, 1]], dtype=torch.long),
    ],
    ids=["unmasked", "right-padded", "left-padded"],
)
def test_causal_mask_matches_transformers_reference(attention_mask):
    import transformers.masking_utils as masking_utils

    inputs = _mask_inputs(attention_mask)
    expected = masking_utils.create_causal_mask(**inputs)
    actual = _create_export_causal_mask(**inputs)

    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("window", [1, 2, 4])
def test_sliding_window_mask_matches_transformers_reference(window):
    import transformers.masking_utils as masking_utils

    attention_mask = torch.tensor(
        [[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]],
        dtype=torch.long,
    )
    inputs = _mask_inputs(attention_mask, sliding_window=window)
    expected = masking_utils.create_sliding_window_causal_mask(**inputs)
    actual = _create_export_sliding_window_causal_mask(**inputs)

    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_export_mask_uses_input_embedding_dtype(dtype):
    inputs = _mask_inputs(torch.ones((1, 3), dtype=torch.long))
    inputs["input_embeds"] = inputs["input_embeds"].to(dtype)

    mask = _create_export_causal_mask(**inputs)

    assert mask.dtype == dtype


def test_export_mask_rejects_unsupported_cached_decoding():
    inputs = _mask_inputs(torch.ones((1, 3), dtype=torch.long))
    inputs["past_key_values"] = object()

    with pytest.raises(ValueError, match="cached decoding"):
        _create_export_causal_mask(**inputs)


def test_patch_installs_production_functions_in_both_modules():
    import transformers.masking_utils as masking_utils
    import transformers.models.qwen3.modeling_qwen3 as qwen3_module

    originals = {
        (module, name): getattr(module, name)
        for module in (masking_utils, qwen3_module)
        for name in ("create_causal_mask", "create_sliding_window_causal_mask")
    }
    try:
        patch_masking_for_export()

        assert masking_utils.create_causal_mask is _create_export_causal_mask
        assert qwen3_module.create_causal_mask is _create_export_causal_mask
        assert (
            masking_utils.create_sliding_window_causal_mask
            is _create_export_sliding_window_causal_mask
        )
        assert (
            qwen3_module.create_sliding_window_causal_mask
            is _create_export_sliding_window_causal_mask
        )
    finally:
        for (module, name), function in originals.items():
            setattr(module, name, function)


def test_patch_fails_fast_when_transformers_contract_is_missing():
    import transformers.masking_utils as masking_utils
    import transformers.models.qwen3.modeling_qwen3 as qwen3_module

    original = qwen3_module.create_causal_mask
    del qwen3_module.create_causal_mask
    try:
        with pytest.raises(RuntimeError, match="expected .*create_causal_mask"):
            patch_masking_for_export()
    finally:
        qwen3_module.create_causal_mask = original

    assert masking_utils.create_causal_mask is not _create_export_causal_mask
