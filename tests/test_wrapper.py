# SPDX-FileCopyrightText: Copyright (c) 2026 CVS Health Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for QwenLastTokenEmbeddings.

Uses a tiny mocked backbone so these run on CPU in seconds, no HF download
required. Verifies the wrapper's invariants: output shape, dtype, unit norm,
INT32 input handling, last-token gather correctness.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")


class _MockBackboneOutput:
    def __init__(self, last_hidden_state):
        self.last_hidden_state = last_hidden_state


class _MockBackbone(torch.nn.Module):
    """Mocks just enough of an HF AutoModel to drive the wrapper.

    Per-token hidden states point in different directions, so selecting the
    wrong token remains observable after L2 normalization.
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size

    def forward(self, input_ids, attention_mask, use_cache=False):
        bsz, seq_len = input_ids.shape
        positions = torch.arange(1, seq_len + 1, dtype=torch.float32).view(1, seq_len, 1)
        features = torch.arange(1, self.hidden_size + 1, dtype=torch.float32).view(1, 1, -1)
        hidden = (positions * features + features.square()).to(torch.bfloat16)
        hidden = hidden.expand(bsz, -1, -1).contiguous()
        return _MockBackboneOutput(hidden)


def _make_wrapper(hidden_size=8):
    """Build a wrapper with a mocked backbone (no HF download)."""
    from qwen_embedding_trt.wrapper import QwenLastTokenEmbeddings

    # Bypass __init__ so we don't try to load real HF weights
    w = QwenLastTokenEmbeddings.__new__(QwenLastTokenEmbeddings)
    torch.nn.Module.__init__(w)
    w.backbone = _MockBackbone(hidden_size)
    return w


class TestWrapper:
    def test_output_shape_matches_hidden_size(self):
        w = _make_wrapper(hidden_size=128)
        ids = torch.zeros((4, 16), dtype=torch.int32)
        mask = torch.ones((4, 16), dtype=torch.int32)
        out = w(ids, mask)
        assert out.shape == (4, 128)

    def test_output_is_fp32(self):
        """L2-normalized output should always be FP32 regardless of backbone dtype."""
        w = _make_wrapper(hidden_size=8)
        ids = torch.zeros((1, 4), dtype=torch.int32)
        mask = torch.ones((1, 4), dtype=torch.int32)
        out = w(ids, mask)
        assert out.dtype == torch.float32

    def test_output_is_unit_norm(self):
        w = _make_wrapper(hidden_size=8)
        ids = torch.zeros((3, 16), dtype=torch.int32)
        # Different per-row mask sums so we exercise different last positions.
        mask = torch.tensor(
            [
                [1] * 5 + [0] * 11,  # last real token at index 4
                [1] * 10 + [0] * 6,  # last real token at index 9
                [1] * 16,  # last real token at index 15
            ],
            dtype=torch.int32,
        )
        out = w(ids, mask)
        norms = torch.linalg.vector_norm(out, dim=-1)
        torch.testing.assert_close(norms, torch.ones(3), atol=1e-5, rtol=1e-5)

    def test_last_token_index_uses_attention_mask(self):
        """Different last-token positions must retain different directions."""
        w = _make_wrapper(hidden_size=4)
        ids = torch.zeros((2, 8), dtype=torch.int32)
        mask = torch.tensor(
            [
                [1] * 8,  # last real index 7
                [1] * 4 + [0] * 4,  # last real index 3
            ],
            dtype=torch.int32,
        )
        out = w(ids, mask)
        assert not torch.allclose(out[0], out[1])

    @pytest.mark.parametrize(
        ("mask", "expected_positions"),
        [
            ([[0, 0, 1, 1, 1], [0, 1, 1, 1, 1]], [4, 4]),
            ([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]], [2, 3]),
            ([[1, 1, 1, 1, 1], [1, 1, 1, 1, 1]], [4, 4]),
            ([[0, 1, 1, 0, 0], [1, 0, 1, 0, 0]], [2, 2]),
        ],
        ids=["left-padding", "right-padding", "no-padding", "noncontiguous-mask"],
    )
    def test_last_token_pooling_is_padding_independent(self, mask, expected_positions):
        from qwen_embedding_trt.wrapper import last_token_pool

        hidden = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
        attention_mask = torch.tensor(mask, dtype=torch.int32)

        actual = last_token_pool(hidden, attention_mask)
        expected = hidden[torch.arange(2), torch.tensor(expected_positions)]

        torch.testing.assert_close(actual, expected)

    def test_last_token_pool_rejects_all_padding_rows(self):
        from qwen_embedding_trt.wrapper import last_token_pool

        hidden = torch.zeros((2, 4, 3))
        mask = torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0]])

        with pytest.raises(ValueError, match="at least one unmasked token"):
            last_token_pool(hidden, mask)

    def test_int32_inputs_are_cast_to_long(self):
        """The wrapper should not raise on INT32 inputs; the cast to int64
        for nn.Embedding happens internally."""
        w = _make_wrapper(hidden_size=4)
        ids = torch.zeros((1, 4), dtype=torch.int32)
        mask = torch.ones((1, 4), dtype=torch.int32)
        out = w(ids, mask)
        assert out.shape == (1, 4)

    @pytest.mark.parametrize("batch_size", [1, 2, 8, 32])
    def test_handles_various_batch_sizes(self, batch_size):
        w = _make_wrapper(hidden_size=16)
        ids = torch.zeros((batch_size, 12), dtype=torch.int32)
        mask = torch.ones((batch_size, 12), dtype=torch.int32)
        out = w(ids, mask)
        assert out.shape == (batch_size, 16)
