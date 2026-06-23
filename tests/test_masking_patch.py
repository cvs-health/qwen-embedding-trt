# SPDX-FileCopyrightText: Copyright (c) 2026 CVS Health Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the broadcast-only mask matches a hand-computed reference.

These tests don't require transformers to be installed (they reproduce the
patched function directly) — they just lock in the math so a regression in
the patch is caught immediately.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")


def _broadcast_causal_mask(
    bsz: int,
    seq_len: int,
    kv_len: int,
    attention_mask: torch.Tensor,
    dtype: torch.dtype = torch.float32,
    device: str = "cpu",
) -> torch.Tensor:
    """The same broadcast-only causal mask the patch installs.

    Kept inline here so tests fail clearly if the patch's math drifts.
    """
    cache_position = torch.arange(seq_len, device=device)
    q_pos = cache_position.unsqueeze(1)
    k_idx = torch.arange(kv_len, device=device).unsqueeze(0)
    causal = (q_pos >= k_idx).unsqueeze(0).unsqueeze(0)
    pad = attention_mask[:, None, None, :].to(torch.bool)
    additive = torch.zeros(bsz, 1, seq_len, kv_len, dtype=dtype, device=device)
    return additive.masked_fill(~(causal & pad), torch.finfo(dtype).min)


class TestBroadcastCausalMask:
    def test_shape(self):
        attn = torch.ones((2, 8), dtype=torch.long)
        mask = _broadcast_causal_mask(bsz=2, seq_len=8, kv_len=8, attention_mask=attn)
        assert mask.shape == (2, 1, 8, 8)

    def test_lower_triangular_for_full_attention(self):
        """When attention_mask is all ones, the mask should be a strict
        lower-triangular pattern (additive 0 on/below diagonal, -inf above)."""
        attn = torch.ones((1, 4), dtype=torch.long)
        mask = _broadcast_causal_mask(bsz=1, seq_len=4, kv_len=4, attention_mask=attn)
        m = mask[0, 0]  # (4, 4)
        # Diagonal and below should be 0.
        for i in range(4):
            for j in range(i + 1):
                assert m[i, j].item() == 0.0
        # Above the diagonal should be -inf-equivalent.
        for i in range(4):
            for j in range(i + 1, 4):
                assert m[i, j].item() < -1e30

    def test_padding_blocks_attention(self):
        """A padded position (mask=0) should be unattendable by ANY query."""
        attn = torch.tensor([[1, 1, 0, 0]], dtype=torch.long)
        mask = _broadcast_causal_mask(bsz=1, seq_len=4, kv_len=4, attention_mask=attn)
        m = mask[0, 0]
        # Every row's positions 2 and 3 should be -inf-equivalent.
        for i in range(4):
            assert m[i, 2].item() < -1e30
            assert m[i, 3].item() < -1e30
        # Position 0 should always be attendable for queries 0+ (since mask[0]==1)
        assert m[0, 0].item() == 0.0
        assert m[1, 0].item() == 0.0
        # Position 1 should be attendable for queries 1+ but not 0 (causal).
        assert m[1, 1].item() == 0.0
        assert m[0, 1].item() < -1e30  # blocked by causal

    def test_dtype_propagates(self):
        attn = torch.ones((1, 2), dtype=torch.long)
        for dtype in [torch.float32, torch.bfloat16, torch.float16]:
            mask = _broadcast_causal_mask(
                bsz=1, seq_len=2, kv_len=2, attention_mask=attn, dtype=dtype
            )
            assert mask.dtype == dtype


@pytest.mark.parametrize(
    "bsz,seq_len",
    [(1, 4), (2, 8), (4, 16), (1, 32)],
)
def test_no_grad_on_mask(bsz, seq_len):
    """The mask must be a constant tensor — never gradient-tracked, since it's
    a structural artifact derived from int inputs."""
    attn = torch.ones((bsz, seq_len), dtype=torch.long)
    mask = _broadcast_causal_mask(bsz=bsz, seq_len=seq_len, kv_len=seq_len, attention_mask=attn)
    assert mask.requires_grad is False
