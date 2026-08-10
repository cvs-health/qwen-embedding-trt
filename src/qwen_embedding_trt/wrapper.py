# SPDX-FileCopyrightText: Copyright (c) 2026 CVS Health Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wrap a Qwen3 backbone to emit last-token-pooled, L2-normalized embeddings.

Two pieces here:

* ``QwenLastTokenEmbeddings`` — a thin nn.Module that takes ``input_ids`` and
  ``attention_mask``, runs the Qwen3 backbone (no LM head), gathers the last
  real token's hidden state per row, and L2-normalizes to unit length.

* ``patch_masking_for_export()`` — replaces transformers' vmap-based causal
  mask builders with broadcast-only equivalents. Required before ONNX export
  because both the TorchScript tracer and the dynamo exporter fail on
  ``torch.vmap`` with ``AssertionError: ProxyTorchDispatchMode not registered``.

The wrapper deliberately uses ``AutoModel`` (not ``AutoModelForCausalLM``) so
the output is the backbone's ``last_hidden_state``, not vocab-size LM head
logits. This is the key change vs serving Qwen as a generation model.
"""

from __future__ import annotations

import torch
from transformers import AutoModel


def last_token_pool(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Gather the final unmasked token from each sequence.

    Unlike ``attention_mask.sum(dim=1) - 1``, this remains correct for left
    padding, right padding, and batches containing both padding layouts. Every
    row must contain at least one unmasked token.
    """
    if last_hidden_state.ndim != 3:
        raise ValueError("last_hidden_state must have shape (batch, sequence, hidden)")
    if attention_mask.ndim != 2:
        raise ValueError("attention_mask must have shape (batch, sequence)")
    if last_hidden_state.shape[:2] != attention_mask.shape:
        raise ValueError("attention_mask shape must match the first two hidden-state dimensions")

    mask = attention_mask.to(dtype=torch.bool)
    # Keep data-dependent validation out of the exported graph. Tokenizers
    # always emit at least one token, while direct eager callers get a useful
    # error instead of silently gathering position zero for an invalid row.
    if not torch.jit.is_tracing() and not torch.onnx.is_in_onnx_export():
        if not torch.all(mask.any(dim=1)):
            raise ValueError("attention_mask rows must contain at least one unmasked token")

    positions = torch.arange(mask.shape[1], device=mask.device).unsqueeze(0)
    last_indices = positions.expand_as(mask).masked_fill(~mask, -1).amax(dim=1)
    batch_indices = torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device)
    return last_hidden_state[batch_indices, last_indices]


class QwenLastTokenEmbeddings(torch.nn.Module):
    """Qwen3 backbone + last-token pooling + L2 norm.

    Input:
        input_ids: ``(batch, seq_len)`` INT32
        attention_mask: ``(batch, seq_len)`` INT32 (1 = real token, 0 = padding)

    Output:
        embeddings: ``(batch, hidden_size)`` FP32, unit L2 norm

    The INT32 → INT64 cast inside ``forward`` lets the Triton config declare
    ``TYPE_INT32`` (matching common BERT serving conventions) while
    ``nn.Embedding`` still receives the LongTensor it requires. The L2 norm
    happens inside the engine so the FastAPI/Triton serving layer can stay
    dumb (just pass through).

    ``attn_implementation="eager"`` is mandatory: Flash Attention has no ONNX
    representation, so attention must lower to standard primitives that ONNX
    can express. This costs ~3-5× inference speed vs Flash but is a hard
    prerequisite for the ONNX → TRT path.
    """

    def __init__(self, hf_dir: str, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(
            hf_dir,
            dtype=dtype,
            attn_implementation="eager",
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        ids = input_ids.long()
        mask = attention_mask.long()

        outputs = self.backbone(input_ids=ids, attention_mask=mask, use_cache=False)
        hidden = outputs.last_hidden_state  # (B, seq_len, hidden_size), BF16

        last = last_token_pool(hidden, mask)

        return torch.nn.functional.normalize(last.float(), p=2, dim=-1)  # FP32


def patch_masking_for_export(dtype: torch.dtype = torch.bfloat16) -> None:
    """Replace transformers' vmap-based mask builders with broadcast equivalents.

    transformers >= 4.51 builds the causal mask via ``_vmap_for_bhqkv`` inside
    ``create_causal_mask`` (and ``create_sliding_window_causal_mask``). Both
    ONNX export paths fail on vmap:

    * TorchScript tracer (``dynamo=False``): ``AssertionError: Current active
      mode ProxyTorchDispatchMode not registered``
    * Dynamo exporter (``dynamo=True``): same assertion error

    The replacements below produce the same ``(bsz, 1, q, kv)`` additive float
    mask using only elementwise ops that ONNX can represent (``arange``,
    ``unsqueeze``, comparison, ``masked_fill``).

    The patch is applied to both ``transformers.masking_utils`` (where the
    functions are defined) and ``transformers.models.qwen3.modeling_qwen3``
    (where they are imported at module load time, so the module-level
    reference must also be updated).

    Idempotent — safe to call multiple times.
    """
    import transformers.masking_utils as mu
    import transformers.models.qwen3.modeling_qwen3 as qwen3_mod

    _export_dtype = dtype  # captured by the inner functions below

    def _causal_mask(
        config,
        attention_mask,
        input_embeds=None,
        cache_position=None,
        past_key_values=None,
        output_attentions=False,
        **_,
    ):
        bsz = attention_mask.shape[0]
        device = attention_mask.device
        dtype = input_embeds.dtype if input_embeds is not None else _export_dtype
        kv_len = attention_mask.shape[-1]
        if cache_position is None:
            cache_position = torch.arange(kv_len, device=device)
        seq_len = cache_position.shape[0]
        q_pos = cache_position.unsqueeze(1)  # (q, 1)
        k_idx = torch.arange(kv_len, device=device).unsqueeze(0)  # (1, k)
        causal = (q_pos >= k_idx).unsqueeze(0).unsqueeze(0)  # (1, 1, q, k)
        pad = attention_mask[:, None, None, :].to(torch.bool)  # (bsz, 1, 1, k)
        additive = torch.zeros(bsz, 1, seq_len, kv_len, dtype=dtype, device=device)
        return additive.masked_fill(~(causal & pad), torch.finfo(dtype).min)

    def _sw_mask(
        config,
        attention_mask,
        input_embeds=None,
        cache_position=None,
        past_key_values=None,
        output_attentions=False,
        **_,
    ):
        bsz = attention_mask.shape[0]
        device = attention_mask.device
        dtype = input_embeds.dtype if input_embeds is not None else _export_dtype
        kv_len = attention_mask.shape[-1]
        if cache_position is None:
            cache_position = torch.arange(kv_len, device=device)
        seq_len = cache_position.shape[0]
        window = getattr(config, "sliding_window", None) or kv_len
        q_pos = cache_position.unsqueeze(1)
        k_idx = torch.arange(kv_len, device=device).unsqueeze(0)
        causal = (q_pos >= k_idx) & ((q_pos - k_idx) < window)
        causal = causal.unsqueeze(0).unsqueeze(0)
        pad = attention_mask[:, None, None, :].to(torch.bool)
        additive = torch.zeros(bsz, 1, seq_len, kv_len, dtype=dtype, device=device)
        return additive.masked_fill(~(causal & pad), torch.finfo(dtype).min)

    for name, fn in [
        ("create_causal_mask", _causal_mask),
        ("create_sliding_window_causal_mask", _sw_mask),
    ]:
        if hasattr(mu, name):
            setattr(mu, name, fn)
        if hasattr(qwen3_mod, name):
            setattr(qwen3_mod, name, fn)
