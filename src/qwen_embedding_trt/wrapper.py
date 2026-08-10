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

import inspect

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
    mask = attention_mask.to(dtype=torch.bool)
    # Keep Python and data-dependent validation out of the exported graph.
    # Tokenizers always emit at least one token, while direct eager callers get
    # useful errors instead of a trace frozen to the example input's shapes.
    if not torch.jit.is_tracing() and not torch.onnx.is_in_onnx_export():
        if last_hidden_state.ndim != 3:
            raise ValueError("last_hidden_state must have shape (batch, sequence, hidden)")
        if attention_mask.ndim != 2:
            raise ValueError("attention_mask must have shape (batch, sequence)")
        if last_hidden_state.shape[:2] != attention_mask.shape:
            raise ValueError(
                "attention_mask shape must match the first two hidden-state dimensions"
            )
        if not torch.all(mask.any(dim=1)):
            raise ValueError("attention_mask rows must contain at least one unmasked token")

    positions = torch.arange(mask.shape[1], device=mask.device).unsqueeze(0)
    last_indices = positions.expand_as(mask).masked_fill(~mask, -1).amax(dim=1)
    gather_indices = last_indices[:, None, None].expand(-1, 1, last_hidden_state.shape[-1])
    return last_hidden_state.gather(dim=1, index=gather_indices).squeeze(1)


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


def _validate_export_mask_inputs(
    input_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    cache_position: torch.Tensor | None,
    past_key_values,
    position_ids: torch.Tensor | None,
    or_mask_function,
    and_mask_function,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate the intentionally narrow full-sequence export contract."""
    if attention_mask is None or attention_mask.ndim != 2:
        raise ValueError("ONNX export requires a 2D attention_mask")
    if cache_position is None:
        cache_position = torch.arange(attention_mask.shape[-1], device=attention_mask.device)
    if past_key_values is not None:
        raise ValueError("ONNX export does not support cached decoding")
    if or_mask_function is not None or and_mask_function is not None:
        raise ValueError("ONNX export does not support custom mask functions")
    del input_embeds, position_ids
    return attention_mask, cache_position


def _create_export_causal_mask(
    config,
    input_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    cache_position: torch.Tensor | None,
    past_key_values=None,
    position_ids: torch.Tensor | None = None,
    or_mask_function=None,
    and_mask_function=None,
    **_,
) -> torch.Tensor:
    """Create an ONNX-exportable additive causal mask."""
    del config
    attention_mask, cache_position = _validate_export_mask_inputs(
        input_embeds,
        attention_mask,
        cache_position,
        past_key_values,
        position_ids,
        or_mask_function,
        and_mask_function,
    )
    bsz = input_embeds.shape[0]
    kv_len = attention_mask.shape[-1]
    seq_len = cache_position.shape[0]
    q_pos = cache_position.unsqueeze(1)
    k_idx = torch.arange(kv_len, device=input_embeds.device).unsqueeze(0)
    causal = (q_pos >= k_idx).unsqueeze(0).unsqueeze(0)
    pad = attention_mask[:, None, None, :].to(torch.bool)
    additive = torch.zeros(
        bsz,
        1,
        seq_len,
        kv_len,
        dtype=input_embeds.dtype,
        device=input_embeds.device,
    )
    return additive.masked_fill(~(causal & pad), torch.finfo(input_embeds.dtype).min)


def _create_export_sliding_window_causal_mask(
    config,
    input_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    cache_position: torch.Tensor | None,
    past_key_values=None,
    position_ids: torch.Tensor | None = None,
    or_mask_function=None,
    and_mask_function=None,
    **_,
) -> torch.Tensor:
    """Create an ONNX-exportable sliding-window additive causal mask."""
    attention_mask, cache_position = _validate_export_mask_inputs(
        input_embeds,
        attention_mask,
        cache_position,
        past_key_values,
        position_ids,
        or_mask_function,
        and_mask_function,
    )
    bsz = input_embeds.shape[0]
    kv_len = attention_mask.shape[-1]
    seq_len = cache_position.shape[0]
    window = getattr(config, "sliding_window", None)
    if window is None:
        window = kv_len
    q_pos = cache_position.unsqueeze(1)
    k_idx = torch.arange(kv_len, device=input_embeds.device).unsqueeze(0)
    causal = (q_pos >= k_idx) & ((q_pos - k_idx) < window)
    causal = causal.unsqueeze(0).unsqueeze(0)
    pad = attention_mask[:, None, None, :].to(torch.bool)
    additive = torch.zeros(
        bsz,
        1,
        seq_len,
        kv_len,
        dtype=input_embeds.dtype,
        device=input_embeds.device,
    )
    return additive.masked_fill(~(causal & pad), torch.finfo(input_embeds.dtype).min)


_EXPECTED_MASK_PARAMETERS = {
    "config",
    "input_embeds",
    "attention_mask",
    "cache_position",
    "past_key_values",
}


def _require_transformers_masking_contract(module, function_name: str) -> None:
    function = getattr(module, function_name, None)
    if function is None:
        raise RuntimeError(
            "Unsupported transformers version: expected "
            f"{module.__name__}.{function_name}; install transformers>=4.53.3,<5"
        )
    parameters = set(inspect.signature(function).parameters)
    missing = _EXPECTED_MASK_PARAMETERS - parameters
    if missing:
        missing_names = ", ".join(sorted(missing))
        raise RuntimeError(
            "Unsupported transformers masking API: "
            f"{module.__name__}.{function_name} is missing parameters: {missing_names}"
        )


def patch_masking_for_export(dtype: torch.dtype = torch.bfloat16) -> None:
    """Replace transformers' vmap-based mask builders with broadcast equivalents.

    transformers >= 4.53 builds the causal mask via ``_vmap_for_bhqkv`` inside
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
    del dtype  # retained for API compatibility; input embeddings define graph dtype
    try:
        import transformers.masking_utils as mu
        import transformers.models.qwen3.modeling_qwen3 as qwen3_mod
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Unsupported transformers version: masking_utils requires transformers>=4.53.3,<5"
        ) from exc

    replacements = {
        "create_causal_mask": _create_export_causal_mask,
        "create_sliding_window_causal_mask": _create_export_sliding_window_causal_mask,
    }
    for module in (mu, qwen3_mod):
        for name in replacements:
            _require_transformers_masking_contract(module, name)
    for module in (mu, qwen3_mod):
        for name, function in replacements.items():
            setattr(module, name, function)
