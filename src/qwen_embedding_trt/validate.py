# SPDX-FileCopyrightText: Copyright (c) 2026 CVS Health Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate a TRT engine against the BF16 HuggingFace baseline via cosine.

Two strategies are exposed:

* ``compute_baseline()`` — runs the HF model in BF16, returns reference
  embeddings. Use this once to capture the baseline you'll validate against.

* ``run_engine_via_endpoint()`` — POSTs to a Triton/FastAPI ``/predict``
  endpoint that's already serving the engine, returns engine embeddings.
  Preferred over loading the .plan with the TRT Python API, because the
  Python wheel's TRT version often doesn't match the serving container's.

* ``cosine_per_row()`` — pure-numpy helper.

Pass criterion: mean cosine ≥ 0.99 across the test set.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def cosine_per_row(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-row cosine similarity for two ``(N, D)`` matrices."""
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return np.sum(a_norm * b_norm, axis=1)


def compute_baseline(
    weights_dir: str | Path,
    texts: list[str],
    max_seq_len: int = 384,
    batch_size: int = 4,
) -> np.ndarray:
    """Run Qwen3-Embedding in BF16 on CUDA, return last-token-pooled L2-normed embeddings.

    Matches the wrapper's pooling/norm exactly so cosine vs the engine output
    isolates engine-introduced numerical drift, not pooling differences.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer

    weights_dir = Path(weights_dir).resolve()

    tokenizer = AutoTokenizer.from_pretrained(weights_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModel.from_pretrained(weights_dir, dtype=torch.bfloat16).to("cuda")
    model.eval()

    embs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_seq_len,
                return_tensors="pt",
            ).to("cuda")
            out = model(**enc)
            mask = enc["attention_mask"]
            seq_lens = mask.sum(dim=1) - 1
            last = out.last_hidden_state[
                torch.arange(out.last_hidden_state.size(0), device=mask.device),
                seq_lens,
            ]
            normed = torch.nn.functional.normalize(last.float(), p=2, dim=1)
            embs.append(normed.cpu().numpy())
    return np.concatenate(embs, axis=0)


def run_engine_via_triton(
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    triton_url: str = "http://localhost:8000",
    model_name: str = "qwen_embedding",
    timeout_s: int = 300,
) -> np.ndarray:
    """POST a tokenized batch to Triton's KServe v2 HTTP endpoint.

    Args:
        input_ids: ``(batch, seq_len)`` int32 token IDs.
        attention_mask: ``(batch, seq_len)`` int32 mask (1 = real, 0 = pad).
        triton_url: Base URL of the Triton server (no trailing slash).
        model_name: Name of the model as configured in Triton's model repository.
        timeout_s: Request timeout in seconds.

    Returns:
        ``(batch, hidden_size)`` float32 embeddings.
    """
    import requests

    batch_size, seq_len = input_ids.shape
    url = f"{triton_url.rstrip('/')}/v2/models/{model_name}/infer"
    payload = {
        "inputs": [
            {
                "name": "input_ids",
                "shape": [batch_size, seq_len],
                "datatype": "INT32",
                "data": input_ids.tolist(),
            },
            {
                "name": "attention_mask",
                "shape": [batch_size, seq_len],
                "datatype": "INT32",
                "data": attention_mask.tolist(),
            },
        ]
    }
    r = requests.post(url, json=payload, timeout=timeout_s)
    r.raise_for_status()
    output = next(o for o in r.json()["outputs"] if o["name"] == "embeddings")
    return np.array(output["data"], dtype=np.float32).reshape(output["shape"])
