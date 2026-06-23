# SPDX-FileCopyrightText: Copyright (c) 2026 CVS Health Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI: validate a TRT engine against the BF16 HF baseline via cosine.

Two modes:

* ``--triton-url URL`` (recommended): tokenizes the test inputs locally, then
  POSTs them to a running Triton server using the KServe v2 HTTP API and
  compares the engine output to a locally computed BF16 HF baseline.

* ``--baseline-only``: just compute and save the BF16 baseline to
  ``baseline.npz``. Useful for capturing the reference once, then validating
  many engine builds against it.

Run inside the qwen-embedding-trt Docker image (torch + transformers + GPU).

Example:
    # Capture the baseline
    python3 scripts/03_validate.py --weights ./weights --baseline-only

    # Then validate against a running Triton server
    python3 scripts/03_validate.py --weights ./weights \\
        --triton-url http://localhost:8000 --model-name qwen_embedding
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from qwen_embedding_trt.validate import (
    compute_baseline,
    cosine_per_row,
    run_engine_via_triton,
)

PASS_THRESHOLD = 0.99
DEFAULT_TEST_INPUTS = Path(__file__).resolve().parent.parent / "tests" / "test_inputs.json"


def _tokenize(weights_dir: Path, texts: list[str], max_seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(weights_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    enc = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_seq_len,
        return_tensors="np",
    )
    return enc["input_ids"].astype(np.int32), enc["attention_mask"].astype(np.int32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, required=True, help="HF checkpoint dir")
    ap.add_argument(
        "--inputs",
        type=Path,
        default=DEFAULT_TEST_INPUTS,
        help="JSON file: list of {id, text} objects. Defaults to bundled tests/test_inputs.json.",
    )
    ap.add_argument(
        "--baseline",
        type=Path,
        default=Path("baseline.npz"),
        help="Where to read/write the cached baseline embeddings",
    )
    ap.add_argument(
        "--triton-url",
        type=str,
        default=None,
        help="Triton server base URL (e.g. http://localhost:8000). Omit with --baseline-only.",
    )
    ap.add_argument(
        "--model-name",
        type=str,
        default="qwen_embedding",
        help="Model name as configured in the Triton model repository.",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Number of inputs per Triton request.",
    )
    ap.add_argument("--baseline-only", action="store_true", help="Just compute & save the baseline")
    ap.add_argument("--max-seq-len", type=int, default=384)
    ap.add_argument("--threshold", type=float, default=PASS_THRESHOLD)
    args = ap.parse_args()

    with args.inputs.open() as f:
        inputs = json.load(f)
    ids = [item["id"] for item in inputs]
    texts = [item["text"] for item in inputs]

    if args.baseline.exists():
        print(f"Loading cached baseline from {args.baseline}")
        cached = np.load(args.baseline, allow_pickle=True)
        baseline = cached["embeddings"]
        if list(cached["ids"]) != ids:
            print("WARN: cached baseline IDs differ from inputs — recomputing")
            baseline = None
    else:
        baseline = None

    if baseline is None:
        print(f"Computing BF16 HF baseline ({len(texts)} inputs)...")
        baseline = compute_baseline(args.weights, texts, max_seq_len=args.max_seq_len)
        np.savez(args.baseline, ids=np.array(ids), embeddings=baseline)
        print(f"  saved to {args.baseline} ({baseline.shape})")

    if args.baseline_only:
        return 0

    if not args.triton_url:
        print("FAIL: must provide --triton-url or --baseline-only", file=sys.stderr)
        return 2

    print(f"Tokenizing {len(texts)} inputs (max_seq_len={args.max_seq_len})...")
    input_ids, attention_mask = _tokenize(args.weights, texts, args.max_seq_len)

    print(f"Calling {args.triton_url}/v2/models/{args.model_name}/infer ...")
    batches = []
    for i in range(0, len(texts), args.batch_size):
        batches.append(
            run_engine_via_triton(
                input_ids[i : i + args.batch_size],
                attention_mask[i : i + args.batch_size],
                triton_url=args.triton_url,
                model_name=args.model_name,
            )
        )
    engine = np.concatenate(batches, axis=0)

    print(f"\nEngine shape:   {engine.shape}")
    print(f"Baseline shape: {baseline.shape}")
    if engine.shape != baseline.shape:
        print(
            f"FAIL: shape mismatch — engine {engine.shape[1]}-dim, baseline {baseline.shape[1]}-dim",
            file=sys.stderr,
        )
        return 3

    cosines = cosine_per_row(engine, baseline)
    print("\n=== Cosine similarity vs. BF16 HF baseline ===")
    print(f"  mean: {cosines.mean():.4f}")
    print(f"  min:  {cosines.min():.4f}")
    print(f"  p10:  {np.percentile(cosines, 10):.4f}")
    print(f"  p50:  {np.percentile(cosines, 50):.4f}")
    print(f"  p99:  {np.percentile(cosines, 99):.4f}\n")
    for cos, item in zip(cosines, inputs):
        marker = " " if cos >= args.threshold else "!"
        print(f"  {marker} {item['id']}: {cos:.4f}")

    if cosines.mean() >= args.threshold:
        print(f"\nPASS: mean cosine >= {args.threshold}.")
        return 0
    print(f"\nFAIL: mean cosine {cosines.mean():.4f} < {args.threshold}.")
    return 4


if __name__ == "__main__":
    sys.exit(main())
