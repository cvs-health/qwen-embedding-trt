# SPDX-FileCopyrightText: Copyright (c) 2026 CVS Health Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI: HuggingFace Qwen3-Embedding checkpoint → ONNX.

Run inside the qwen-embedding-trt Docker image (torch + transformers + CUDA GPU).

Example:
    python3 scripts/01_export_onnx.py \\
        --weights ./weights \\
        --out ./model.onnx \\
        --max-seq-len 384
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from the repo root without `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from qwen_embedding_trt.export import export_onnx


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="HuggingFace checkpoint directory (config.json + tokenizer + weights)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output .onnx path. If model > 2 GB, a sidecar .onnx.data is written too.",
    )
    ap.add_argument("--max-seq-len", type=int, default=384)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument(
        "--embedding-dim",
        type=int,
        default=None,
        help="Assert the model's hidden_size equals this before export (e.g. 2560 for Qwen3-Embedding-4B).",
    )
    ap.add_argument(
        "--dtype",
        choices=["bf16", "fp32"],
        default="bf16",
        help="Model dtype for export. Use fp32 on hardware without BF16 support (e.g. T4).",
    )
    args = ap.parse_args()

    import torch
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32

    out_path = export_onnx(
        weights_dir=args.weights,
        onnx_path=args.out,
        max_seq_len=args.max_seq_len,
        opset_version=args.opset,
        embedding_dim=args.embedding_dim,
        dtype=dtype,
    )
    onnx_size = out_path.stat().st_size
    print(f"\nDone. ONNX written to {out_path} ({onnx_size / 1e9:.2f} GB)")
    data_path = out_path.with_suffix(out_path.suffix + ".data")
    if data_path.exists():
        print(f"      External data: {data_path} ({data_path.stat().st_size / 1e9:.2f} GB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
