# SPDX-FileCopyrightText: Copyright (c) 2026 CVS Health Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a TensorRT engine from an ONNX file via trtexec.

Why trtexec instead of the TRT Python API:

* The standard ``tritonserver:25.12-py3`` image ships ``trtexec`` (in
  ``/usr/src/tensorrt/bin/``) but does NOT ship the TRT Python wheel —
  ``import tensorrt`` fails. So in that container, trtexec is the only path.

* The ``tritonserver:25.12-trtllm-python-py3`` image has the TRT Python API
  but ships TRT 10.13, which is incompatible with the ``25.12-py3`` serving
  container's TRT 10.14. Engine plans are not portable across TRT versions.

So we always build with trtexec inside ``25.12-py3`` to guarantee the engine
TRT version matches the serving container's TRT version.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

DEFAULT_TRTEXEC_PATHS = [
    "/usr/src/tensorrt/bin/trtexec",
    "/opt/tensorrt/bin/trtexec",
    "/usr/local/bin/trtexec",
]


def find_trtexec(override: str | None = None) -> str:
    """Locate the trtexec binary, raising a clear error if missing.

    Search order: env override → PATH → standard NGC install locations.
    """
    if override:
        if not Path(override).is_file():
            raise FileNotFoundError(f"trtexec override not found: {override}")
        return override
    found = shutil.which("trtexec")
    if found:
        return found
    for p in DEFAULT_TRTEXEC_PATHS:
        if Path(p).is_file():
            return p
    raise FileNotFoundError(
        "trtexec not found. Run inside the NGC tritonserver container "
        "(typically /usr/src/tensorrt/bin/trtexec), or pass an explicit path."
    )


def build_engine(
    onnx_path: str | Path,
    plan_path: str | Path,
    *,
    min_batch: int = 1,
    opt_batch: int = 32,
    max_batch: int = 64,
    seq_len: int = 384,
    precision: str = "bf16",
    trtexec_path: str | None = None,
    extra_args: list[str] | None = None,
) -> Path:
    """Build a TRT engine from ONNX with dynamic batch shapes.

    Args:
        onnx_path: Path to the ``.onnx`` file. If external data format, the
            sidecar ``.onnx.data`` must be in the same directory.
        plan_path: Where to write the resulting ``.plan`` engine.
        min_batch / opt_batch / max_batch: Dynamic batch shape range. TRT
            pre-builds kernels optimized for ``opt_batch`` but accepts any
            batch in ``[min_batch, max_batch]`` at inference time.
        seq_len: Fixed sequence length (the exported graph has dynamic batch
            but fixed seq_len — this must match what was used during export).
        precision: ``"bf16"`` (recommended for L4/A100), ``"fp16"`` (warning:
            Qwen attention overflows FP16 → NaN), or ``"fp32"``.
        trtexec_path: Override the trtexec binary location.
        extra_args: Additional trtexec flags appended to the command.

    Returns:
        Resolved Path to the written ``.plan`` file.

    Raises:
        FileNotFoundError: ONNX or trtexec not found.
        RuntimeError: trtexec exited non-zero or didn't produce a plan file.
    """
    onnx_path = Path(onnx_path).resolve()
    plan_path = Path(plan_path).resolve()
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX not found: {onnx_path}")
    plan_path.parent.mkdir(parents=True, exist_ok=True)

    trtexec = find_trtexec(trtexec_path)

    cmd = [
        trtexec,
        f"--onnx={onnx_path}",
        f"--saveEngine={plan_path}",
        f"--minShapes=input_ids:{min_batch}x{seq_len},attention_mask:{min_batch}x{seq_len}",
        f"--optShapes=input_ids:{opt_batch}x{seq_len},attention_mask:{opt_batch}x{seq_len}",
        f"--maxShapes=input_ids:{max_batch}x{seq_len},attention_mask:{max_batch}x{seq_len}",
    ]
    if precision == "bf16":
        cmd.append("--bf16")
    elif precision == "fp16":
        cmd.append("--fp16")
    elif precision != "fp32":
        raise ValueError(f"unsupported precision: {precision!r}")
    if extra_args:
        cmd.extend(extra_args)

    print(f"Running: {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"trtexec exited with code {result.returncode}")
    if not plan_path.exists():
        raise RuntimeError(f"trtexec succeeded but no plan written at {plan_path}")
    return plan_path
