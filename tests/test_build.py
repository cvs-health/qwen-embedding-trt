# SPDX-FileCopyrightText: Copyright (c) 2026 CVS Health Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the engine build module — paths and CLI assembly only.

The actual trtexec invocation is GPU-only and lives in the e2e suite.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from qwen_embedding_trt.build import build_engine, find_trtexec


class TestFindTrtexec:
    def test_override_must_exist(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="override not found"):
            find_trtexec(override=str(tmp_path / "nonexistent"))

    def test_override_returns_path_when_present(self, tmp_path):
        fake = tmp_path / "trtexec"
        fake.write_text("#!/bin/sh\n")
        fake.chmod(0o755)
        assert find_trtexec(override=str(fake)) == str(fake)

    def test_raises_when_nothing_found(self, monkeypatch):
        # Force shutil.which to return None and patch the candidate paths to a
        # tmp dir guaranteed to not contain trtexec.
        import qwen_embedding_trt.build as build_mod

        monkeypatch.setattr(build_mod.shutil, "which", lambda _: None)
        monkeypatch.setattr(build_mod, "DEFAULT_TRTEXEC_PATHS", ["/nonexistent/trtexec"])
        with pytest.raises(FileNotFoundError, match="trtexec not found"):
            find_trtexec()


@pytest.mark.gpu
class TestBuildEngineGPU:
    """Integration test requiring a GPU, trtexec, and an exported ONNX model.

    Set QWEN_TRT_ONNX to opt in. The explicit artifact prevents this test from
    downloading a multi-gigabyte checkpoint or silently exercising a toy graph.
    """

    def test_build_engine_smoke(self, tmp_path):
        onnx_value = os.environ.get("QWEN_TRT_ONNX")
        if not onnx_value:
            pytest.skip("set QWEN_TRT_ONNX to an exported Qwen ONNX model")

        onnx_path = Path(onnx_value).expanduser().resolve()
        if not onnx_path.is_file():
            pytest.fail(f"QWEN_TRT_ONNX does not exist: {onnx_path}")

        plan_value = os.environ.get("QWEN_TRT_PLAN")
        plan_path = (
            Path(plan_value).expanduser().resolve() if plan_value else tmp_path / "model.plan"
        )
        plan_path = build_engine(
            onnx_path,
            plan_path,
            min_batch=1,
            opt_batch=1,
            max_batch=1,
            seq_len=int(os.environ.get("QWEN_TRT_SEQ_LEN", "384")),
            precision=os.environ.get("QWEN_TRT_PRECISION", "bf16"),
            trtexec_path=os.environ.get("TRTEXEC"),
        )

        assert plan_path.is_file()
        assert plan_path.stat().st_size > 0
