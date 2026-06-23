# SPDX-FileCopyrightText: Copyright (c) 2026 CVS Health Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the engine build module — paths and CLI assembly only.

The actual trtexec invocation is GPU-only and lives in the e2e suite.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from qwen_embedding_trt.build import find_trtexec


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
class TestBuildEngineE2E:
    """Integration test — requires GPU + trtexec + an exported ONNX model.

    Skipped by default (gpu marker). Run with: pytest -m gpu
    """

    def test_build_engine_smoke(self, tmp_path):
        pytest.skip("e2e build test requires a real ONNX checkpoint — see examples/")
