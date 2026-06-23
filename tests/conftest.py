# SPDX-FileCopyrightText: Copyright (c) 2026 CVS Health Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared test fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def test_inputs() -> list[dict]:
    """The 20-text test set bundled with the repo."""
    p = Path(__file__).parent / "test_inputs.json"
    with p.open() as f:
        return json.load(f)


@pytest.fixture(scope="session")
def test_texts(test_inputs: list[dict]) -> list[str]:
    return [item["text"] for item in test_inputs]
