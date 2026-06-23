# SPDX-FileCopyrightText: Copyright (c) 2026 CVS Health Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-numpy unit tests for the validation helpers."""

from __future__ import annotations

import numpy as np
import pytest

from qwen_embedding_trt.validate import cosine_per_row


class TestCosinePerRow:
    def test_identical_rows_score_one(self):
        a = np.random.RandomState(0).randn(5, 16).astype(np.float32)
        cosines = cosine_per_row(a, a)
        np.testing.assert_allclose(cosines, np.ones(5), atol=1e-6)

    def test_orthogonal_rows_score_zero(self):
        a = np.zeros((1, 4), dtype=np.float32)
        b = np.zeros((1, 4), dtype=np.float32)
        a[0, 0] = 1.0
        b[0, 1] = 1.0
        np.testing.assert_allclose(cosine_per_row(a, b), [0.0], atol=1e-6)

    def test_negated_rows_score_minus_one(self):
        a = np.random.RandomState(1).randn(3, 8).astype(np.float32)
        np.testing.assert_allclose(cosine_per_row(a, -a), -np.ones(3), atol=1e-6)

    def test_handles_zero_row_without_div_by_zero(self):
        a = np.zeros((1, 4), dtype=np.float32)
        b = np.ones((1, 4), dtype=np.float32)
        # Just shouldn't blow up; value is implementation-defined ~0.
        result = cosine_per_row(a, b)
        assert np.isfinite(result).all()

    def test_unit_norm_inputs_are_dot_product(self):
        rng = np.random.RandomState(2)
        a = rng.randn(4, 8).astype(np.float32)
        b = rng.randn(4, 8).astype(np.float32)
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        b /= np.linalg.norm(b, axis=1, keepdims=True)
        cosines = cosine_per_row(a, b)
        expected = np.sum(a * b, axis=1)
        np.testing.assert_allclose(cosines, expected, atol=1e-6)

    @pytest.mark.parametrize("shape", [(1, 4), (10, 32), (100, 1024), (3, 2560)])
    def test_shape_round_trip(self, shape):
        rng = np.random.RandomState(3)
        a = rng.randn(*shape).astype(np.float32)
        b = rng.randn(*shape).astype(np.float32)
        cosines = cosine_per_row(a, b)
        assert cosines.shape == (shape[0],)
        assert (-1.0001 <= cosines).all() and (cosines <= 1.0001).all()
