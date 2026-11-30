"""Synthetic-array checks only. Never opens campaign task rows or metrics."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from residual_open1b import head


def main():
    rng = np.random.default_rng(814023)
    features = rng.normal(size=(12, 2048))
    logits = rng.normal(size=(12, 4))
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    gold = np.arange(12, dtype=np.int64) % 4
    weights, meta = head.fit(features, p, gold, 0.001)
    checks = []

    # Verify the regularized normal equations independently of the dual route.
    x = features / np.linalg.norm(features, axis=1, keepdims=True)
    q = np.full((12, 4), 0.05)
    q[np.arange(12), gold] = 0.85
    target = np.log(q) - np.log(q).mean(axis=1, keepdims=True)
    baseline = np.log(p) - np.log(p).mean(axis=1, keepdims=True)
    residual = target - baseline
    normal_equation = x.T @ (x @ weights - residual) + 12 * 0.001 * weights
    assert np.linalg.norm(normal_equation) < 1e-11
    assert np.max(np.abs(weights.sum(axis=1))) < 1e-14
    assert meta['literal_llm_authored_matrix_entries'] is False
    checks.append('regularized_normal_equations_and_centered_outputs')

    p32 = np.full((12, 4), 0.25, dtype=np.float32)
    assert head.apply(None, p32, None, 0) is p32
    assert head.apply(None, p32, np.zeros((2048, 4)), 0.75) is p32
    checks.append('alpha_zero_and_W_zero_exact_dtype_object_and_ties_identity')

    scaled_weights, _ = head.fit(features * np.arange(1, 13)[:, None], p, gold, 0.001)
    assert np.allclose(weights, scaled_weights, rtol=1e-11, atol=1e-12)
    checks.append('per_row_positive_feature_scale_invariance')

    # A semantic reorder, together with remapped labels, must reorder outputs.
    perm = np.array([2, 0, 3, 1])
    remapped_gold = np.argsort(perm)[gold]
    permuted_weights, _ = head.fit(features, p[:, perm], remapped_gold, 0.001)
    assert np.allclose(permuted_weights, weights[:, perm], rtol=1e-11, atol=1e-12)
    result = head.apply(features, p, weights, 0.75)
    permuted_result = head.apply(features, p[:, perm], permuted_weights, 0.75)
    assert np.allclose(permuted_result, result[:, perm], rtol=1e-11, atol=1e-12)
    assert np.allclose(result.sum(axis=1), 1)
    checks.append('semantic_permutation_equivariance')

    onehot = np.eye(4)[gold]
    support_weights, _ = head.fit(features, onehot, gold, 0.001)
    assert np.isfinite(support_weights).all()
    support_result = head.apply(features, onehot, support_weights, 0.75)
    assert np.array_equal(support_result, onehot)
    checks.append('finite_fit_probability_floor_and_unclipped_inference_support')

    with patch.object(np.linalg, 'cholesky', side_effect=np.linalg.LinAlgError('synthetic test')):
        fallback, fallback_meta = head.fit(features, p, gold, 0.001)
    assert np.allclose(weights, fallback, rtol=1e-11, atol=1e-12)
    assert fallback_meta['solver'] == 'numpy_solve_identical_system_fallback'
    checks.append('fallback_preserves_identical_regularized_system')

    zero_weights, _ = head.fit(np.zeros_like(features), p, gold, 0.001)
    assert np.array_equal(zero_weights, np.zeros_like(weights))
    assert head.apply(None, p, zero_weights, 0.75) is p
    checks.append('zero_features_have_no_bias_or_learned_mean')

    invalid = [
        lambda: head.fit(features, p, gold, 0),
        lambda: head.fit(features, p, gold.astype(float), 0.001),
        lambda: head.fit(features[:, :-1], p, gold, 0.001),
        lambda: head.fit(features, np.zeros_like(p), gold, 0.001),
        lambda: head.fit(features * np.nan, p, gold, 0.001),
        lambda: head.apply(features, p, weights, float('nan')),
    ]
    for invalid_call in invalid:
        try:
            invalid_call()
        except ValueError:
            continue
        raise AssertionError('invalid input accepted')
    checks.append('invalid_inputs_rejected')

    # Only this already-authored design file is read, never data or outcomes.
    design = json.loads((ROOT / 'research/residual-open1b/task-head-fit-design.json').read_text())
    assert [{key: option[key] for key in ('id', 'lambda', 'alpha')}
            for option in design['options']] == list(head.FROZEN_OPTIONS)
    checks.append('four_options_unchanged_from_frozen_design')
    print(json.dumps({'status': 'passed', 'scope': 'synthetic_random_arrays_only',
                      'task_data_accessed': False, 'checks': checks}, indent=2))


if __name__ == '__main__':
    main()
