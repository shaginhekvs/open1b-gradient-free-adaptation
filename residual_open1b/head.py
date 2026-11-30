"""CPU-only numerical ridge correction for the frozen four-color task head.

Callers supply native base-model final-token features and semantic-color
probabilities in COLOR_ORDER. This module performs no inference or data I/O.
Fitted entries are numerical estimates, not literal LLM-authored weights.
The secondary synthetic-memory arm makes no ARC or global-reasoning claim.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np

WIDTH = 2048
COLORS = 4
COLOR_ORDER = ("red", "blue", "green", "yellow")
FEATURE_EPS = 1e-12
FIT_PROBABILITY_FLOOR = 1e-9
TARGET_WRONG_PROBABILITY = 0.05
TARGET_CORRECT_PROBABILITY = 0.85
# IDs, lambda and alpha remain identical to task-head-fit-design.json.
FROZEN_OPTIONS = (
    {"id": "H01", "lambda": 0.001, "alpha": 0.25},
    {"id": "H02", "lambda": 0.001, "alpha": 0.75},
    {"id": "H03", "lambda": 0.01, "alpha": 0.25},
    {"id": "H04", "lambda": 0.01, "alpha": 0.75},
)


def _center4(values):
    return values - values.mean(axis=-1, keepdims=True)


def _features(features, n=None):
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != WIDTH:
        raise ValueError("features must have shape [N,2048]")
    if n is not None and values.shape[0] != n:
        raise ValueError("features and probabilities must have the same N")
    if not np.isfinite(values).all():
        raise ValueError("features must be finite")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(norms).all():
        raise ValueError("feature L2 norms must be finite")
    return values / np.maximum(norms, FEATURE_EPS)


def _probabilities(probabilities):
    # Preserve the original ndarray/dtype so identity paths do not round ties.
    original = np.asarray(probabilities)
    if original.ndim != 2 or original.shape[1] != COLORS:
        raise ValueError("semantic probabilities must have shape [N,4]")
    values = np.asarray(original, dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("semantic probabilities must be finite and nonnegative")
    if not np.allclose(values.sum(axis=1), 1.0, rtol=1e-5, atol=1e-7):
        raise ValueError("semantic probability rows must sum to one")
    return original, values


def _weights(weights):
    values = np.asarray(weights, dtype=np.float64)
    if values.shape != (WIDTH, COLORS) or not np.isfinite(values).all():
        raise ValueError("W must be a finite [2048,4] matrix")
    return values


def _array_hash(values):
    values = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(json.dumps({"shape": list(values.shape),
                              "dtype": values.dtype.str},
                             sort_keys=True).encode("ascii"))
    digest.update(values.tobytes())
    return digest.hexdigest()


def fit(features, baseline_p_semantic, gold_semantic, lambda_):
    """Return (W[2048,4], JSON-safe metadata) from permitted fit rows only.

    lambda_ is the ridge coefficient in mean squared error plus
    lambda_*||W||_F^2. Features are row-normalized to unit L2 norm (zero rows
    stay zero); no feature means, bias or learned normalization are fitted.
    The dual system is X X.T + N*lambda_*I. Gold labels are integer semantic
    indices in COLOR_ORDER. Root owns trial reservation and split controls.
    """
    _, probabilities = _probabilities(baseline_p_semantic)
    n = probabilities.shape[0]
    if n == 0:
        raise ValueError("fit requires at least one calibration row")
    x = _features(features, n)
    gold = np.asarray(gold_semantic)
    if (gold.shape != (n,) or not np.issubdtype(gold.dtype, np.integer)
            or np.any(gold < 0) or np.any(gold >= COLORS)):
        raise ValueError("gold_semantic must be integer semantic indices [N] in 0..3")
    regularization = float(lambda_)
    if not math.isfinite(regularization) or regularization <= 0:
        raise ValueError("lambda_ must be finite and strictly positive")

    targets = np.full((n, COLORS), TARGET_WRONG_PROBABILITY, dtype=np.float64)
    targets[np.arange(n), gold] = TARGET_CORRECT_PROBABILITY
    # log(p) equals baseline logits up to a common per-row constant. Centering
    # removes that constant. Only fitting clips zeros to keep targets finite.
    baseline_logp = np.log(np.maximum(probabilities, FIT_PROBABILITY_FLOOR))
    residual = _center4(np.log(targets)) - _center4(baseline_logp)
    system = x @ x.T
    system.flat[::n + 1] += n * regularization
    try:
        factor = np.linalg.cholesky(system)
        dual = np.linalg.solve(factor.T, np.linalg.solve(factor, residual))
        solver = "numpy_cholesky_two_solves"
    except np.linalg.LinAlgError:
        # Same matrix/objective/regularization, never an adaptive lambda.
        dual = np.linalg.solve(system, residual)
        solver = "numpy_solve_identical_system_fallback"
    weights = _center4(x.T @ dual)
    if not np.isfinite(weights).all():
        raise ValueError("ridge solver produced nonfinite weights")
    metadata = {
        "method": "numerically_fitted_dual_ridge_no_gradients",
        "literal_llm_authored_matrix_entries": False,
        "scope": "secondary_synthetic_memory_and_late_updates_only",
        "source_feature_head": "head0_native_base_final_token",
        "rows": n, "width": WIDTH, "semantic_color_order": list(COLOR_ORDER),
        "lambda": regularization, "solver": solver, "dtype": "float64",
        "objective": "mean_squared_residual_plus_lambda_frobenius_squared",
        "dual_diagonal_regularizer": n * regularization,
        "feature_normalization": "per_row_L2_floor_1e-12_no_learned_statistics",
        "probability_floor_fit_only": FIT_PROBABILITY_FLOOR,
        "target_correct_probability": TARGET_CORRECT_PROBABILITY,
        "target_wrong_probability": TARGET_WRONG_PROBABILITY,
        "centered_output_columns": True,
        "normalized_features_sha256": _array_hash(x),
        "baseline_probabilities_float64_sha256": _array_hash(probabilities),
        "gold_semantic_int64_sha256": _array_hash(gold.astype(np.int64)),
        "weights_sha256": _array_hash(weights),
    }
    return weights, metadata


def apply(features, p_semantic, W, alpha):
    """Return semantic probabilities, preserving exact baseline identity.

    alpha=0 short-circuits before features/weights are used; W=0 also returns
    the original probability array without log/softmax. Otherwise apply the
    centered correction in log probability space and softmax. Inference does
    not clip baseline zeros, whose support therefore remains zero.
    """
    original, probabilities = _probabilities(p_semantic)
    mixing = float(alpha)
    if not math.isfinite(mixing) or not 0 <= mixing <= 1:
        raise ValueError("alpha must be finite and in [0,1]")
    if mixing == 0:
        return original
    weights = _weights(W)
    if not np.any(weights):
        return original
    x = _features(features, probabilities.shape[0])
    correction = _center4(x @ weights)
    if not np.isfinite(correction).all():
        raise ValueError("head correction must be finite")
    with np.errstate(divide="ignore"):
        scores = np.log(probabilities) + mixing * correction
    scores -= scores.max(axis=1, keepdims=True)
    exponentials = np.exp(scores)
    return exponentials / exponentials.sum(axis=1, keepdims=True)
