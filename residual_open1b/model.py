"""Cache-free residual-substep adapter for the pinned local OPEN-1B conversion.

This module changes inference execution, not the immutable checkpoint files.
`residual` integrates the composed window residual B(z)-z with positive steps.
`physical_step` instead scales each attention/MLP output matrix before repeating
that window; its within-layer nonlinear computation differs from residual mode.
No optimization, training, upstream authenticity or contraction claim is made.
"""
from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any
import weakref

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask

ROOT = Path(__file__).resolve().parents[1]
BASE_PATH = ROOT / "models/open1b-sft-mlx-bf16"
LAYERS, WIDTH = 24, 2048
DEFAULT_START, DEFAULT_END = 10, 14  # Half-open physical layer indices.
# Original arrays remain outside nn.Module, hence are not extra model parameters.
_ORIGINALS: dict[int, dict[str, Any]] = {}


def _core(model):
    body = model.model if hasattr(model, "model") else model
    if not hasattr(body, "layers") or len(body.layers) != LAYERS:
        raise ValueError("Requires the pinned 24-layer OPEN-1B body")
    if getattr(body.args, "hidden_size", WIDTH) != WIDTH:
        raise ValueError("Requires width 2048")
    return body


def load_base():
    """Load the pinned source-supported BF16 baseline; no network or external source execution."""
    from residual_open1b.verified_base import load_verified
    model, tokenizer = load_verified(quantized_forward=False, cache_quantized_weights=False)
    _core(model)
    return model, tokenizer


def _integer(value, name, lo, hi):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer in [{lo},{hi}]")
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be an integer in [{lo},{hi}]") from error
    if number != value or not lo <= number <= hi:
        raise ValueError(f"{name} must be an integer in [{lo},{hi}]")
    return number


def validate(artifact):
    """Validate a recipe before any matrix mutation; return canonical fields.

    `start`/`end` delimit a half-open window. Native is exactly one unedited
    traversal. Residual step_weights are positive, sum to one, then multiply
    by gain. Gain=1 preserves nominal total residual integration time one.
    Gain=0 is an explicit disabled-update control, never a refinement gain.
    """
    mode = artifact.get("mode", "residual")
    if mode not in {"native", "residual", "naive", "physical_step"}:
        raise ValueError("mode must be native, residual, naive or physical_step")
    start = _integer(artifact.get("start", DEFAULT_START), "start", 0, LAYERS - 1)
    end = _integer(artifact.get("end", DEFAULT_END), "end", 1, LAYERS)
    if end <= start:
        raise ValueError("end must be greater than start")
    passes = _integer(artifact.get("passes", 1), "passes", 1, 8)
    gain = float(artifact.get("gain", 1.0))
    if not math.isfinite(gain) or not 0.0 <= gain <= 2.0:
        raise ValueError("gain must be finite and in [0,2]")
    raw_steps = artifact.get("step_weights")
    if raw_steps is None:
        steps = [1.0 / passes] * passes
    else:
        if not isinstance(raw_steps, (list, tuple)) or len(raw_steps) != passes:
            raise ValueError("step_weights must have length passes")
        steps = [float(value) for value in raw_steps]
        if any(not math.isfinite(v) or v <= 0 for v in steps):
            raise ValueError("step_weights must be finite and strictly positive")
        if not math.isclose(sum(steps), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("step_weights must sum to one within 1e-9")
    if mode == "native" and passes != 1:
        raise ValueError("native mode requires passes=1")
    if mode in {"native", "naive"} and (gain != 1.0 or raw_steps is not None):
        raise ValueError("native/naive do not accept gain changes or step_weights")
    if mode == "physical_step" and any(
        not math.isclose(v, 1.0 / passes, rel_tol=0.0, abs_tol=1e-9) for v in steps
    ):
        raise ValueError("physical_step uses one fixed uniform matrix scale gain/passes")
    return {"mode": mode, "start": start, "end": end, "passes": passes,
            "gain": gain, "step_weights": steps}


def _modules(body):
    # Track all layers, not only the current window: changing windows must also
    # reset matrices in the former window before a prefix/suffix can use them.
    for index, layer in enumerate(body.layers):
        yield f"model.layers.{index}.self_attn.o_proj.weight", index, layer.self_attn.o_proj
        yield f"model.layers.{index}.mlp.down_proj.weight", index, layer.mlp.down_proj


def apply_edits(model, artifact):
    """Apply/reset actual BF16 arrays from retained originals, idempotently.

    Only physical_step changes matrices. It multiplies both output projections
    in every window layer by gain/passes, even on the first pass. Prefix/suffix
    and all non-physical modes receive original arrays. No checkpoint is saved.
    """
    recipe = validate(artifact)
    body = _core(model)
    entries = list(_modules(body))
    scale = recipe["gain"] / recipe["passes"]
    signature = tuple(
        scale if recipe["mode"] == "physical_step" and recipe["start"] <= i < recipe["end"] else 1.0
        for _, i, _ in entries
    )
    key = id(model)
    state = _ORIGINALS.get(key)
    if state is None:
        state = {"original": {name: module.weight for name, _, module in entries},
                 "signature": None}
        try:
            state["owner_ref"] = weakref.ref(model, lambda _r, k=key: _ORIGINALS.pop(k, None))
        except TypeError:
            state["owner_ref"] = None
        _ORIGINALS[key] = state
    if state["signature"] == signature and all(
        module.weight is state["active"][name] for name, _, module in entries
    ):
        return dict(state["report"], cached=True, reset_seconds=0.0)
    begin = time.perf_counter()
    for (name, _, module), factor in zip(entries, signature):
        original = state["original"][name]
        module.weight = original if factor == 1.0 else (
            original.astype(mx.float32) * factor
        ).astype(original.dtype)
    mx.eval(*[module.weight for _, _, module in entries])
    relative, changed_squares, scales = {}, [], {}
    for (name, _, module), factor in zip(entries, signature):
        scales[name] = factor
        if factor == 1.0:
            relative[name] = 0.0
            continue
        original = state["original"][name].astype(mx.float32)
        diff = module.weight.astype(mx.float32) - original
        numerator, denominator = mx.sum(mx.square(diff)), mx.sum(mx.square(original))
        mx.eval(numerator, denominator)
        numerator, denominator = float(numerator.item()), float(denominator.item())
        relative[name] = math.sqrt(numerator / max(denominator, 1e-30))
        changed_squares.append(numerator)
    report = {
        "route": "physical_projection_scaling_or_restore", "source_checkpoint_written": False,
        "reset_from_original": True, "cached": False,
        "changed_matrix_count": sum(factor != 1.0 for factor in signature),
        "matrix_literal_scales": scales,
        "matrix_relative_frobenius_changes": relative,
        "weight_delta_frobenius": math.sqrt(sum(changed_squares)),
        "original_arrays_retained_bytes": sum(v.nbytes for v in state["original"].values()),
        "reset_seconds": time.perf_counter() - begin,
    }
    state.update(signature=signature, active={name: module.weight for name, _, module in entries}, report=report)
    return report


def release_originals(model):
    """Restore every tracked projection and release retained original arrays."""
    state = _ORIGINALS.pop(id(model), None)
    if state is not None:
        for name, _, module in _modules(_core(model)):
            module.weight = state["original"][name]


def _statistics(values, anchor):
    rows, previous = [], None
    for i, raw in enumerate(values):
        x = raw.astype(np.float64)
        last = x[:, -1, :]
        row = {"pass": i + 1, "mean_token_l2": float(np.linalg.norm(x, axis=-1).mean()),
               "rms": float(np.sqrt(np.mean(x * x))),
               "feature_variance": float(np.var(x, axis=-1).mean()),
               "finite": bool(np.isfinite(x).all())}
        if previous is not None:
            before = previous[:, -1, :]
            row["mean_last_token_cosine_previous"] = float(np.mean(
                np.sum(last * before, axis=-1) /
                np.maximum(np.linalg.norm(last, axis=-1) * np.linalg.norm(before, axis=-1), 1e-30)
            ))
            row["relative_change_previous"] = float(
                np.linalg.norm(x - previous) / max(np.linalg.norm(previous), 1e-30)
            )
        rows.append(row)
        previous = x
    return {"pass_statistics": rows,
            "anchor_rms": float(np.sqrt(np.mean(anchor.astype(np.float64) ** 2))),
            "statistics_scope": "captured final sequence positions, not all activations",
            "contraction_proven": False}


def _residual_step(state, proposal, coefficient):
    # Avoid cancellation/rounding in the K=1 identity check. Otherwise perform
    # subtraction and blending in FP32, then cast once to the original dtype.
    if coefficient == 1.0:
        return proposal
    if coefficient == 0.0:
        # The block still executed; this is a disabled-update control.
        mx.eval(proposal)
        if not bool(mx.all(mx.isfinite(proposal)).item()):
            raise ValueError("Nonfinite unused proposal in zero-gain control")
        return state
    output = state.astype(mx.float32) + coefficient * (
        proposal.astype(mx.float32) - state.astype(mx.float32)
    )
    return output.astype(state.dtype)


def hidden(model, tokens, artifact, capture=False, bridge=None, memory_override=None):
    """Return normalized full hidden states, JSON diagnostics, raw captures.

    Recurrence begins at the window input, not at the first full window output.
    Residual mode: z_{j+1}=z_j + gain*step_weights[j]*(B(z_j)-z_j).
    Native/naive mode: z_{j+1}=B(z_j), once or K times respectively.
    Physical-step mode: repeat B_s(z_j), using O/down scales s=gain/K.

    `capture=True` retains last up-to-eight positions, 'full' retains the full
    sequence. Each passes entry is a POST-step raw window state, including K=1.
    A memory_override replaces the first post-step state before remaining steps
    (diagnostic only); its full [batch,sequence,2048] shape is required.
    A readout bridge is deliberately unsupported, rather than silently ignored.
    """
    if capture not in (False, True, "full"):
        raise ValueError("capture must be False, True or 'full'")
    if bridge is not None:
        raise ValueError("readout bridges are not part of this frozen adapter version")
    recipe = validate(artifact)
    if memory_override is not None and recipe["passes"] < 2:
        raise ValueError("memory_override requires at least two passes")
    x = mx.array(tokens)
    if x.ndim != 2 or x.shape[1] < 1 or x.shape[1] > 4096:
        raise ValueError("tokens must be [batch,sequence] with sequence length1..4096")
    body = _core(model)
    edits = apply_edits(model, artifact)
    width = recipe["end"] - recipe["start"]
    physical = recipe["mode"] == "physical_step"
    residual = recipe["mode"] == "residual"
    coefficients = [recipe["gain"] * step for step in recipe["step_weights"]]
    diagnostics = {
        **recipe, "physical_layers": LAYERS,
        "layer_applications": LAYERS + width * (recipe["passes"] - 1),
        "window_width": width, "cache_mode": "prefill_only_cache_none",
        "source_positions_advanced_by_loop": False,
        "physical_edits": edits, "memory_override": memory_override is not None,
        "blend_dtype": "float32 then cast to stream dtype" if residual else None,
        "nominal_residual_step_sum": sum(coefficients) if residual else None,
        "unit_interval_residual_recipe": residual and recipe["gain"] == 1.0,
        "physical_step_not_equivalent_to_composed_residual": physical,
        "bridge_applied": False, "contraction_proven": False,
    }
    unedited_once = recipe["passes"] == 1 and (
        recipe["mode"] in {"native", "naive"} or recipe["gain"] == 1.0
    )
    if unedited_once and not capture:
        output = body(x)
        mx.eval(output)
        diagnostics.update(execution_route="native_body_one_pass", capture_positions=0)
        return output, diagnostics, None
    h = body.embed_tokens(x)
    if hasattr(body, "make_masks"):
        full_mask, sliding_mask = body.make_masks(h)
    else:
        full_mask = create_attention_mask(h, None) if body._full_idx is not None else None
        sliding_mask = create_attention_mask(h, None, window_size=body.args.sliding_window) if body._swa_idx is not None else None

    def block(start, end, state):
        for i in range(start, end):
            layer = body.layers[i]
            state = layer(state, mask=sliding_mask if layer.is_sliding else full_mask, cache=None)
        return state

    anchor = block(0, recipe["start"], h)
    z, snapshots = anchor, []
    positions = x.shape[1] if capture == "full" else min(8, x.shape[1])
    anchor_snapshot = anchor[:, -positions:, :]
    for index in range(recipe["passes"]):
        proposal = block(recipe["start"], recipe["end"], z)
        z = _residual_step(z, proposal, coefficients[index]) if residual else proposal
        snapshots.append(z[:, -positions:, :])
        if index == 0 and memory_override is not None:
            replacement = mx.array(memory_override, dtype=z.dtype)
            if tuple(replacement.shape) != tuple(z.shape):
                raise ValueError("memory_override must match full [batch,sequence,2048]")
            z = replacement
    output = body.norm(block(recipe["end"], LAYERS, z))
    mx.eval(output, anchor_snapshot, *snapshots)
    arrays = [np.asarray(v.astype(mx.float32)) for v in snapshots]
    anchor_array = np.asarray(anchor_snapshot.astype(mx.float32))
    diagnostics.update(_statistics(arrays, anchor_array))
    diagnostics.update(execution_route="residual_window_prefill", capture_positions=positions,
                       capture_full_sequence=capture == "full")
    cap = {"anchor": anchor_array, "passes": arrays} if capture else None
    return output, diagnostics, cap
