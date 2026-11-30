"""Direct MLX inference implementation of the pinned OPEN-1B source semantics.

The reviewed source is data, not imported executable code. This implementation
keeps the embedding norm at runtime, source RMSNorm rounding, interleaved RoPE,
block-aligned sliding masks, fused gate/up GEMM, and optional learned-scale W8A8
emulation. It is an independent implementation pending numerical parity checks,
not a claim of training audit replay or cross-backend bitwise identity.

Only cache-free full-prefix inference is supported. Original checkpoint bytes
are read without renaming or writing a converted copy. No training is present.
"""
from __future__ import annotations

import json
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "research/residual-open1b/upstream-source"
QMAX = 127.0
FLASH_BLOCK = 32
# Optional exact int8 grid cache stays outside nn.Module parameter dictionaries.
_QWEIGHT_CACHE: dict[int, dict[str, Any]] = {}


def clear_quant_cache():
    """Clear optional exact weight-grid caches, including after in-place edits."""
    _QWEIGHT_CACHE.clear()


def _bf16(array):
    """Realize one tensor in BF16, releasing its lazy FP32 conversion graph."""
    value = array.astype(mx.bfloat16)
    mx.eval(value)
    return value


class SourceRMSNorm(nn.Module):
    def __init__(self, eps: float, weight=None):
        super().__init__()
        self.eps = float(eps)
        self.weight = weight

    def __call__(self, x):
        xf = x.astype(mx.float32)
        inv_rms = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + self.eps)
        rounded = (xf * inv_rms).astype(x.dtype)
        # Source rounds back BEFORE multiplying the optional learned gain.
        return rounded if self.weight is None else rounded * self.weight


class SourceLinear(nn.Module):
    def __init__(self, weight, weight_scale=None, cache_quantized_weights=False):
        super().__init__()
        self.weight = weight
        self.weight_scale = weight_scale
        self.cache_quantized_weights = bool(cache_quantized_weights)

    def __call__(self, x):
        if self.weight_scale is None:
            return x @ self.weight.T
        # Every call reads current weight and learned-scale identities. Physical
        # edits assign whole new arrays and invalidate the optional exact cache.
        # Direct in-place element assignment requires clear_quant_cache().
        scale = mx.maximum(mx.abs(self.weight_scale.astype(mx.float32)), 1e-12)
        cached = _QWEIGHT_CACHE.get(id(self)) if self.cache_quantized_weights else None
        if cached is not None and cached["weight"] is self.weight and cached["scale"] is self.weight_scale:
            wq = cached["grid"].astype(mx.float32)
        else:
            wq = mx.round(mx.clip(self.weight.astype(mx.float32) / scale[:, None], -QMAX, QMAX))
            if self.cache_quantized_weights:
                grid = wq.astype(mx.int8)  # All rounded values are exactly in [-127,127].
                mx.eval(grid)
                entry = {"weight": self.weight, "scale": self.weight_scale, "grid": grid}
                try:
                    entry["owner_ref"] = weakref.ref(self, lambda _r, key=id(self): _QWEIGHT_CACHE.pop(key, None))
                except TypeError:
                    entry["owner_ref"] = None
                _QWEIGHT_CACHE[id(self)] = entry
                wq = grid.astype(mx.float32)
        xf = x.astype(mx.float32)
        x_scale = mx.maximum(mx.max(mx.abs(xf)), 1e-12) / QMAX
        xq = mx.clip(mx.round(xf / x_scale), -QMAX, QMAX)
        product = xq @ wq.T
        return (product * (x_scale * scale)).astype(x.dtype)


def rope_cos_sin(length: int, head_dim: int, theta: float):
    """Source absolute positions 0..T-1, FP32 angle/cos/sin calculations."""
    exponent = mx.arange(0, head_dim, 2, dtype=mx.float32) / head_dim
    inv_freq = 1.0 / mx.power(mx.array(theta, dtype=mx.float32), exponent)
    angles = mx.arange(length, dtype=mx.float32)[None, :, None] * inv_freq
    return mx.cos(angles), mx.sin(angles)


def apply_rope(x, cos, sin):
    """FP32 mixed-dtype pair rotation, cast to input dtype after interleaving."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos[:, :, None, :], sin[:, :, None, :]
    a = x1.astype(mx.float32) * cos - x2.astype(mx.float32) * sin
    b = x1.astype(mx.float32) * sin + x2.astype(mx.float32) * cos
    return mx.stack([a, b], axis=-1).reshape(x.shape).astype(x.dtype)


class SourceAttention(nn.Module):
    def __init__(self, args, index: int, q, k, v, o, q_norm=None, k_norm=None):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = q, k, v, o
        self.q_norm, self.k_norm = q_norm, k_norm
        self.num_heads = int(args.num_attention_heads)
        self.num_kv_heads = int(args.num_key_value_heads)
        self.head_dim = int(args.head_dim)
        self.n_rep = self.num_heads // self.num_kv_heads
        self.scale = self.head_dim ** -0.5
        self.rope_theta = float(args.rope_theta)
        self.is_sliding = args.layer_types[index] != "full_attention"

    def __call__(self, x, mask=None, cache=None):
        if cache is not None:
            raise ValueError("Verified source adapter is cache-free prefill only")
        batch, length, _ = x.shape
        q = self.q_proj(x).reshape(batch, length, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(batch, length, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(batch, length, self.num_kv_heads, self.head_dim)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        cos, sin = rope_cos_sin(length, self.head_dim, self.rope_theta)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        q, k, v = q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3)
        if self.n_rep > 1:
            # Source explicitly repeats KV heads; preserve that operation route.
            k = mx.repeat(k, repeats=self.n_rep, axis=1)
            v = mx.repeat(v, repeats=self.n_rep, axis=1)
        attended = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        attended = attended.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self.o_proj(attended)


class SourceMLP(nn.Module):
    def __init__(self, gate_up, down):
        super().__init__()
        self.gate_up_proj, self.down_proj = gate_up, down

    def __call__(self, x):
        fused = self.gate_up_proj(x)
        gate, up = mx.split(fused, 2, axis=-1)
        # F.silu computes an activation rounded to stream dtype before its
        # separate multiply by `up`; avoid folding both operations into one cast.
        gf = gate.astype(mx.float32)
        activated = (gf * mx.sigmoid(gf)).astype(gate.dtype)
        return self.down_proj(activated * up)


class SourceLayer(nn.Module):
    def __init__(self, args, index, norm1, attention, norm2, mlp):
        super().__init__()
        self.input_layernorm = norm1
        self.self_attn = attention
        self.post_attention_layernorm = norm2
        self.mlp = mlp
        self.is_sliding = args.layer_types[index] != "full_attention"

    def __call__(self, x, mask=None, cache=None):
        x = x + self.self_attn(self.input_layernorm(x), mask=mask, cache=cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class SourceEmbedding(nn.Module):
    def __init__(self, weight, norm=None):
        super().__init__()
        self.weight, self.norm = weight, norm

    def __call__(self, tokens):
        h = self.weight[tokens]
        return h if self.norm is None else self.norm(h)


class SourceBody(nn.Module):
    def __init__(self, args, embedding, layers, norm):
        super().__init__()
        self.args = args
        self.embed_tokens = embedding
        self.layers = layers
        self.norm = norm
        self._swa_idx = next((i for i, layer in enumerate(layers) if layer.is_sliding), None)
        self._full_idx = next((i for i, layer in enumerate(layers) if not layer.is_sliding), None)

    def make_masks(self, h):
        """Return (full, sliding) allow-masks, exact source prefill geometry."""
        length = h.shape[1]
        q, k = mx.arange(length)[:, None], mx.arange(length)[None, :]
        full = k <= q
        blocks_back = int(self.args.sliding_window) // FLASH_BLOCK - 1
        overlay = (k // FLASH_BLOCK) >= (q // FLASH_BLOCK) - blocks_back
        # The block overlay already implies this rolling-window bound; include
        # both clauses explicitly, matching source's standard mask AND overlay.
        sliding = full & ((q - k) < int(self.args.sliding_window)) & overlay
        return full, sliding

    def __call__(self, tokens, cache=None):
        if cache is not None:
            raise ValueError("Verified source body supports cache-free full prefixes only")
        h = self.embed_tokens(tokens)
        full, sliding = self.make_masks(h)
        for layer in self.layers:
            h = layer(h, mask=sliding if layer.is_sliding else full, cache=None)
        return self.norm(h)


class SourceCausalLM(nn.Module):
    def __init__(self, args, body, head, load_report):
        super().__init__()
        self.args = args
        self.model = body
        self.lm_head = head
        # Report contains scalars/strings, not master arrays or tensor aliases.
        self.load_report = load_report

    @property
    def layers(self):
        return self.model.layers

    def __call__(self, tokens, cache=None):
        return self.lm_head(self.model(tokens, cache=cache))


def _arguments(config, quantized_forward):
    cfg = dict(config)
    cfg["quantized_forward"] = bool(quantized_forward)
    total = int(cfg["num_hidden_layers"])
    if cfg.get("layer_types") is None:
        every = int(cfg.get("swa_full_every", 5))
        cfg["layer_types"] = [
            "full_attention" if i % every == every - 1 or i == total - 1 else "sliding_attention"
            for i in range(total)
        ]
    cfg.setdefault("qk_norm", True)
    cfg.setdefault("qk_norm_gain", False)
    cfg.setdefault("embedding_norm", True)
    cfg.setdefault("qat_exempt_first_n_blocks", 0)
    if int(cfg["sliding_window"]) % FLASH_BLOCK:
        raise ValueError("Source sliding_window must be divisible by 32")
    if int(cfg["num_attention_heads"]) % int(cfg["num_key_value_heads"]):
        raise ValueError("Source attention heads must be divisible by KV heads")
    if cfg.get("tie_word_embeddings", False):
        raise ValueError("This pinned checkpoint uses an untied output head")
    return SimpleNamespace(**cfg)


def load_verified(quantized_forward: bool = True, path: str | Path = SOURCE_PATH,
                  cache_quantized_weights: bool = False):
    """Load original master weights/scales and untouched tokenizer assets.

    This function does not execute downloaded model/tokenizer Python. Explicit
    AutoTokenizer trust_remote_code=False preserves the pinned assets using the
    installed tokenizer implementation; the remote custom healing override is
    NOT executed. The coordinator owns any explicit prompt/healing variants.
    """
    if not isinstance(quantized_forward, bool):
        raise ValueError("quantized_forward must be an explicit bool")
    if not isinstance(cache_quantized_weights, bool):
        raise ValueError("cache_quantized_weights must be an explicit bool")
    path = Path(path)
    weight_path = path / "model.safetensors"
    if not weight_path.is_file():
        raise FileNotFoundError("Completed model.safetensors required; partial download is not admitted")
    args = _arguments(json.loads((path / "config.json").read_text()), quantized_forward)
    weights = mx.load(str(weight_path))
    source_keys = tuple(weights)
    consumed, discarded = [], []

    def take(name):
        if name not in weights:
            raise KeyError("Missing original checkpoint tensor: " + name)
        source = weights.pop(name)
        consumed.append(name)
        return _bf16(source)

    def linear(prefix, quantized):
        weight = take(prefix + ".weight")
        name = prefix + ".weight_scale"
        scale = take(name) if quantized else None
        if not quantized and name in weights:
            # Source quantized=False creates no active learned-scale parameter.
            del weights[name]
            discarded.append(name)
        return SourceLinear(weight, scale, cache_quantized_weights)

    embedding_weight = take("embedding.tok_embeddings.weight")
    emb_norm = SourceRMSNorm(args.rms_norm_eps, take("emb_norm.weight")) if args.embedding_norm else None
    embedding = SourceEmbedding(embedding_weight, emb_norm)
    layers = []
    for index in range(int(args.num_hidden_layers)):
        p = f"blocks.{index}"
        quantized = args.quantized_forward and index >= int(args.qat_exempt_first_n_blocks)
        norm1, norm2 = SourceRMSNorm(args.rms_norm_eps, take(p + ".norm1.weight")), SourceRMSNorm(args.rms_norm_eps, take(p + ".norm2.weight"))
        q, k, v, o = [linear(p + ".attn." + name, quantized) for name in ["wq", "wk", "wv", "wo"]]
        qn = kn = None
        if args.qk_norm:
            qweight = take(p + ".attn.q_norm.weight") if args.qk_norm_gain else None
            kweight = take(p + ".attn.k_norm.weight") if args.qk_norm_gain else None
            qn, kn = SourceRMSNorm(args.rms_norm_eps, qweight), SourceRMSNorm(args.rms_norm_eps, kweight)
        attention = SourceAttention(args, index, q, k, v, o, qn, kn)
        mlp = SourceMLP(linear(p + ".ffn.w_gate_up", quantized), linear(p + ".ffn.w_down", quantized))
        layers.append(SourceLayer(args, index, norm1, attention, norm2, mlp))
    norm = SourceRMSNorm(args.rms_norm_eps, take("norm_out.weight"))
    head = linear("embedding.output", False)
    if weights:
        raise ValueError("Unconsumed checkpoint keys: " + ", ".join(sorted(weights)))
    report: dict[str, Any] = {
        "checkpoint_path": str(weight_path), "source_tensor_count": len(source_keys),
        "consumed_tensor_count": len(consumed), "inactive_scale_count": len(discarded),
        "quantized_forward": quantized_forward, "runtime_parameter_dtype": "bfloat16",
        "cache_quantized_weights": cache_quantized_weights,
        "quant_cache_format": "exactint8grid; F32castonuse; wholearrayidentityinvalidation" if cache_quantized_weights else "disabled",
        "quant_cache_inplace_edit_policy": "callclear_quant_cacheafterinplaceelementedits",
        "master_arrays_retained": False, "checkpoint_written": False,
        "source_semantics": "independentMLXimplementationpendingnumericalparity",
        "tokenizer_remote_code_executed": False,
        "attention_backend": "MLXfastSDPAwithrepeatedKV; notbitwiseauditedtrainingkernel",
        "cache_mode": "none;fullprefixonly",
    }
    model = SourceCausalLM(args, SourceBody(args, embedding, layers, norm), head, report)
    mx.eval(model.parameters())
    tokenizer = AutoTokenizer.from_pretrained(str(path), trust_remote_code=False, local_files_only=True)
    return model, tokenizer
