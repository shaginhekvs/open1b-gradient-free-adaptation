# Copyright (c) Gensyn Ltd.
# Licensed under the Apache License, Version 2.0.
"""open-1b model configuration for Hugging Face transformers."""

from transformers import PretrainedConfig


class Open1BConfig(PretrainedConfig):
    """Configuration for open-1b, a 1.6B decoder-only transformer whose
    training can be independently verified (https://open1b.gensyn.ai).

    The architecture descends from Llama 3 with these deltas (see the model
    card for the full narrative):
      - gain-free per-head RMSNorm on Q and K before RoPE (``qk_norm`` /
        ``qk_norm_gain``)
      - RMSNorm on the token-embedding output (``embedding_norm``)
      - hybrid sliding-window attention: the last layer in each group of
        ``swa_full_every`` layers and the final layer are full-causal, the
        rest use a ``sliding_window``-key window
      - untied input embedding and LM head
      - int8 W8A8 LSQ quantization-aware training on all attention/FFN
        linears; each carries a learned per-channel ``weight_scale``.
        ``quantized_forward`` selects whether inference emulates the int8
        grid (default) or runs plain bf16 GEMMs on the master weights.
    """

    model_type = "open1b"

    def __init__(
        self,
        vocab_size: int = 128256,
        hidden_size: int = 2048,
        num_hidden_layers: int = 24,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 4,
        head_dim: int = 128,
        intermediate_size: int = 5632,
        max_position_embeddings: int = 4096,
        rope_theta: float = 500000.0,
        rms_norm_eps: float = 1e-5,
        qk_norm: bool = True,
        qk_norm_gain: bool = False,
        embedding_norm: bool = True,
        sliding_window: int = 512,
        swa_full_every: int = 5,
        layer_types: list | None = None,
        quantized_forward: bool = True,
        qat_exempt_first_n_blocks: int = 0,
        tie_word_embeddings: bool = False,
        **kwargs,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.qk_norm = qk_norm
        self.qk_norm_gain = qk_norm_gain
        self.embedding_norm = embedding_norm
        if sliding_window % 32 != 0:
            raise ValueError(
                "sliding_window must be a multiple of 32: the training flash "
                "kernel masks at 32-token block granularity and the port "
                "reproduces that"
            )
        self.sliding_window = sliding_window
        self.swa_full_every = swa_full_every
        # Same formula as the training model: the last layer of each group of
        # swa_full_every layers is full-causal, the rest slide; the final
        # layer is always full-causal. transformers reads `layer_types` to
        # build hybrid masks and rolling sliding-window cache buffers.
        if layer_types is None:
            layer_types = [
                "full_attention"
                if (i % swa_full_every == swa_full_every - 1
                    or i == num_hidden_layers - 1)
                else "sliding_attention"
                for i in range(num_hidden_layers)
            ]
        self.layer_types = layer_types
        self.quantized_forward = quantized_forward
        self.qat_exempt_first_n_blocks = qat_exempt_first_n_blocks
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
