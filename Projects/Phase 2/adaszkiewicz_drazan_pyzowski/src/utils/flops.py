"""Algorithmic FLOP estimates for the PoC's Qwen3 generation path."""

from __future__ import annotations


def estimate_qwen_flops(config, *, input_tokens: int, output_tokens: int, prefill_depth: int) -> tuple[int, int]:
    """Return prefill and decode FLOPs for full causal attention with a KV cache.

    Count two FLOPs per multiply-accumulate in the attention projections, attention
    scores and value mixing, MLP, and language-model head. Count only causal
    query-key pairs. The estimate omits bias, elementwise operations and kernel
    overhead, including quantization and dequantization.
    """
    hidden = config.hidden_size
    intermediate = config.intermediate_size
    head_dim = getattr(config, "head_dim", None) or hidden // config.num_attention_heads
    query_width = config.num_attention_heads * head_dim
    kv_width = config.num_key_value_heads * head_dim

    projection_flops = 2 * hidden * (2 * query_width + 2 * kv_width + 3 * intermediate)
    attention_flops_per_pair = 4 * query_width
    logits_flops = 2 * hidden * config.vocab_size

    prefill_pairs = input_tokens * (input_tokens + 1) // 2
    prefill_flops = prefill_depth * (
        input_tokens * projection_flops + prefill_pairs * attention_flops_per_pair
    ) + logits_flops

    # The final prompt position produces the first token. Each later forward
    # consumes one cached decoding position and projects logits for the next token.
    decode_tokens = output_tokens - 1
    decode_pairs = decode_tokens * input_tokens + decode_tokens * (decode_tokens + 1) // 2
    decode_flops = config.num_hidden_layers * (
        decode_tokens * projection_flops + decode_pairs * attention_flops_per_pair
    ) + decode_tokens * logits_flops

    return prefill_flops, decode_flops
