"""Pure cost-denominator functions for `compare` (the Pareto x-axis) and the KV-layout registry."""

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass

# mlx-lm 0.31.3 attentions that cache concat(k_nope, k_pe) at qk_nope + qk_rope and values at
# v_head_dim, per head (deepseek_v2.py:224-232, youtu_llm.py:117-125). The heads are
# num_attention_heads (deepseek_v2.py:134, youtu_llm.py:43); num_key_value_heads is never read.
_EXPANDED_KV_MODEL_TYPES = frozenset({"deepseek_v2", "youtu_llm"})
_MLA_FIELDS = ("qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "kv_lora_rank")


def kv_bytes_per_token(
    *,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    bits: int,
    group_size: int,
    v_dim: int | None = None,
) -> int:
    """KV-cache bytes per token for a quantized cache, incl. per-group scale+bias overhead.

    Per element: ``bits/8`` packed + a fp16 scale (2 B) and fp16 bias (2 B) amortized over
    ``group_size``. Counts K and V across every layer. The group overhead is load-bearing — a
    smaller group_size buys accuracy but costs bytes, and the Pareto must see it. See
    docs/ranking-principles.md (the cost axis).

    K is ``head_dim`` wide and V is ``v_dim`` wide per head; ``v_dim=None`` means V = K.

    The ``4 / group_size`` term (scale + bias = 2 B + 2 B = 4 B per group) assumes a
    **bf16/fp16 KV cache**, which is the only path validated on Apple Silicon (MLX's
    ``QuantizedKVCache`` stores scales/biases in the input dtype, always bf16/fp16 here).
    An fp32 KV cache would instead carry 8 B of overhead per group
    (``8 / group_size`` bytes/element), but that path is not currently supported.
    """
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    v_width = head_dim if v_dim is None else v_dim
    elements_per_token = n_layers * n_kv_heads * (head_dim + v_width)  # K and V
    bytes_per_element = bits / 8 + 4 / group_size  # 4 B = fp16 scale + fp16 bias per group
    return round(elements_per_token * bytes_per_element)


@dataclass(frozen=True, slots=True, kw_only=True)
class KVLayout:
    """The heads and per-head K and V widths a model's cache stores, as far as its config can say.

    ``modelled=False``: the config carries MLA fields this module cannot read as cache widths.
    ``k_dim``/``v_dim`` are None on such a layout and on a model with no MLA fields at all; the
    one exception is :func:`kv_gate_layout`, which can fill them on a layout that is not modelled.

    ``n_heads`` is set only where the cache is split over another count than the usual
    ``num_key_value_heads``; None means the caller reads that field as for any other model.
    """

    k_dim: int | None
    v_dim: int | None
    modelled: bool
    n_heads: int | None = None


def _positive_int(value: object) -> int | None:
    """``value`` if it is a positive non-bool int, else None."""
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def kv_layout(model_type: object, field: Callable[[str], object]) -> KVLayout:
    """Resolve the cached widths and heads from ``model_type`` and a config or ``ModelArgs`` reader.

    Keyed on ``model_type``, because the field names do not say what the cache stores: models
    with these same fields cache a shared latent, or take V from another source.
    """
    if isinstance(model_type, str) and model_type in _EXPANDED_KV_MODEL_TYPES:
        k_nope = _positive_int(field("qk_nope_head_dim"))
        k_rope = _positive_int(field("qk_rope_head_dim"))
        v_dim = _positive_int(field("v_head_dim"))
        n_heads = _positive_int(field("num_attention_heads"))
        if k_nope is None or k_rope is None or v_dim is None:
            return KVLayout(k_dim=None, v_dim=None, modelled=False, n_heads=n_heads)
        return KVLayout(k_dim=k_nope + k_rope, v_dim=v_dim, modelled=True, n_heads=n_heads)
    has_mla_field = any(field(name) is not None for name in _MLA_FIELDS)
    return KVLayout(k_dim=None, v_dim=None, modelled=not has_mla_field)


def kv_gate_layout(model_type: object, field: Callable[[str], object]) -> KVLayout:
    """:func:`kv_layout` for the memory pre-flight, which also sizes MiniCPM3's cache.

    mlx-lm 0.31.3's minicpm3 caches K at ``qk_nope_head_dim + qk_rope_head_dim`` and V at
    ``hidden_size // num_attention_heads`` over ``num_attention_heads`` heads (minicpm3.py:48-53,
    138-142). The figure only decides whether a run fits in memory: the layout stays
    ``modelled=False``, so no cost is computed from it. If any of the four fields is unusable, the
    answer is ``kv_layout``'s, and the caller keeps its own estimate.
    """
    layout = kv_layout(model_type, field)
    if model_type != "minicpm3":
        return layout
    k_nope = _positive_int(field("qk_nope_head_dim"))
    k_rope = _positive_int(field("qk_rope_head_dim"))
    hidden = _positive_int(field("hidden_size"))
    n_heads = _positive_int(field("num_attention_heads"))
    if k_nope is None or k_rope is None or hidden is None or n_heads is None:
        return layout
    v_dim = hidden // n_heads
    if v_dim == 0:
        return layout
    return dataclasses.replace(layout, k_dim=k_nope + k_rope, v_dim=v_dim, n_heads=n_heads)


def v_dim_kwarg(v_dim: int | None, head_dim: int | None) -> dict[str, int]:
    """``{"v_dim": v_dim}`` when the value width is known and differs from ``head_dim``, else ``{}``.

    ``head_dim`` is the key width in effect at the call site (None when unknown).

    Call sites spread this into a method's cost, working-set or gate call, so a method written
    against the older signature (no ``v_dim``) keeps working on every model whose K and V widths
    are equal.
    """
    return {} if v_dim is None or v_dim == head_dim else {"v_dim": v_dim}
