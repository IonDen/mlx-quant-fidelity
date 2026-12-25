from types import SimpleNamespace

import pytest

from mlx_quant_fidelity import costs
from mlx_quant_fidelity.costs import KVLayout, kv_bytes_per_token, kv_layout, v_dim_kwarg
from mlx_quant_fidelity.probes import kv as kvmod


def test_kv_bytes_per_token_hand_value():
    # elements/token = 2*K,V * 2 layers * 4 kv-heads * 64 head_dim = 1024
    # bytes/element  = 4/8 + 4/64 = 0.5 + 0.0625 = 0.5625
    # total          = 1024 * 0.5625 = 576
    assert kv_bytes_per_token(n_layers=2, n_kv_heads=4, head_dim=64, bits=4, group_size=64) == 576


def test_kv_bytes_smaller_group_costs_more():
    big = kv_bytes_per_token(n_layers=2, n_kv_heads=4, head_dim=64, bits=4, group_size=64)
    small = kv_bytes_per_token(
        n_layers=2, n_kv_heads=4, head_dim=64, bits=4, group_size=32
    )  # group=32: 640
    assert small > big  # the group scale/bias overhead must be visible to the Pareto


def test_kv_bytes_higher_bits_costs_more():
    four = kv_bytes_per_token(n_layers=2, n_kv_heads=4, head_dim=64, bits=4, group_size=64)
    eight = kv_bytes_per_token(n_layers=2, n_kv_heads=4, head_dim=64, bits=8, group_size=64)
    assert eight > four


def test_kv_bytes_scales_with_model_shape():
    # linear in n_layers, n_kv_heads, head_dim — a hardcoded factor fails one of these.
    base = kv_bytes_per_token(n_layers=2, n_kv_heads=4, head_dim=64, bits=4, group_size=64)  # 576
    assert (
        kv_bytes_per_token(n_layers=4, n_kv_heads=4, head_dim=64, bits=4, group_size=64) == 2 * base
    )
    assert (
        kv_bytes_per_token(n_layers=2, n_kv_heads=8, head_dim=64, bits=4, group_size=64) == 2 * base
    )
    assert (
        kv_bytes_per_token(n_layers=2, n_kv_heads=4, head_dim=128, bits=4, group_size=64)
        == 2 * base
    )


def test_kv_bytes_rejects_nonpositive_group_size():
    with pytest.raises(ValueError, match="group_size must be positive"):
        kv_bytes_per_token(n_layers=2, n_kv_heads=4, head_dim=64, bits=4, group_size=0)


# --- kv_layout: which widths a model's KV cache stores ---------------------------------------

_V2_FIELDS = {"qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128}
_LATENT_FIELDS = {**_V2_FIELDS, "kv_lora_rank": 512}


@pytest.mark.parametrize("model_type", ["deepseek_v2", "youtu_llm"])
def test_kv_layout_expanded_cache_adds_rope_to_k(model_type):
    """Bug: K drops the rope part, or V is read from the wrong field. Hand values from
    deepseek_v2.py:224-232 and youtu_llm.py:117-125: K is concat(k_nope, k_pe), V is values."""
    fields = {"qk_nope_head_dim": 96, "qk_rope_head_dim": 32, "v_head_dim": 64}
    assert kv_layout(model_type, fields.get) == KVLayout(k_dim=128, v_dim=64, modelled=True)
    assert kv_layout(model_type, _V2_FIELDS.get) == KVLayout(k_dim=192, v_dim=128, modelled=True)


def test_kv_layout_no_mla_fields_keeps_the_old_rule():
    """Bug: a K == V model loses its old rule and is refused or given invented widths."""
    assert kv_layout("llama", {}.get) == KVLayout(k_dim=None, v_dim=None, modelled=True)


@pytest.mark.parametrize(
    "model_type",
    [
        "deepseek_v3",
        "deepseek_v32",
        "longcat_flash",
        "longcat_flash_ngram",
        "glm_moe_dsa",
        "glm4_moe_lite",
        "kimi_vl",
        "kimi_k25",
        "kimi_linear",
        "kimi_k2",  # mlx-lm's MODEL_REMAPPING sends these two to deepseek_v3
        "joyai_llm_flash",
        "minicpm3",
        "mimo_v2_flash",
        "brand_new_mla_model",
    ],
)
def test_kv_layout_same_fields_elsewhere_are_not_modelled(model_type):
    """Bug: the rule keys on the fields alone, so a latent cache gets the expanded widths."""
    assert kv_layout(model_type, _LATENT_FIELDS.get) == KVLayout(
        k_dim=None, v_dim=None, modelled=False
    )


@pytest.mark.parametrize(
    "field", ["qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "kv_lora_rank"]
)
def test_kv_layout_any_single_mla_field_marks_the_layout(field):
    """Bug: one field drops out of the detection. Each is the only one some mlx-lm model is sure
    to carry: kimi_linear's qk fields are optional, mimo_v2_flash has only v_head_dim."""
    assert kv_layout("mystery", {field: 64}.get).modelled is False


@pytest.mark.parametrize("missing", ["qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"])
def test_kv_layout_deepseek_v2_missing_a_field_is_not_modelled(missing):
    """Bug: a partial config guesses a width from the fields it has."""
    fields = {k: v for k, v in _V2_FIELDS.items() if k != missing}
    assert kv_layout("deepseek_v2", fields.get).modelled is False


def test_kv_layout_deepseek_v2_with_no_fields_is_not_modelled():
    """Bug: an expanded model with no widths falls through to the K == V rule."""
    assert kv_layout("deepseek_v2", {}.get).modelled is False


@pytest.mark.parametrize("bad", [0, -64, True, "64", 64.0, None])
def test_kv_layout_field_must_be_a_positive_int(bad):
    """Bug: a bool, a string, zero or a negative is taken as a width (True would add 1 to K)."""
    assert kv_layout("deepseek_v2", {**_V2_FIELDS, "qk_rope_head_dim": bad}.get).modelled is False
    assert kv_layout("deepseek_v2", {**_V2_FIELDS, "v_head_dim": bad}.get).modelled is False


@pytest.mark.parametrize("value", [128.0, "128", True])
def test_kv_layout_any_non_none_mla_value_marks_another_type(value):
    """Bug: only a positive int counts as an MLA field, so a float or string width on a model
    the registry does not model falls through to the hidden//heads gate."""
    assert kv_layout("llama", {"v_head_dim": value}.get) == KVLayout(
        k_dim=None, v_dim=None, modelled=False
    )


@pytest.mark.parametrize("model_type", [None, 7, ["deepseek_v2"]])
def test_kv_layout_non_string_model_type_is_not_the_expanded_rule(model_type):
    """Bug: an unhashable model_type crashes the lookup, or a non-string reaches the rule."""
    assert kv_layout(model_type, _V2_FIELDS.get).modelled is False
    assert kv_layout(model_type, {}.get).modelled is True


# --- K and V widths counted separately (v_dim) -----------------------------------------------

# DeepSeek-V2-Lite: 27 layers, 16 KV heads, K = 128 + 64 = 192, V = 128 (config.json at a33a8ad).
_V2_LITE = {"n_layers": 27, "n_kv_heads": 16, "head_dim": 192, "v_dim": 128}


def test_kv_bytes_counts_v_at_its_own_width_4bit():
    """Bug: V is still counted at K's width (2 * K elements instead of K + V).
    27 * 16 * (192 + 128) * (4/8 + 4/64) = 432 * 320 * 0.5625 = 77760."""
    assert kv_bytes_per_token(**_V2_LITE, bits=4, group_size=64) == 77760


def test_kv_bytes_counts_v_at_its_own_width_8bit():
    """Bug: V is still counted at K's width. 432 * 320 * (8/8 + 4/64) = 432 * 340 = 146880."""
    assert kv_bytes_per_token(**_V2_LITE, bits=8, group_size=64) == 146880


def test_kv_bytes_explicit_equal_v_dim_matches_the_default():
    """Bug: an explicit v_dim equal to head_dim takes a different rounding path than None."""
    assert (
        kv_bytes_per_token(n_layers=2, n_kv_heads=4, head_dim=64, v_dim=64, bits=4, group_size=64)
        == 576
    )


def test_v_dim_kwarg_passes_v_dim_only_when_it_differs_from_k():
    """Bug: None is forwarded as v_dim=None, a V equal to K is forwarded (an old-signature
    method then fails on a K == V model, against the documented promise), or a V that differs
    from K, or a V next to an unknown K, is dropped."""
    assert v_dim_kwarg(None, 128) == {}
    assert v_dim_kwarg(128, 128) == {}
    assert v_dim_kwarg(128, 192) == {"v_dim": 128}
    assert v_dim_kwarg(128, None) == {"v_dim": 128}


class _OldSignatureMethod:
    """A method written against the pre-0.12.0 signature: no ``v_dim`` parameter anywhere."""

    def bytes_per_token(self, *, n_layers: int, n_kv_heads: int, head_dim: int) -> int:
        return 100

    def working_set_bytes(
        self, *, window: int, dtype_bytes: int, n_layers: int, n_kv_heads: int, head_dim: int
    ) -> int:
        return 7


def test_old_signature_method_gets_no_v_dim_on_an_expanded_type_with_equal_widths():
    """Bug: a deepseek_v2 config with K = 128 + 64 = 192 and V = 192 hands v_dim=192 to a method
    with the old signature, which raises TypeError in the memory gate. By hand: the fp16
    reference cache is 2 layers · 4 heads · (192 + 192) · 2 B · 256 = 1_572_864, plus the
    method's 100 B/token · 256 = 25_600; working set 7."""
    fields = {
        "num_hidden_layers": 2,
        "num_key_value_heads": 4,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 192,
        "kv_lora_rank": 512,
    }
    layout = kv_layout("deepseek_v2", fields.get)
    assert layout == KVLayout(k_dim=192, v_dim=192, modelled=True)
    ws, ctl, caches = kvmod._gate_extra_bytes(
        _OldSignatureMethod(),  # type: ignore[arg-type]
        None,
        window=256,
        args=SimpleNamespace(model_type="deepseek_v2", **fields),
        head_dim=layout.k_dim,
        v_dim=layout.v_dim,
    )
    assert (ws, ctl, caches) == (7, 0, 1_598_464)


def test_kv_layout_minicpm3_is_not_modelled():
    """minicpm3.py:52 caches V at hidden_size // num_attention_heads, no MLA field states it.
    Bug: minicpm3 is added to _EXPANDED_KV_MODEL_TYPES and gets an invented qk/v width."""
    fields = {
        "qk_nope_head_dim": 64,
        "qk_rope_head_dim": 32,
        "kv_lora_rank": 256,
        "hidden_size": 2560,
        "num_attention_heads": 40,
    }
    assert kv_layout("minicpm3", fields.get) == KVLayout(k_dim=None, v_dim=None, modelled=False)


def test_kv_layout_mimo_v2_flash_is_not_modelled():
    """mimo_v2_flash.py:61-72 picks K/V widths per layer (full vs sliding-window attention).
    Bug: mimo_v2_flash is added to _EXPANDED_KV_MODEL_TYPES and one width pair is costed."""
    fields = {"head_dim": 192, "v_head_dim": 128, "swa_head_dim": 192, "swa_v_head_dim": 128}
    assert kv_layout("mimo_v2_flash", fields.get) == KVLayout(
        k_dim=None, v_dim=None, modelled=False
    )


# --- how many heads the cache is split into, and the memory gate's own view ------------------

# Four key-value heads declared against sixteen attention heads. mlx-lm's expanded attentions
# never read the smaller count (deepseek_v2.py:134, youtu_llm.py:43).
_UNEQUAL_HEADS = {"num_attention_heads": 16, "num_key_value_heads": 4}
# openbmb/MiniCPM3-4B's config.json.
_MINICPM3_FIELDS = {
    "hidden_size": 2560,
    "num_attention_heads": 40,
    "num_key_value_heads": 40,
    "qk_nope_head_dim": 64,
    "qk_rope_head_dim": 32,
    "kv_lora_rank": 256,
}


@pytest.mark.parametrize("model_type", ["deepseek_v2", "youtu_llm"])
def test_kv_layout_expanded_cache_has_one_head_per_attention_head(model_type):
    """Bug: the head count is read from num_key_value_heads (4) instead of
    num_attention_heads (16)."""
    assert kv_layout(model_type, {**_V2_FIELDS, **_UNEQUAL_HEADS}.get).n_heads == 16


def test_kv_layouts_with_different_head_counts_are_not_equal():
    """Bug: the head count takes no part in ==, so a comparison with a whole KVLayout passes
    whatever count the config reader returns."""
    sixteen = kv_layout("deepseek_v2", {**_V2_FIELDS, **_UNEQUAL_HEADS}.get)
    assert sixteen != KVLayout(k_dim=192, v_dim=128, modelled=True, n_heads=4)


def test_kv_layout_expanded_cache_keeps_its_heads_when_a_width_is_missing():
    """Bug: the early return for an unreadable width drops the head count, so the memory gate
    goes back to num_key_value_heads."""
    fields = {**_V2_FIELDS, **_UNEQUAL_HEADS, "v_head_dim": None}
    layout = kv_layout("deepseek_v2", fields.get)
    assert (layout.modelled, layout.n_heads) == (False, 16)


@pytest.mark.parametrize("bad", [None, 0, -16, True, "16", 16.0])
def test_kv_layout_unusable_head_count_is_none(bad):
    """Bug: the count skips the positive-int check, so 0 or True reaches a byte figure."""
    fields = {**_V2_FIELDS, "num_attention_heads": bad, "num_key_value_heads": 4}
    layout = kv_layout("deepseek_v2", fields.get)
    assert (layout.k_dim, layout.v_dim, layout.n_heads) == (192, 128, None)


@pytest.mark.parametrize("model_type", ["llama", "deepseek_v3", "minicpm3", None])
def test_kv_layout_states_no_head_count_for_other_types(model_type):
    """Bug: every model gets num_attention_heads, so a grouped-query cache is counted 4x."""
    assert kv_layout(model_type, {**_LATENT_FIELDS, **_UNEQUAL_HEADS}.get).n_heads is None
    assert kv_layout(model_type, _UNEQUAL_HEADS.get).n_heads is None


def test_kv_gate_layout_minicpm3_widths_and_heads():
    """Bug: K drops the rope part, V is not hidden // heads, or the heads come from
    num_key_value_heads. minicpm3.py: K = 64 + 32 = 96, V = 2560 // 40 = 64, 40 heads. The layout
    stays unmodelled, so handing it to a cost site still gives no cost."""
    layout = costs.kv_gate_layout("minicpm3", {**_MINICPM3_FIELDS, "num_key_value_heads": 8}.get)
    assert (layout.k_dim, layout.v_dim, layout.n_heads) == (96, 64, 40)
    assert layout.modelled is False


@pytest.mark.parametrize(
    "field", ["qk_nope_head_dim", "qk_rope_head_dim", "hidden_size", "num_attention_heads"]
)
@pytest.mark.parametrize("bad", [None, 0, -32, True, "32"])
def test_kv_gate_layout_minicpm3_states_all_or_nothing(field, bad):
    """Bug: one unreadable field gives a partial layout, or a width of 0."""
    layout = costs.kv_gate_layout("minicpm3", {**_MINICPM3_FIELDS, field: bad}.get)
    assert (layout.k_dim, layout.v_dim, layout.n_heads) == (None, None, None)


def test_kv_gate_layout_minicpm3_value_width_that_rounds_to_zero_is_unknown():
    """Bug: hidden // heads is not checked after the division: 39 // 40 = 0 would size V at 0."""
    layout = costs.kv_gate_layout("minicpm3", {**_MINICPM3_FIELDS, "hidden_size": 39}.get)
    assert (layout.k_dim, layout.v_dim, layout.n_heads) == (None, None, None)


@pytest.mark.parametrize(
    ("model_type", "expected"),
    [
        ("deepseek_v2", (192, 128, 16, True)),
        ("youtu_llm", (192, 128, 16, True)),
        ("deepseek_v3", (None, None, None, False)),
        ("brand_new_mla_model", (None, None, None, False)),
        (["minicpm3"], (None, None, None, False)),
    ],
)
def test_kv_gate_layout_other_types_are_as_in_kv_layout(model_type, expected):
    """Bug: the gate's MiniCPM3 rule keys on the fields, so it also sizes a latent cache."""
    fields = {**_LATENT_FIELDS, **_UNEQUAL_HEADS, "hidden_size": 2048}
    layout = costs.kv_gate_layout(model_type, fields.get)
    assert (layout.k_dim, layout.v_dim, layout.n_heads, layout.modelled) == expected
