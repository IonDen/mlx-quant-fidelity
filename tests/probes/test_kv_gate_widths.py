"""The memory pre-flight and the report's analytic figure at the heads and widths a cache stores.

The figures are read through ``score_kv_config``: a run is let past the gate with exactly the
bytes the caches need and refused with one byte less. The tiny models are mlx-lm's own classes at
their random initial weights; nothing is read from disk.
"""

import importlib
import types

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models.cache import make_prompt_cache
from tests.probes.fake_kv_method import FakeKVMethod

from mlx_quant_fidelity.corpora.provenance import Corpus, CorpusProvenance
from mlx_quant_fidelity.errors import CacheNotQuantizableError, LogitsBudgetError
from mlx_quant_fidelity.probes import kv as kvmod
from mlx_quant_fidelity.probes.kv import score_kv_config
from mlx_quant_fidelity.probes.kv_methods import (
    AffineKVMethod,
    StockKVMethod,
    TurboQuantKVMethod,
    TurboQuantVOnlyKVMethod,
)

# openbmb/MiniCPM3-4B's config.json; the vocabulary is cut to 4 to keep the logits term small.
_MINICPM3 = {
    "model_type": "minicpm3",
    "num_hidden_layers": 62,
    "hidden_size": 2560,
    "num_attention_heads": 40,
    "num_key_value_heads": 40,
    "qk_nope_head_dim": 64,
    "qk_rope_head_dim": 32,
    "kv_lora_rank": 256,
    "vocab_size": 4,
}
# DeepSeek-V2-Lite's geometry with a key-value head count its attention would not read.
_EXPANDED = {
    "num_hidden_layers": 27,
    "hidden_size": 2048,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,
    "kv_lora_rank": 512,
    "vocab_size": 4,
}
_LLAMA_GQA = {
    "model_type": "llama",
    "num_hidden_layers": 16,
    "hidden_size": 2048,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "vocab_size": 4,
}
_EXPANDED_TYPES = ["deepseek_v2", "youtu_llm"]


class _StoresNothing(FakeKVMethod):
    """Adds no bytes of its own, so the gate's KV figure is the reference cache alone."""

    def check(self, *, head_dim, model_type, v_dim=None):
        self.checked = (head_dim, v_dim)
        return []

    def bytes_per_token(self, *, n_layers, n_kv_heads, head_dim, v_dim=None):
        return 0

    def working_set_bytes(self, *, window, n_layers, n_kv_heads, head_dim, dtype_bytes, v_dim=None):
        return 0


class _PastTheGateError(Exception):
    """Raised by the first cache construction, which only a run the gate let through reaches."""


def _model(fields, **changes):
    return types.SimpleNamespace(args=types.SimpleNamespace(**{**fields, **changes}))


def _corpus(window, n_chunks=1):
    length = min(8, window)
    chunks = tuple(mx.arange(length) % 4 for _ in range(n_chunks))
    provenance = CorpusProvenance(
        "x", "test", "org/m", window, window, "none", "drop", "raw", length * n_chunks
    )
    return Corpus(chunks=chunks, provenance=provenance)


def _is_refused(
    monkeypatch, model, kv_bytes, *, window, vocab, resident, method, quantize_start, control
):
    """Run with room for the weights, the paired logits and ``kv_bytes`` of cache, no more.

    The wired cap is pinned at 20 GiB, so the 70% rule on it (14 GiB) refuses none of these runs
    on any machine and only the room decides.
    """

    def _no_cache(_model):
        raise _PastTheGateError

    logits = 10 * (window - 1) * vocab * 4  # ten fp32 arrays of window - 1 positions
    room = resident + logits + kv_bytes
    monkeypatch.setattr(kvmod, "_max_working_set_bytes", lambda: 2 * 1024**3 + room)
    monkeypatch.setattr(kvmod, "compute_safe_caps_gb", lambda: (20, 22))
    monkeypatch.setattr(kvmod, "make_prompt_cache", _no_cache, raising=False)
    try:
        score_kv_config(
            model,
            _corpus(window),
            model_id="org/m",
            method=method,
            quantize_start=quantize_start,
            control=control,
        )
    except LogitsBudgetError:
        return True
    except _PastTheGateError:
        return False
    raise AssertionError("the run neither met the gate nor built a cache")


def _assert_gate_counts(
    monkeypatch,
    model,
    kv_bytes,
    *,
    window=4096,
    vocab=4,
    resident=0,
    method=None,
    quantize_start=0,
    control=False,
):
    """The gate's KV figure is exactly ``kv_bytes``: that much room is enough, a byte less is not."""
    run = {
        "window": window,
        "vocab": vocab,
        "resident": resident,
        "method": _StoresNothing() if method is None else method,
        "quantize_start": quantize_start,
        "control": control,
    }
    assert not _is_refused(monkeypatch, model, kv_bytes, **run), "the gate counts more"
    assert _is_refused(monkeypatch, model, kv_bytes - 1, **run), "the gate counts less"


# --- MiniCPM3 in the pre-flight ---------------------------------------------------------------


@pytest.mark.parametrize("kv_heads", [40, 8], ids=["published", "fewer-kv-heads"])
def test_minicpm3_reference_cache_is_counted_at_its_stored_widths(monkeypatch, kv_heads):
    """Bug: K and V are both counted at hidden // heads = 64 (2,600,468,480), or the heads come
    from num_key_value_heads. By hand: 62 layers, 40 heads, (96 + 64) wide, 2 B, 4096 tokens."""
    model = _model(_MINICPM3, num_key_value_heads=kv_heads)
    _assert_gate_counts(monkeypatch, model, 3_250_585_600)


def test_minicpm3_deployment_counts_the_prefix_cache_too(monkeypatch):
    """Bug: only one of the two fp16 caches gets the new widths. 2 * 3,250,585,600."""
    _assert_gate_counts(monkeypatch, _model(_MINICPM3), 6_501_171_200, quantize_start=1)


def test_minicpm3_stored_cache_is_counted_at_the_same_widths(monkeypatch):
    """Bug: the method's stored cache is still sized at 64 + 64. Stock 4:32 stores
    62 * 40 * 160 * 0.625 = 248,000 B/token, 1,015,808,000 over 4096, on top of 3,250,585,600."""
    _assert_gate_counts(
        monkeypatch,
        _model(_MINICPM3),
        4_266_393_600,
        method=StockKVMethod(bits=4, group_size=32),
    )


def test_minicpm3_gate_terms_with_fewer_kv_heads():
    """Bug: one of the three terms is sized on num_key_value_heads = 8, or the working set does
    not get the value width. A token has 62 layers * 40 heads * (96 + 64) = 396,800 elements:
      fp16 copy     396,800 * 2 B * 4096 = 3,250,585,600
      stored cache  396,800 * (4/8 + 4/32) B * 4096 = 1,015,808,000
    The affine method's working set is one fp16 copy; the control lane is its stored cache and a
    working set; the KV caches are the fp16 reference and the method's stored cache."""
    method = AffineKVMethod(k_bits=4, v_bits=4, group_size=32)
    terms = kvmod._gate_extra_bytes(
        method,
        method,
        window=4096,
        args=_model(_MINICPM3, num_key_value_heads=8).args,
        head_dim=96,
        v_dim=64,
    )
    assert terms == (3_250_585_600, 4_266_393_600, 4_266_393_600)


def test_minicpm3_control_lane_is_counted_at_the_same_heads_and_widths(monkeypatch):
    """Bug: the control lane is sized on num_key_value_heads = 8, or left out of the figure.
    Stock 4:32 has no working set and its control is affine 4/4 g32. By hand, over 4096 tokens:
      reference cache, fp16     62 * 40 * 160 * 2     * 4096 = 3,250,585,600
      stored cache              62 * 40 * 160 * 0.625 * 4096 = 1,015,808,000
      control's stored cache    the same                       1,015,808,000
      control's working set     one fp16 copy                  3,250,585,600
    Together 8,532,787,200."""
    _assert_gate_counts(
        monkeypatch,
        _model(_MINICPM3, num_key_value_heads=8),
        8_532_787_200,
        method=StockKVMethod(bits=4, group_size=32),
        control=True,
    )


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"qk_nope_head_dim": None}, id="no-qk_nope"),
        pytest.param({"qk_nope_head_dim": 0}, id="zero-qk_nope"),
        pytest.param({"qk_rope_head_dim": None}, id="no-qk_rope"),
        pytest.param({"qk_rope_head_dim": -32}, id="negative-qk_rope"),
        pytest.param({"hidden_size": None, "head_dim": 64}, id="no-hidden_size"),
        pytest.param({"num_attention_heads": None, "head_dim": 64}, id="no-attention-heads"),
        pytest.param({"num_attention_heads": 0, "head_dim": 64}, id="zero-attention-heads"),
    ],
)
def test_minicpm3_with_an_unreadable_field_keeps_a_figure(monkeypatch, changes):
    """Bug: a missing field drops the KV figure to 0, sizes a width at 0, or takes the heads
    without the widths. 62 layers, 20 key-value heads, (64 + 64) wide, 2 B, 4096 tokens."""
    model = _model(_MINICPM3, num_key_value_heads=20, **changes)
    _assert_gate_counts(monkeypatch, model, 1_300_234_240)


def test_minicpm3_check_still_gets_no_width(monkeypatch):
    """Bug: the gate's widths reach method.check, which then gates a layout it cannot state."""
    method = _StoresNothing()
    _assert_gate_counts(monkeypatch, _model(_MINICPM3), 3_250_585_600, method=method)
    assert method.checked == (None, None)


@pytest.mark.parametrize(
    "method", [TurboQuantKVMethod(bits=4), TurboQuantVOnlyKVMethod(v_bits=4)], ids=["kv", "v-only"]
)
def test_minicpm3_is_still_refused_by_turboquant(method):
    """Bug: the gate's widths reach the TurboQuant layout check and that layout is marked
    modelled; the value-only method would then accept V = 64, which no real run has confirmed."""
    with pytest.raises(CacheNotQuantizableError, match="widths cannot be read from its config"):
        score_kv_config(_model(_MINICPM3), _corpus(8), model_id="org/m", method=method)


# --- the expanded types and everything else in the pre-flight ---------------------------------


@pytest.mark.parametrize("model_type", _EXPANDED_TYPES)
def test_expanded_type_is_gated_on_its_attention_heads(monkeypatch, model_type):
    """Bug: the gate multiplies by num_key_value_heads = 4 (283,115,520). By hand:
    27 layers, 16 heads, (192 + 128) wide, 2 B, 4096 tokens."""
    _assert_gate_counts(monkeypatch, _model(_EXPANDED, model_type=model_type), 1_132_462_080)


@pytest.mark.parametrize("model_type", _EXPANDED_TYPES)
def test_expanded_type_without_attention_heads_keeps_its_kv_heads(monkeypatch, model_type):
    """Bug: an unknown num_attention_heads drops the KV figure to 0. 27 * 4 * 320 * 2 * 4096."""
    model = _model(_EXPANDED, model_type=model_type, num_attention_heads=None)
    _assert_gate_counts(monkeypatch, model, 283_115_520)


def test_grouped_query_llama_is_gated_on_its_kv_heads(monkeypatch):
    """Bug: every model is counted at num_attention_heads, 4x too much here. 16 layers, 8
    key-value heads, (64 + 64) wide, 2 B, 4096 tokens."""
    _assert_gate_counts(monkeypatch, _model(_LLAMA_GQA), 134_217_728)


# --- against caches that mlx-lm's own models fill ---------------------------------------------

_TINY = {
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 1,
    "intermediate_size": 32,
    "q_lora_rank": 16,
    "kv_lora_rank": 16,
    "vocab_size": 32,
    "rms_norm_eps": 1e-6,
}
_TINY_EXPANDED = {
    **_TINY,
    "hidden_size": 32,
    "qk_nope_head_dim": 48,
    "qk_rope_head_dim": 16,
    "v_head_dim": 32,
}
_TINY_CONFIGS = {
    "deepseek_v2": {
        **_TINY_EXPANDED,
        "rope_scaling": {
            "factor": 1.0,
            "original_max_position_embeddings": 2048,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
        },
    },
    "youtu_llm": _TINY_EXPANDED,
    "minicpm3": {
        **_TINY,
        "hidden_size": 128,
        "dim_model_base": 128,
        "qk_nope_head_dim": 48,
        "qk_rope_head_dim": 16,
        "scale_depth": 1.0,
        "scale_emb": 1.0,
        "max_position_embeddings": 2048,
        "rope_scaling": {
            "original_max_position_embeddings": 2048,
            "short_factor": [1.0] * 8,
            "long_factor": [1.0] * 8,
        },
    },
}


def _tiny_model(model_type):
    module = importlib.import_module(f"mlx_lm.models.{model_type}")
    config = {"model_type": model_type, **_TINY_CONFIGS[model_type]}
    mx.random.seed(0)
    model = module.Model(module.ModelArgs.from_dict(config))
    model.set_dtype(mx.float16)
    return model


@pytest.mark.parametrize(
    ("model_type", "by_hand"),
    [("deepseek_v2", 393_216), ("youtu_llm", 393_216), ("minicpm3", 393_216)],
)
def test_gate_figure_is_the_size_of_the_cache_the_model_fills(monkeypatch, model_type, by_hand):
    """Bug: any head count or width that is not the one mlx-lm's attention stores. The config
    declares 1 key-value head against 4 attention heads. By hand, 2 layers, 4 heads, 2 B, one
    256-token block, K 48 + 16 = 64 wide, V 32 wide (minicpm3: 128 hidden // 4 heads):
    2 * 4 * 96 * 2 * 256 = 393,216."""
    model = _tiny_model(model_type)
    cache = make_prompt_cache(model)
    mx.eval(model(mx.arange(8)[None], cache=cache))
    filled = sum(layer.keys.nbytes + layer.values.nbytes for layer in cache)
    assert filled == by_hand
    resident = sum(array.nbytes for _, array in tree_flatten(model.parameters()))
    _assert_gate_counts(monkeypatch, model, filled, window=8, vocab=32, resident=resident)


@pytest.mark.parametrize("model_type", _EXPANDED_TYPES)
def test_report_figures_match_the_stored_cache_with_fewer_kv_heads(monkeypatch, model_type):
    """Bug: the report's analytic figure and working set use num_key_value_heads = 1, so a right
    cost is reported as differing from the measured one, and the working set is a quarter.
    By hand: affine 4/4 g32 stores 2 * 4 * 96 * (4/8 + 4/32) = 480 B/token, and its working set
    is a fp16 copy, 2 * 4 * 96 * 2 = 1536 B/token."""
    monkeypatch.setattr(kvmod, "_max_working_set_bytes", lambda: 26_800_603_136)
    report = score_kv_config(
        _tiny_model(model_type),
        _corpus(8),
        model_id="org/tiny",
        method=AffineKVMethod(k_bits=4, v_bits=4, group_size=32),
    )
    assert report.measured_kv_bytes_per_token == 480
    assert not [w for w in report.warnings if "differs from the analytic" in w]
    assert report.working_set_bytes_per_token == 1536


def test_minicpm3_report_still_has_no_cost_and_no_working_set(monkeypatch):
    """Bug: the gate's widths reach the report and that layout is marked modelled, so MiniCPM3
    gets an analytic cost and a working set."""
    monkeypatch.setattr(kvmod, "_max_working_set_bytes", lambda: 26_800_603_136)
    report = score_kv_config(
        _tiny_model("minicpm3"),
        _corpus(8),
        model_id="org/tiny",
        method=AffineKVMethod(k_bits=4, v_bits=4, group_size=32),
    )
    assert report.working_set_bytes_per_token is None
    assert [w for w in report.warnings if "not covered by the analytic cost" in w]
    assert not [w for w in report.warnings if "differs from the analytic" in w]


# --- the window a refusal names ---------------------------------------------------------------

_MAC_32GB = 26_800_603_136  # reported working set: a 20 GiB wired cap, so a 14 GiB logits budget
_LLAMA_1B = {**_LLAMA_GQA, "vocab_size": 128_256}
# Wide enough for the cache terms to decide: 40 * 40 * 256 = 409,600 K and V elements a token.
_MANY_HEADS = {
    "model_type": "llama",
    "num_hidden_layers": 40,
    "hidden_size": 5120,
    "num_attention_heads": 40,
    "num_key_value_heads": 40,
    "vocab_size": 32_000,
}
_STOCK = StockKVMethod(bits=4, group_size=64)


class _TurboQuantSized(_StoresNothing):
    """TurboQuant's own byte figures, whose buffers grow in blocks of 256, without its port."""

    def bytes_per_token(self, **geometry):
        return TurboQuantKVMethod(bits=4).bytes_per_token(**geometry)

    def working_set_bytes(self, **geometry):
        return TurboQuantKVMethod(bits=4).working_set_bytes(**geometry)


class _Uneven(_StoresNothing):
    """Too large for any machine here, except at every hundredth window."""

    def working_set_bytes(self, *, window, **_geometry):
        return 0 if window % 100 == 0 else 10**12


class _SizedAtOneWindow(_StoresNothing):
    """Raises for every window but the one that is asked for first."""

    def working_set_bytes(self, *, window, **_geometry):
        if window != 4096:
            raise ValueError("unsupported window")
        return 10**12


def _refusal(monkeypatch, window, *, fields, resident, method=_STOCK, device=_MAC_32GB, **run):
    """The gate's refusal text for this run on a machine of that size; None when it is let past."""

    def _no_cache(_model):
        raise _PastTheGateError

    monkeypatch.setattr(mx, "device_info", lambda: {"max_recommended_working_set_size": device})
    monkeypatch.setattr(kvmod, "model_resident_bytes", lambda _model: resident)
    monkeypatch.setattr(kvmod, "make_prompt_cache", _no_cache)
    try:
        score_kv_config(_model(fields), _corpus(window), model_id="org/m", method=method, **run)
    except LogitsBudgetError as refusal:
        return str(refusal)
    except _PastTheGateError:
        return None
    raise AssertionError("the run neither met the gate nor built a cache")


@pytest.mark.parametrize(
    ("run", "longest"),
    [
        # 14 GiB = 15,032,385,536 over 10 * 128,256 * 4 = 5,130,240 a position: 2930 positions.
        pytest.param({"fields": _LLAMA_1B, "resident": 700_000_000}, 2931, id="stock"),
        # Room 14,653,119,488. A position's logits are 1,280,000; a token stores 217,600; each
        # padded token holds 819,200 of fp16 cache and 1,638,400 of buffers. At 3840 padded the
        # rest allows 3483 tokens, too few to need that block; at 3584 it allows the whole block.
        pytest.param(
            {"fields": _MANY_HEADS, "resident": 10 * 10**9, "method": _TurboQuantSized()},
            3584,
            id="turboquant-sized",
        ),
        # Room 12,653,119,488. Stock and its control store 230,400 a token each, the control's
        # fetched copy holds 819,200 a token and the reference cache 819,200 a padded token. At
        # 3840 padded: (12,653,119,488 - 3,145,728,000 + 1,280,000) / 2,560,000 = 3714.3.
        pytest.param(
            {"fields": _MANY_HEADS, "resident": 12 * 10**9, "control": True}, 3714, id="control"
        ),
        # The same room, two fp16 caches, no control. At 4096 padded:
        # (12,653,119,488 - 6,710,886,400 + 1,280,000) / 1,510,400 = 3935.1.
        pytest.param(
            {"fields": _MANY_HEADS, "resident": 12 * 10**9, "quantize_start": 3933},
            3935,
            id="deployment",
        ),
        # The logits alone allow 2931; the method allows only every hundredth window.
        pytest.param(
            {"fields": _LLAMA_1B, "resident": 700_000_000, "method": _Uneven()}, 2900, id="uneven"
        ),
    ],
)
def test_refusal_names_the_longest_window_the_gate_accepts(monkeypatch, run, longest):
    """Bug: the named length is scaled from the refused one or found by halving, so the cache
    blocks of 256 or a method's uneven bytes make it one the gate refuses, or one too short."""
    message = _refusal(monkeypatch, 4096, **run)
    assert f"The longest --chunk-length that fits is {longest}" in message
    assert "halv" not in message
    assert _refusal(monkeypatch, longest, **run) is None
    assert _refusal(monkeypatch, longest + 1, **run) is not None


def test_refusal_text_on_a_32_gb_machine(monkeypatch):
    """Bug: the text tells the user to halve the length instead of naming one that runs."""
    assert _refusal(monkeypatch, 4096, fields=_LLAMA_1B, resident=700_000_000) == (
        "chunk_length=4096 at vocab_size=128256: paired fp32 logits peak ≈ 19.6 GiB per chunk, "
        "above the 14.0 GiB pre-flight budget (70% of the 20 GiB installed wired cap). "
        "The longest --chunk-length that fits is 2931; see docs/measurement-principles.md."
    )


def test_refusal_text_on_a_small_machine(monkeypatch):
    """Bug: the default length is refused on a small Mac and nothing says which one runs. A 5.3
    GiB working set gives a 3 GiB wired cap: 2,254,857,830 // 5,130,240 = 439 positions."""
    small = int(5.3 * 1024**3)
    run = {"fields": _LLAMA_1B, "resident": 700_000_000, "device": small}
    assert _refusal(monkeypatch, 512, **run) == (
        "chunk_length=512 at vocab_size=128256: paired fp32 logits peak ≈ 2.4 GiB per chunk, "
        "above the 2.1 GiB pre-flight budget (70% of the 3 GiB installed wired cap). "
        "The longest --chunk-length that fits is 440; see docs/measurement-principles.md."
    )
    assert _refusal(monkeypatch, 440, **run) is None


def test_refusal_never_names_more_than_the_command_takes(monkeypatch):
    """Bug: the search has no ceiling. 32,000 of vocabulary would allow 11,744 tokens."""
    message = _refusal(monkeypatch, 20_000, fields={"vocab_size": 32_000}, resident=0)
    assert "The longest --chunk-length that fits is 4096;" in message


@pytest.mark.parametrize(
    "run",
    [
        # 1 MB of room; two tokens need one position of 5,130,240 bytes.
        pytest.param({"fields": _LLAMA_1B, "resident": 24_652_119_488}, id="no-room"),
        # The gate would take 3935, but a prefix of 3934 needs at least 3936.
        pytest.param(
            {"fields": _MANY_HEADS, "resident": 12 * 10**9, "quantize_start": 3934},
            id="shorter-than-the-prefix",
        ),
        pytest.param(
            {"fields": _LLAMA_1B, "resident": 0, "method": _SizedAtOneWindow()},
            id="method-that-cannot-size-other-windows",
        ),
    ],
)
def test_refusal_says_when_no_window_fits(monkeypatch, run):
    """Bug: a length the command refuses is named (0, 1, or one inside the prefix), or a method's
    own error replaces the refusal."""
    message = _refusal(monkeypatch, 4096, **run)
    assert "). No --chunk-length fits this run on this machine; see docs/" in message


def test_refusal_names_the_longer_window_without_control(monkeypatch):
    """Bug: the --control hint is lost or has no length. Without the control's bytes 4096 tokens
    need 9,540,761,600 of the 12,653,119,488 there are."""
    run = {"fields": _MANY_HEADS, "resident": 12 * 10**9}
    message = _refusal(monkeypatch, 4096, control=True, **run)
    assert "that fits is 3714, or 4096 if you drop --control; see docs/" in message
    assert _refusal(monkeypatch, 4096, control=False, **run) is None


def test_both_named_windows_are_the_longest_for_their_run(monkeypatch):
    """Bug: the second length is not one the run without --control accepts. The control stores
    9,216 bytes a token and fetches 32,768: (15,032,385,536 + 5,130,240) / 5,172,224 = 2907.4."""
    run = {"fields": _LLAMA_1B, "resident": 700_000_000}
    message = _refusal(monkeypatch, 4096, control=True, **run)
    assert "that fits is 2907, or 2931 if you drop --control; see docs/" in message
    assert _refusal(monkeypatch, 2907, control=True, **run) is None
    assert _refusal(monkeypatch, 2908, control=True, **run) is not None
    assert _refusal(monkeypatch, 2931, control=False, **run) is None
    assert _refusal(monkeypatch, 2932, control=False, **run) is not None


def test_refusal_names_no_window_when_only_dropping_control_helps(monkeypatch):
    """Bug: the text claims that nothing helps. Two tokens need 211,456,000 bytes: 209,715,200 for
    a block of reference cache, 460,800 stored, 1,280,000 of logits. The control adds 2,099,200,
    and there are 212,000,000."""
    run = {"fields": _MANY_HEADS, "resident": 24_441_119_488}
    message = _refusal(monkeypatch, 512, control=True, **run)
    assert "No --chunk-length fits this run on this machine unless you drop --control;" in message
    assert _refusal(monkeypatch, 2, control=False, **run) is None


def test_refusal_is_silent_on_control_when_dropping_it_does_not_help(monkeypatch):
    """Bug: the hint is given for every --control run. 1 MB of room is too little either way."""
    run = {"fields": _LLAMA_1B, "resident": 24_652_119_488}
    message = _refusal(monkeypatch, 4096, control=True, **run)
    assert "No --chunk-length fits" in message
    assert "--control" not in message


def test_unknown_vocabulary_refusal_asks_for_a_shorter_prefix(monkeypatch):
    """Bug: 512 or smaller is advised for a prefix of 600, which needs at least 602 tokens."""
    message = _refusal(monkeypatch, 1024, fields={}, resident=0, quantize_start=600)
    assert message == (
        "chunk_length=1024: vocab_size is not derivable for this architecture, so a window above "
        "512 cannot be gated, and this --quantize-start needs at least 602 tokens. No window it "
        "allows can be checked: a smaller --quantize-start is needed (510 or less)."
    )


def test_unknown_vocabulary_refusal_names_512_while_the_prefix_allows_it(monkeypatch):
    """Bug: the line is off by one. A prefix of 510 runs at 512 tokens, one of 511 does not."""
    run = {"fields": {}, "resident": 0}
    assert _refusal(monkeypatch, 1024, quantize_start=510, **run) == (
        "chunk_length=1024: vocab_size is not derivable for this architecture, so a window above "
        "512 cannot be gated; use --chunk-length 512 or smaller."
    )
    assert _refusal(monkeypatch, 512, quantize_start=510, **run) is None
    message = _refusal(monkeypatch, 1024, quantize_start=511, **run)
    assert "--chunk-length" not in message
    assert "needs at least 513 tokens" in message
