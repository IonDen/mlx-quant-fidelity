"""The KV head count behind the ``compare kv`` cost and the ``--sweep`` geometry.

mlx-lm's deepseek_v2 and youtu_llm split their cache over ``num_attention_heads`` and never read
``num_key_value_heads``, so a config that declares fewer key-value heads must not lower the cost.
"""

import importlib
import types

import mlx.core as mx
import pytest

from mlx_quant_fidelity.corpora.provenance import Corpus, CorpusProvenance
from mlx_quant_fidelity.probes import kv as kvmod
from mlx_quant_fidelity.probes._preload import PreloadResult
from mlx_quant_fidelity.probes.kv_methods import AffineKVMethod, StockKVMethod
from mlx_quant_fidelity.runners import compare as cmp

_EXPANDED_TYPES = ["deepseek_v2", "youtu_llm"]
# DeepSeek-V2-Lite's geometry with 4 key-value heads declared instead of 16.
_EXPANDED = {
    "num_hidden_layers": 27,
    "hidden_size": 2048,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,
    "kv_lora_rank": 512,
}
_MINICPM3 = {
    "model_type": "minicpm3",
    "num_hidden_layers": 62,
    "hidden_size": 2560,
    "num_attention_heads": 40,
    "num_key_value_heads": 20,
    "qk_nope_head_dim": 64,
    "qk_rope_head_dim": 32,
    "kv_lora_rank": 256,
}
_LLAMA_GQA = {
    "model_type": "llama",
    "num_hidden_layers": 16,
    "hidden_size": 2048,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
}


def _loaded(config):
    """A loaded model as far as ``_kv_dims`` looks: its args, and layers for mlx-lm to count."""
    return types.SimpleNamespace(
        args=types.SimpleNamespace(**config), layers=[None] * config["num_hidden_layers"]
    )


@pytest.mark.parametrize("model_type", _EXPANDED_TYPES)
def test_config_geometry_counts_attention_heads(model_type):
    """Bug: --sweep sizes its grid and byte budget on num_key_value_heads = 4."""
    config = {"model_type": model_type, **_EXPANDED}
    assert cmp.kv_geometry_from_config(config) == (27, 16, 192)


@pytest.mark.parametrize("model_type", _EXPANDED_TYPES)
def test_loaded_geometry_counts_attention_heads(model_type):
    """Bug: the ranking cost of a loaded model is taken at num_key_value_heads = 4."""
    assert cmp._kv_dims(_loaded({"model_type": model_type, **_EXPANDED})) == (27, 16, 192)


@pytest.mark.parametrize("model_type", _EXPANDED_TYPES)
@pytest.mark.parametrize("unknown", [None, 0])
def test_geometry_without_attention_heads_keeps_the_kv_heads(model_type, unknown):
    """Bug: an unknown num_attention_heads makes the head count None, so the cost is lost."""
    config = {"model_type": model_type, **_EXPANDED, "num_attention_heads": unknown}
    assert cmp.kv_geometry_from_config(config) == (27, 4, 192)
    assert cmp._kv_dims(_loaded(config)) == (27, 4, 192)


def test_minicpm3_geometry_does_not_change():
    """Bug: the memory gate's MiniCPM3 layout leaks into the cost geometry (96 wide, 40 heads)."""
    assert cmp.kv_geometry_from_config(_MINICPM3) == (62, 20, None)
    assert cmp._kv_dims(_loaded(_MINICPM3)) == (62, 20, 64)


def test_grouped_query_llama_geometry_does_not_change():
    """Bug: every model is counted at num_attention_heads, 4x the cost here."""
    assert cmp.kv_geometry_from_config(_LLAMA_GQA) == (16, 8, 64)
    assert cmp._kv_dims(_loaded(_LLAMA_GQA)) == (16, 8, 64)


_TINY = {
    "num_hidden_layers": 2,
    "hidden_size": 32,
    "num_attention_heads": 4,
    "num_key_value_heads": 1,
    "qk_nope_head_dim": 48,
    "qk_rope_head_dim": 16,
    "v_head_dim": 32,
    "q_lora_rank": 16,
    "kv_lora_rank": 16,
    "intermediate_size": 32,
    "vocab_size": 32,
}
_YARN = {
    "factor": 1.0,
    "original_max_position_embeddings": 2048,
    "beta_fast": 32,
    "beta_slow": 1,
    "mscale": 1.0,
    "mscale_all_dim": 1.0,
}


@pytest.mark.parametrize(
    ("model_type", "extra"), [("deepseek_v2", {"rope_scaling": _YARN}), ("youtu_llm", {})]
)
def test_compare_ranks_on_the_bytes_the_cache_stores(monkeypatch, tmp_path, model_type, extra):
    """Bug: compare costs a row at num_key_value_heads = 1, a quarter of what the cache stores.
    mlx-lm's own model runs here at random initial weights; only the load, the device limits and
    the corpus are replaced. By hand, 2 layers, 4 heads, K 48 + 16 = 64 and V 32 wide: 4:32 is
    768 * (4/8 + 4/32) = 480 B/token and affine 8/4 g32 is 512 * 1.125 + 256 * 0.625 = 736."""
    module = importlib.import_module(f"mlx_lm.models.{model_type}")
    mx.random.seed(0)
    model = module.Model(
        module.ModelArgs.from_dict({"model_type": model_type, **_TINY, **extra}),
    )
    model.set_dtype(mx.float16)
    corpus = Corpus(
        chunks=(mx.arange(8),),
        provenance=CorpusProvenance("x", "test", "org/m", 8, 8, "none", "drop", "raw", 8),
    )
    monkeypatch.setattr(kvmod, "_max_working_set_bytes", lambda: 26_800_603_136)
    monkeypatch.setattr(cmp, "install_memory_caps", lambda: (0, 0))
    monkeypatch.setattr(
        cmp, "preload_check", lambda model, revision, *, allow_custom_code: PreloadResult({}, None)
    )
    monkeypatch.setattr(cmp, "_load_model", lambda model_id, revision, **_: (model, object()))
    monkeypatch.setattr(
        cmp, "_load_corpus_for_kv", lambda tok, model_id, max_chunks, *, chunk_length: corpus
    )
    report = cmp.compare_kv_fidelity(
        "org/tiny",
        [StockKVMethod(bits=4, group_size=32), AffineKVMethod(k_bits=8, v_bits=4, group_size=32)],
        artifacts_dir=tmp_path,
    )
    costs = [(r.status, r.message, r.point and r.point.cost_bytes) for r in report.results]
    assert costs == [("ok", None, 480), ("ok", None, 736)]
