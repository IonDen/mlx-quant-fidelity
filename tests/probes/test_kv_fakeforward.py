"""Offline fake-forward tests for the KV-quant probe (no real model load)."""

import dataclasses
import decimal
import json
import math

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import KVCache
from tests.factories import make_fid_report
from tests.probes.fake_kv_method import (
    FakeControlCache,
    FakeFullCache,
    FakeKVMethod,
    FakeMethodModel,
)
from tests.probes.fake_turboquant import install_fake_port

from mlx_quant_fidelity.corpora.provenance import Corpus, CorpusProvenance, scored_provenance
from mlx_quant_fidelity.costs import KVLayout
from mlx_quant_fidelity.errors import (
    CacheNotQuantizableError,
    CompareConfigError,
    CorpusError,
    ExactZeroError,
)
from mlx_quant_fidelity.probes import kv as kvmod
from mlx_quant_fidelity.probes._preload import PreloadResult
from mlx_quant_fidelity.probes.kv import (
    MAX_CHUNK_LENGTH,
    _aggregate_chunks,
    _check_exact_zero,
    _kv_head_dim,
    _score_chunk,
    measure_kv_fidelity,
    packed_width_mismatch,
    score_kv_config,
)
from mlx_quant_fidelity.probes.kv_methods import (
    AffineKVMethod,
    StockKVMethod,
    TurboQuantKVMethod,
    TurboQuantVOnlyKVMethod,
)
from mlx_quant_fidelity.report import render_json
from mlx_quant_fidelity.runners import compare as cmp
from mlx_quant_fidelity.runners._identity import kv_run_identity


@pytest.fixture(autouse=True)
def _pinned_device(monkeypatch):
    """Hermetic device: the gate tests below assume the 32 GB M1 Max working set, not whatever
    the host (or a small CI runner) reports. Tests that exercise the gate override it."""
    monkeypatch.setattr(kvmod, "_max_working_set_bytes", lambda: 26_800_603_136)


# ---------------------------------------------------------------------------
# regression: pure helpers — capability gate, exact-zero guard, aggregation
# ---------------------------------------------------------------------------


def test_exact_zero_guard_raises_on_identical():
    # (a) identical => guard RAISES, never a silent pass
    with pytest.raises(ExactZeroError):
        _check_exact_zero(kl_mean=0.0, flip_rate=0.0, context="quantization did not engage")


def test_exact_zero_guard_silent_when_nonzero():
    _check_exact_zero(kl_mean=0.3, flip_rate=0.1, context="quantization did not engage")  # no raise


def test_two_chunk_aggregation_combines_both():
    # (c) >=2 chunks => aggregate over ALL positions, not last-chunk-only
    kls = [mx.array([0.0, 0.0]), mx.array([2.0, 2.0])]
    flips = [mx.array([False, False]), mx.array([True, True])]
    ref_nlls = [mx.array([1.0, 1.0]), mx.array([1.0, 1.0])]
    quant_nlls = [mx.array([1.0, 1.0]), mx.array([2.0, 2.0])]
    agg = _aggregate_chunks(kls, flips, ref_nlls, quant_nlls)
    assert agg.kl.mean == 1.0  # (0+0+2+2)/4, not 2.0 (last chunk only)
    assert agg.flip_rate == 0.5
    assert agg.n_positions == 4
    # perplexity must pool ALL positions, not last-chunk-only (catches a broken aggregator)
    assert math.isclose(agg.perplexity_ref, math.exp(1.0), abs_tol=1e-4)  # all ref nll = 1.0
    assert math.isclose(agg.perplexity_quant, math.exp(1.5), abs_tol=1e-4)  # quant nll mean = 1.5


# ---------------------------------------------------------------------------
# regression: _score_chunk — teacher-forced loop, reduce/eval, KLD detection
# ---------------------------------------------------------------------------


class _FakeModel:
    """Returns fixed logits; the 'quantized' cache flag perturbs them deterministically."""

    def __call__(self, ids, cache):
        base = mx.zeros((1, ids.shape[1], 3))
        # standard cache -> peak on token 0; quantized cache (has .bits) -> peak on token 1
        bump = 1 if getattr(cache[0], "bits", None) is not None else 0
        onehot = mx.zeros((1, ids.shape[1], 3))
        onehot[:, :, bump] = 5.0
        return base + onehot


def test_score_chunk_detects_quantized_divergence():
    model = _FakeModel()
    ids = mx.array([0, 1, 2])  # vocab=3; targets become [1, 2] — in-vocab
    ref_cache = [type("C", (), {"bits": None})()]
    quant_cache = [type("C", (), {"bits": 4})()]
    kl, flips, ref_nll, quant_nll = _score_chunk(model, ids, ref_cache, quant_cache)
    mx.eval(kl, flips, ref_nll, quant_nll)
    assert kl.shape == (2,)  # L-1 teacher-forced positions (ids has 3, scores 2)
    # ref peak [5,0,0] vs quant peak [0,5,0] -> per-position KL(ref||quant) = 4.90 nats (hand-computed)
    assert math.isclose(float(kl.mean()), 4.90, abs_tol=0.02)
    assert int(flips.astype(mx.int32).sum()) == ids.shape[0] - 1  # every (L-1) position flipped
    # NLL: ref logits [5,0,0] at targets [1,2] -> NLL = 5.0134 each
    # quant logits [0,5,0] at target 1 -> NLL = 0.0134 (peak ON target); at target 2 -> 5.0134
    assert math.isclose(float(ref_nll.mean()), 5.0134, abs_tol=0.01)
    assert float(quant_nll[0]) < float(ref_nll[0])  # quant peak is ON target 1 -> much lower NLL


def test_score_chunk_identical_paths_is_exactly_zero():
    # full-vs-full through _score_chunk: identical logits on both paths reduce to EXACTLY 0
    # (KL(P||P)=0 for cache-agnostic identical outputs). _FakeKVModel ignores the cache, so the ref
    # and quant paths are identical. Paired with test_score_chunk_detects_quantized_divergence this
    # pins both ends of _score_chunk (the weight probe has the analogous identical-is-zero test).
    model = _FakeKVModel(peak=1)
    ids = mx.array([0, 1, 2])
    ref_cache = [type("C", (), {"bits": None})()]
    quant_cache = [type("C", (), {"bits": 4})()]
    kl, flips, ref_nll, quant_nll = _score_chunk(model, ids, ref_cache, quant_cache)
    mx.eval(kl, flips, ref_nll, quant_nll)
    assert float(kl.mean()) == 0.0
    assert int(flips.astype(mx.int32).sum()) == 0


# ---------------------------------------------------------------------------
# regression: memory cap is installed BEFORE the model load (safety ordering)
# ---------------------------------------------------------------------------


def test_measure_installs_caps_before_model_load(monkeypatch):
    # Patch the cap installer and mlx_lm.load to record order; bail at load so no model
    # is fetched. A regression that drops or reorders the cap install goes red here.
    import mlx_lm

    from mlx_quant_fidelity.probes import kv as kv_mod

    calls: list[str] = []

    class _LoadStopError(Exception):
        pass

    monkeypatch.setattr(kv_mod, "install_memory_caps", lambda: calls.append("caps") or (0, 0))
    monkeypatch.setattr(
        kv_mod, "preload_check", lambda m, r, *, allow_custom_code: PreloadResult({}, None)
    )

    def _fake_load(*_a, **_k):
        calls.append("load")
        raise _LoadStopError

    monkeypatch.setattr(mlx_lm, "load", _fake_load)

    with pytest.raises(_LoadStopError):
        measure_kv_fidelity("any-model", quantize_start=0)
    assert calls == ["caps", "load"]  # caps installed BEFORE the model load


# ---------------------------------------------------------------------------
# regression: empty-corpus / bad max_chunks raise a clean CorpusError before load
# ---------------------------------------------------------------------------


def test_max_chunks_zero_raises_clean_error():
    with pytest.raises(CorpusError, match="max_chunks"):
        measure_kv_fidelity("any-model", max_chunks=0)


def test_max_chunks_negative_raises_clean_error():
    with pytest.raises(CorpusError, match="max_chunks"):
        measure_kv_fidelity("any-model", max_chunks=-1)


def test_empty_corpus_raises_clean_error():
    from mlx_quant_fidelity.corpora.provenance import Corpus, CorpusProvenance

    empty = Corpus(
        chunks=(),
        provenance=CorpusProvenance("x", "test", "t", 512, 512, "none", "drop", "raw", 0),
    )
    with pytest.raises(CorpusError, match="no chunks"):
        measure_kv_fidelity("any-model", corpus=empty)


# ---------------------------------------------------------------------------
# regression: head_dim gate — group-size divisibility check before scoring
# ---------------------------------------------------------------------------


class _Args:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _ModelWithArgs:
    def __init__(self, args):
        self.args = args


def test_kv_head_dim_prefers_explicit_then_derives():
    assert _kv_head_dim(_ModelWithArgs(_Args(head_dim=48))) == 48
    assert _kv_head_dim(_ModelWithArgs(_Args(hidden_size=4096, num_attention_heads=32))) == 128
    assert _kv_head_dim(_ModelWithArgs(_Args(head_dim=None))) is None  # nothing derivable


def test_measure_kv_rejects_incompatible_group_size_before_scoring(monkeypatch):
    """An incompatible kv_group_size raises CacheNotQuantizableError after load but BEFORE
    make_prompt_cache / any scoring (monkeypatched load + make_prompt_cache record order).

    The patch targets ``kv_mod.make_prompt_cache`` — the name that ``score_kv_config``
    actually uses — because kv.py binds the name locally via ``from mlx_lm.models.cache import
    make_prompt_cache``.  Patching ``mlx_lm.models.cache.make_prompt_cache`` would be
    disconnected and leave the assertion vacuously true.
    """
    import mlx_lm

    from mlx_quant_fidelity.corpora.provenance import Corpus, CorpusProvenance
    from mlx_quant_fidelity.probes import kv as kv_mod

    monkeypatch.setattr(kv_mod, "install_memory_caps", lambda: (0, 0))
    monkeypatch.setattr(
        kv_mod, "preload_check", lambda m, r, *, allow_custom_code: PreloadResult({}, None)
    )
    stub = _ModelWithArgs(_Args(head_dim=48, model_type="llama"))
    monkeypatch.setattr(mlx_lm, "load", lambda *a, **k: (stub, object()))
    cache_calls: list[str] = []
    monkeypatch.setattr(
        kv_mod, "make_prompt_cache", lambda *a, **k: cache_calls.append("cache") or []
    )
    corpus = Corpus(
        chunks=(mx.array([0, 1, 2, 3]),),
        provenance=CorpusProvenance("x", "test", "t", 4, 4, "none", "drop", "raw", 4),
    )
    with pytest.raises(CacheNotQuantizableError, match="head_dim=48"):
        measure_kv_fidelity("any-model", kv_bits=4, kv_group_size=64, corpus=corpus)
    assert cache_calls == []  # gate fired BEFORE make_prompt_cache / scoring


def test_kv_head_dim_zero_falls_back_to_derived():
    # head_dim=0 is falsy -> falls back to hidden//heads (documented "truthy" contract)
    assert (
        _kv_head_dim(_ModelWithArgs(_Args(head_dim=0, hidden_size=4096, num_attention_heads=32)))
        == 128
    )


# ---------------------------------------------------------------------------
# regression: score_kv_config — extracted helper operating on an already-loaded model
# ---------------------------------------------------------------------------


class _FakeKVModel:
    """Forward that ignores the cache and returns a fixed peak per position (peak index `peak`).

    Returns a raw tensor [1, L, vocab] (matching real mlx-lm model behaviour): _score_chunk
    indexes [0] on the tensor to squeeze the batch dim to [L, vocab].
    """

    def __init__(self, peak):
        self._peak = peak
        self.args = type("A", (), {"model_type": "llama"})()

    def __call__(self, inp, cache=None):  # inp [1, L]; returns [1, L, 3]
        length = inp.shape[1]
        out = mx.zeros((1, length, 3))
        out[:, :, self._peak] = 5.0
        return out


class _FakeDivergentModel:
    """Mirrors _FakeModel's cache-bump logic with proper args for score_kv_config.

    Returns peak on token 0 for ref cache (no .bits) and peak on token 1 for quant cache
    (has .bits), producing divergent logits so KLD > 0 and _check_exact_zero runs live.
    head_dim=64, kv_group_size default 64: 64 % 64 == 0 so no head_dim warning fires.

    vocab_size=4 (not 3): _kv_corpus's default chunk_len=4 yields targets up to 3, and
    mx.take_along_axis on an out-of-range target index is an undefined-behavior memory read
    (proven via test_sugar_kwargs_and_explicit_stock_method_agree, which compares two runs'
    NLL-derived perplexity bit-for-bit and flaked across process runs at vocab_size=3 — KL and
    flip did not flake, since neither metric gathers at the target index). 4 classes keeps every
    target from _kv_corpus(_, 4) in range; no test in this file pins an exact KL/perplexity
    number against this model, so the small shift from the extra always-zero class is harmless.
    """

    def __init__(self, head_dim=64):
        self.args = type(
            "A",
            (),
            {
                "model_type": "llama",
                "head_dim": head_dim,
                "hidden_size": None,
                "num_attention_heads": None,
                "vocab_size": 4,
            },
        )()

    def __call__(self, inp, cache=None):  # inp [1, L]; returns [1, L, 4]
        bump = 1 if (cache is not None and getattr(cache[0], "bits", None) is not None) else 0
        out = mx.zeros((1, inp.shape[1], 4))
        out[:, :, bump] = 5.0
        return out


class _FakeLayerCache:
    def to_quantized(self, group_size, bits):  # present + non-raising -> quantizable
        return self


class _FakeQuantCache:
    """A quantized cache: has .bits so _FakeDivergentModel returns quant (peak-1) logits."""

    bits = 4
    state = property(lambda self: ())

    def to_quantized(self, group_size, bits):
        return self


def _kv_corpus(n_chunks, chunk_len=4, prov_chunk_len=None):
    chunks = tuple(mx.arange(chunk_len) % 3 for _ in range(n_chunks))
    declared_len = chunk_len if prov_chunk_len is None else prov_chunk_len
    prov = CorpusProvenance(
        "x",
        "test",
        "org/m",
        declared_len,
        declared_len,
        "none",
        "drop",
        "raw",
        chunk_len * n_chunks,
    )
    return Corpus(chunks=chunks, provenance=prov)


def _patch_kv_caches_divergent(monkeypatch, n_layers=2):
    from mlx_quant_fidelity.probes import kv_methods

    monkeypatch.setattr(
        kvmod,
        "make_prompt_cache",
        lambda model: [_FakeLayerCache() for _ in range(n_layers)],
        raising=False,
    )
    monkeypatch.setattr(
        kv_methods.StockKVMethod,
        "make_cache",
        lambda self, *, n_layers: [_FakeQuantCache() for _ in range(n_layers)],
    )


def test_score_kv_config_offline_reaches_loop(monkeypatch):
    """score_kv_config runs the full chunk loop and produces divergent, non-zero KLD.

    Uses _FakeDivergentModel (head_dim=64, model_type=llama) so:
    - _kv_head_dim returns 64; 64 % 64 == 0 → NO head_dim warning (warnings == ())
    - ref cache has no .bits → peak on token 0; quant cache has .bits=4 → peak on token 1
    - KLD > 0 → _check_exact_zero runs live (not silenced)

    A constant-zero _score_chunk would leave kl.mean == 0 and trigger ExactZeroError (red).
    Stubbing _score_chunk to zeros would also go red.  Dropping the max_chunks slice would
    change n_chunks (red for test_score_kv_config_caps_provided_corpus).
    """
    _patch_kv_caches_divergent(monkeypatch)
    report = score_kv_config(_FakeDivergentModel(), _kv_corpus(2), model_id="org/m")
    assert report.n_chunks == 2
    assert report.n_positions == 6  # 2 chunks x (4-1) teacher-forced positions
    assert report.cache_supported is True
    assert report.kl.mean > 0  # divergent caches → KLD must be non-zero
    assert report.warnings == ()  # head_dim=64 divides group_size=64 → no warning
    assert report.quantize_mode == "stress"  # mutation guard: unconditional "deployment" goes RED


def test_score_kv_config_caps_provided_corpus(monkeypatch):
    """max_chunks caps a caller-provided corpus.

    Uses the same divergent model so _check_exact_zero is not silenced and a broken
    max_chunks slice (e.g. dropped corpus.chunks[:max_chunks]) would change n_chunks (red).
    """
    _patch_kv_caches_divergent(monkeypatch)
    report = score_kv_config(_FakeDivergentModel(), _kv_corpus(5), model_id="org/m", max_chunks=2)
    assert report.n_chunks == 2
    assert report.n_positions == 6


class _FakeSlidingCache:
    """A sliding-window-like layer: to_quantized raises NYI, so partial coverage skips it."""

    state = property(lambda self: ())

    def to_quantized(self, group_size, bits):
        raise NotImplementedError("RotatingKVCache Quantization NYI")


class _FakeQuantizableLayerCache:
    """Full-attention layer: to_quantized returns a _FakeQuantCache (has .bits) so the fake model
    treats it as the quantized path in the partial run."""

    state = property(lambda self: ())

    def to_quantized(self, group_size, bits):
        return _FakeQuantCache()


def _patch_kv_caches_partial(monkeypatch):
    monkeypatch.setattr(
        kvmod,
        "make_prompt_cache",
        lambda model: [_FakeQuantizableLayerCache(), _FakeSlidingCache()],
        raising=False,
    )


def test_score_kv_config_partial_coverage_reports_and_measures(monkeypatch):
    # A hybrid model (1 quantizable layer + 1 sliding) must (a) NOT refuse, (b) report kv_partial
    # with the right counts + skipped types, (c) carry the hypothetical-partial note, (d) produce
    # non-zero drift, and (e) route through make_partial_cache — NEVER make_cache, which would
    # uniformly quantize every layer including the sliding one. The make_cache spy is the wiring
    # guard: it stays [] here and goes red the instant the loop falls back to make_cache.
    _patch_kv_caches_partial(monkeypatch)
    make_cache_calls: list[int] = []
    partial_calls: list[tuple[int, ...]] = []
    real_make = StockKVMethod.make_cache
    real_partial = StockKVMethod.make_partial_cache

    def _spy_make_cache(self, *, n_layers):
        make_cache_calls.append(n_layers)
        return real_make(self, n_layers=n_layers)

    def _spy_partial(self, fp_cache, coverage):
        partial_calls.append(coverage.quantized_indices)
        return real_partial(self, fp_cache, coverage)

    monkeypatch.setattr(StockKVMethod, "make_cache", _spy_make_cache)
    monkeypatch.setattr(StockKVMethod, "make_partial_cache", _spy_partial)

    report = score_kv_config(_FakeDivergentModel(), _kv_corpus(2), model_id="org/m")

    assert make_cache_calls == []  # a hybrid never builds a uniform all-quantized cache
    assert partial_calls  # make_partial_cache was actually invoked (smoke + each chunk)
    assert all(
        idx == (0,) for idx in partial_calls
    )  # only layer 0 is quantized, never the sliding one
    assert report.kv_partial is True
    assert report.kv_layers_total == 2
    assert report.kv_layers_quantized == 1
    assert report.kv_layers_skipped == {"_FakeSlidingCache": 1}
    assert report.kl.mean > 0  # the quantizable layer engaged
    assert any("hypothetical partial" in w for w in report.warnings)


def test_score_kv_config_partial_smoke_rejects_a_forward_that_cannot_run_the_mixed_cache(
    monkeypatch,
):
    # The fail-fast smoke: if the model's forward cannot consume a mixed quantized/full-precision
    # cache, score_kv_config must raise a package-rooted CacheNotQuantizableError up front, not
    # crash mid chunk-loop. RED if the smoke forward is removed. The forward breaks only on a
    # MIXED cache: it runs on the all-full-precision cache, which the smoke re-runs to confirm
    # the failure is the cache's and not the model's.
    _patch_kv_caches_partial(monkeypatch)

    class _ForwardBreaksOnMixedCache(_FakeDivergentModel):
        def __call__(self, inp, cache=None):
            quantized = [getattr(c, "bits", None) is not None for c in cache or ()]
            if any(quantized) and not all(quantized):
                raise RuntimeError("this attention layer requires a plain KVCache")
            return super().__call__(inp, cache=cache)

    with pytest.raises(CacheNotQuantizableError, match="mixed quantized/full-precision"):
        score_kv_config(_ForwardBreaksOnMixedCache(), _kv_corpus(2), model_id="org/m")


def test_score_kv_config_partial_refuses_control_pointing_at_kv_command(monkeypatch):
    # compare kv forces control=True for stock; a partial model must refuse with a message that
    # points at the `kv` command, NOT a dead-end "run without --control" (compare kv exposes no
    # such flag). RED if the refusal message regresses to blaming --control.
    _patch_kv_caches_partial(monkeypatch)
    with pytest.raises(CacheNotQuantizableError) as excinfo:
        score_kv_config(
            _FakeDivergentModel(),
            _kv_corpus(2),
            model_id="org/m",
            method=StockKVMethod(bits=4, group_size=64),
            control=True,
        )
    msg = str(excinfo.value)
    assert "`kv`" in msg  # points at the kv command
    assert "run without --control" not in msg  # no dead-end hint


def test_score_kv_config_partial_refused_in_deployment_mode(monkeypatch):
    # RED until the stress-only guard exists: deployment mode would reach convert_prefix and
    # crash on the sliding layer, so a partial model must be refused up front (MVP is stress-only).
    _patch_kv_caches_partial(monkeypatch)
    with pytest.raises(CacheNotQuantizableError, match="stress mode"):
        score_kv_config(_FakeDivergentModel(), _kv_corpus(2), model_id="org/m", quantize_start=1)


# ---------------------------------------------------------------------------
# cache smoke: a model whose attention cannot run on the chosen cache is refused up front
# ---------------------------------------------------------------------------

_MALLOC_OOM = (
    "[metal::malloc] Attempting to allocate 40000000000 bytes which is greater than the "
    "maximum allowed buffer size of 22000000000 bytes."
)

# The smoke's two forwards: a two-token prefill, then a one-token decode on the same cache.
# _kv_corpus's default chunk_len=4 makes every scored forward L=3, so these never collide.
_SMOKE_LENGTHS = (2, 1)


def _has_quantized_layer(cache):
    return cache is not None and any(getattr(c, "bits", None) is not None for c in cache)


class _TupleFetchQuantCache(_FakeQuantCache):
    """A quantized cache whose fetch hands the attention a tuple (mlx-lm's QuantizedKVCache)."""

    fetch_returns_tuple = True


class _LatentAttentionModel(_FakeDivergentModel):
    """A deepseek_v3-like forward: it calls ``.swapaxes`` on what the cache returns, so a cache
    that returns a packed tuple fails with the AttributeError measured on Moonlight."""

    def __init__(self):
        super().__init__()
        self.args.model_type = "deepseek_v3"
        self.lengths: list[int] = []

    def __call__(self, inp, cache=None):
        self.lengths.append(int(inp.shape[1]))
        if cache is not None and getattr(cache[0], "fetch_returns_tuple", False):
            raise AttributeError("'tuple' object has no attribute 'swapaxes'")
        return super().__call__(inp, cache=cache)


def _patch_stock_cache(monkeypatch, cache_cls, n_layers=2):
    _patch_kv_caches_divergent(monkeypatch, n_layers=n_layers)
    from mlx_quant_fidelity.probes import kv_methods

    monkeypatch.setattr(
        kv_methods.StockKVMethod,
        "make_cache",
        lambda self, *, n_layers: [cache_cls() for _ in range(n_layers)],
    )


def _spy_scored_chunks(monkeypatch) -> list[int]:
    scored: list[int] = []
    real = kvmod._score_chunk

    def spy(model, ids, ref_cache, quant_cache):
        scored.append(int(ids.size))
        return real(model, ids, ref_cache, quant_cache)

    monkeypatch.setattr(kvmod, "_score_chunk", spy)
    return scored


def test_cache_smoke_refuses_an_attention_that_cannot_run_the_quantized_cache(monkeypatch):
    """Bug: with no smoke forward on a uniform cache, a deepseek_v3-style model reaches the
    chunk loop and dies with a raw AttributeError instead of a package-rooted refusal."""
    _patch_stock_cache(monkeypatch, _TupleFetchQuantCache)
    scored = _spy_scored_chunks(monkeypatch)
    with pytest.raises(CacheNotQuantizableError) as excinfo:
        score_kv_config(_LatentAttentionModel(), _kv_corpus(3), model_id="org/m")
    msg = str(excinfo.value)
    assert "deepseek_v3" in msg
    assert "affine" in msg
    assert "turboquant" not in msg  # refused on exactly these models
    assert "swapaxes" in msg  # the underlying failure is kept for the user
    assert scored == []  # refused before any chunk is scored
    assert isinstance(excinfo.value.__cause__, AttributeError)


def test_cache_smoke_lets_a_model_that_runs_the_cache_proceed(monkeypatch):
    """Bug: a smoke that refuses unconditionally (or treats any cache as unrunnable) would
    turn every run of a working model into a refusal."""
    _patch_stock_cache(monkeypatch, _FakeQuantCache)
    report = score_kv_config(_LatentAttentionModel(), _kv_corpus(3), model_id="org/m")
    assert report.n_chunks == 3
    assert report.kl.mean > 0


def test_cache_smoke_runs_once_per_run_not_per_chunk(monkeypatch):
    """Bug: a smoke placed inside the chunk loop spends one extra forward per chunk."""
    _patch_stock_cache(monkeypatch, _FakeQuantCache)
    model = _LatentAttentionModel()
    score_kv_config(model, _kv_corpus(3), model_id="org/m")
    # one two-token prefill + one one-token decode for three chunks (scored forwards are L=3)
    assert model.lengths.count(2) == 1
    assert model.lengths.count(1) == 1
    assert model.lengths[:2] == [2, 1]  # and both run before the first scored forward


def test_cache_smoke_prefills_with_a_mask_then_decodes_on_the_same_cache(monkeypatch):
    """Bug: a one-token smoke only exercises deepseek_v3's absorbed decode branch (L == 1, no
    mask), while every scored chunk takes the L > 1 prefill branch with a mask; and a decode
    step on a fresh cache never runs at a non-zero offset. The smoke must prefill two tokens,
    then decode one on that same cache."""
    _patch_stock_cache(monkeypatch, _FakeQuantCache)
    seen: list[tuple[int, int]] = []

    class _Model(_LatentAttentionModel):
        def __call__(self, inp, cache=None):
            seen.append((int(inp.shape[1]), id(cache)))
            return super().__call__(inp, cache=cache)

    score_kv_config(_Model(), _kv_corpus(1), model_id="org/m")
    (prefill_len, prefill_cache), (decode_len, decode_cache) = seen[:2]
    assert (prefill_len, decode_len) == (2, 1)
    assert decode_cache == prefill_cache  # the decode continues the prefilled cache


def test_cache_smoke_releases_its_cache_before_scoring(monkeypatch):
    """Bug: dropping the `del` + mx.clear_cache() after the smoke keeps its cache alive (and the
    allocator pool full) through the whole scored run."""
    import weakref

    _patch_stock_cache(monkeypatch, _FakeQuantCache)
    events: list[str] = []
    smoke_refs: list[weakref.ref[object]] = []
    real_clear = kvmod.mx.clear_cache

    def clear_spy():
        # mx.clear_cache only returns buffers nobody references: the smoke cache must be dead
        # by the time the pool is cleared, or the clear frees nothing of it.
        freed = bool(smoke_refs) and all(r() is None for r in smoke_refs)
        events.append("clear-after-release" if freed else "clear")
        real_clear()

    class _Model(_LatentAttentionModel):
        def __call__(self, inp, cache=None):
            if int(inp.shape[1]) in _SMOKE_LENGTHS:
                smoke_refs.extend(weakref.ref(c) for c in cache)
                events.append("smoke")
            elif "first-scored" not in events:
                events.append("first-scored")
                assert smoke_refs
                assert all(r() is None for r in smoke_refs)  # smoke cache freed
            return super().__call__(inp, cache=cache)

    monkeypatch.setattr(kvmod.mx, "clear_cache", clear_spy)
    score_kv_config(_Model(), _kv_corpus(2), model_id="org/m")
    smoke_at, first_at = events.index("smoke"), events.index("first-scored")
    assert "clear-after-release" in events[smoke_at:first_at]


@pytest.mark.parametrize("path", ["uniform", "partial"])
@pytest.mark.parametrize(
    "message",
    [
        # every pass-through marker is the only marker in at least one string (metal-malloc and
        # metal-device-unable-to-load-kernel carry two each), so dropping any one marker, or the
        # lower-casing, turns at least one case red
        pytest.param(_MALLOC_OOM, id="metal-malloc"),
        # mlx 0.31.x's CPU allocator ("[malloc] Unable to allocate "): only `alloc` matches
        pytest.param("[malloc] Unable to allocate 40000000000 bytes", id="alloc-only"),
        pytest.param(
            "[METAL] Command buffer execution failed: Caused GPU Timeout Error "
            "(00000002:kIOGPUCommandBufferCallbackErrorTimeout)",
            id="command-buffer",
        ),
        pytest.param("Insufficient Memory to complete the operation", id="memory-only"),
        pytest.param(
            "[metal::Device] Unable to load kernel affine_qmm_t_float16_t_gs_64_b_4",
            id="metal-device-unable-to-load-kernel",
        ),
        pytest.param("[metal::Device] Resource limit (499000) exceeded.", id="metal-only"),
        pytest.param("Unable to build metal library from source", id="unable-to-build"),
        pytest.param("Unable to load function steel_gemm_fused", id="unable-to-load"),
    ],
)
def test_cache_smoke_never_relabels_a_memory_or_gpu_failure(monkeypatch, path, message):
    """Bug: a smoke that catches RuntimeError wholesale (or `except Exception`), or misses a
    marker, reports an out-of-memory or Metal setup failure as "this model cannot run the
    cache", hiding the real failure. The marker check comes first and short-circuits, so on the
    green path the full-precision re-run never happens. The failure hits only the quantized
    smoke cache: drop a marker and the re-run would pass, turning the failure into a refusal."""
    if path == "partial":
        _patch_kv_caches_partial(monkeypatch)
    else:
        _patch_stock_cache(monkeypatch, _FakeQuantCache)

    class _GpuFailureModel(_LatentAttentionModel):
        def __call__(self, inp, cache=None):
            if _has_quantized_layer(cache) and int(inp.shape[1]) in _SMOKE_LENGTHS:
                raise RuntimeError(message)
            return super().__call__(inp, cache=cache)

    with pytest.raises(RuntimeError) as excinfo:
        score_kv_config(_GpuFailureModel(), _kv_corpus(2), model_id="org/m")
    assert not isinstance(excinfo.value, CacheNotQuantizableError)
    assert str(excinfo.value) == message  # propagated unchanged


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(TypeError("unsupported operand type(s) for *: 'tuple'"), id="type-error"),
        pytest.param(NotImplementedError("QuantizedKVCache fetch path NYI"), id="nyi"),
    ],
)
def test_cache_smoke_refuses_the_other_mismatch_types(monkeypatch, error):
    """Bug: dropping TypeError (an op refusing a packed tuple) or RuntimeError (whose subclass
    NotImplementedError marks an unimplemented cache path) from the mismatch family lets the
    raw error escape instead of a package-rooted refusal."""
    _patch_stock_cache(monkeypatch, _FakeQuantCache)
    scored = _spy_scored_chunks(monkeypatch)

    class _Model(_LatentAttentionModel):
        def __call__(self, inp, cache=None):
            if _has_quantized_layer(cache):
                raise error
            return super().__call__(inp, cache=cache)

    with pytest.raises(CacheNotQuantizableError) as excinfo:
        score_kv_config(_Model(), _kv_corpus(2), model_id="org/m")
    assert excinfo.value.__cause__ is error
    assert type(error).__name__ in str(excinfo.value)
    assert scored == []


@pytest.mark.parametrize("path", ["uniform", "partial"])
def test_cache_smoke_reraises_the_original_when_full_precision_fails_too(monkeypatch, path):
    """Bug: a mismatch-shaped error is labelled a cache mismatch without checking the model's
    own full-precision cache; when that cache fails the same way, the model (not the cache) is
    broken and the original error must surface unchanged."""
    if path == "partial":
        _patch_kv_caches_partial(monkeypatch)
    else:
        _patch_stock_cache(monkeypatch, _FakeQuantCache)
    raised: list[AttributeError] = []
    fp_smoke_calls: list[int] = []

    class _BrokenEverywhere(_LatentAttentionModel):
        def __call__(self, inp, cache=None):
            if not _has_quantized_layer(cache):
                fp_smoke_calls.append(int(inp.shape[1]))
            exc = AttributeError("'NoneType' object has no attribute 'shape'")
            raised.append(exc)
            raise exc

    with pytest.raises(AttributeError) as excinfo:
        score_kv_config(_BrokenEverywhere(), _kv_corpus(2), model_id="org/m")
    assert not isinstance(excinfo.value, CacheNotQuantizableError)
    assert excinfo.value is raised[0]  # the quantized-cache error, not the re-run's
    assert excinfo.value.__context__ is None  # unchanged: nothing chained onto it
    assert fp_smoke_calls  # the full-precision re-run did happen


@pytest.mark.parametrize("outcome", ["refused", "propagated"])
def test_cache_smoke_releases_its_cache_when_it_fails(monkeypatch, outcome):
    """Bug: the smoke's `del` + mx.clear_cache() sit after the forward, so a refusal (or any
    error the smoke lets through) skips them and the allocator pool keeps the smoke's buffers
    while the caller (compare kv) moves on to its next config."""
    _patch_stock_cache(monkeypatch, _FakeQuantCache)
    events: list[str] = []
    real_clear = kvmod.mx.clear_cache

    def clear_spy():
        events.append("clear")
        real_clear()

    class _Model(_LatentAttentionModel):
        def __call__(self, inp, cache=None):
            if _has_quantized_layer(cache):
                events.append("smoke")
                if outcome == "refused":
                    raise AttributeError("'tuple' object has no attribute 'swapaxes'")
                raise RuntimeError(_MALLOC_OOM)
            return super().__call__(inp, cache=cache)

    monkeypatch.setattr(kvmod.mx, "clear_cache", clear_spy)
    expected = CacheNotQuantizableError if outcome == "refused" else RuntimeError
    with pytest.raises(expected):
        score_kv_config(_Model(), _kv_corpus(2), model_id="org/m")
    last_smoke = len(events) - 1 - events[::-1].index("smoke")
    assert "clear" in events[last_smoke:]


def test_cache_smoke_packed_width_crash_keeps_the_belt_message(monkeypatch):
    """Bug: a smoke run outside the method's guard lets mlx-lm's raw packed-width ValueError
    escape (or, if ValueError joined the mismatch family, relabels it with the generic
    "does not run" hint) instead of the stock belt's own message."""
    _patch_kv_caches_divergent(monkeypatch)
    scored = _spy_scored_chunks(monkeypatch)
    with pytest.raises(CacheNotQuantizableError) as excinfo:
        score_kv_config(_FakeBroadcastCrashModel(), _kv_corpus(2), model_id="fake")
    msg = str(excinfo.value)
    assert msg.startswith("kv_bits=4 crashed appending to a fresh QuantizedKVCache")
    assert "packed-width" in msg
    assert "does not run" not in msg
    assert isinstance(excinfo.value.__cause__, ValueError)
    assert scored == []  # the smoke refused it, not the first scored chunk


class _MarkerFetchFailsModel(FakeMethodModel):
    """Fails on FakeKVMethod's quantized cache (``.marker``) the way deepseek_v3 fails on a
    packed tuple; runs on the full-precision cache."""

    def __init__(self):
        super().__init__()
        self.args.model_type = "deepseek_v3"

    def __call__(self, inp, cache=None):
        if cache is not None and getattr(cache[0], "marker", False):
            raise AttributeError("'tuple' object has no attribute 'swapaxes'")
        return super().__call__(inp, cache=cache)


@pytest.mark.parametrize(
    ("method", "hinted"),
    [
        pytest.param(FakeKVMethod(stock_like=True), True, id="stock-like-gets-the-hint"),
        pytest.param(FakeKVMethod(name="turboquant"), False, id="turboquant-gets-no-hint"),
        pytest.param(FakeKVMethod(name="affine"), False, id="affine-gets-no-hint"),
    ],
)
def test_cache_smoke_hints_other_methods_only_for_the_stock_cache(monkeypatch, method, hinted):
    """Bug: the "try `affine:<k>:<v>`" advice is printed when the method that just failed is
    turboquant or affine itself. Only the stock (control-lane) cache gets it; any other method
    is told its own cache did not run."""
    _patch_kv_caches_divergent(monkeypatch)
    with pytest.raises(CacheNotQuantizableError) as excinfo:
        score_kv_config(_MarkerFetchFailsModel(), _kv_corpus(2), model_id="org/m", method=method)
    msg = str(excinfo.value)
    assert "deepseek_v3" in msg
    assert repr(method.name) in msg
    assert ("try `affine:<k>:<v>`" in msg) is hinted
    assert ("the attention did not run on this method's cache" in msg) is not hinted


def test_stock_refusal_points_at_affine_and_not_at_turboquant(monkeypatch):
    """Bug: the refusal on a cache mlx-lm's stock path cannot run sends the user to `turboquant`,
    which is refused on exactly these models."""
    _patch_kv_caches_divergent(monkeypatch)
    with pytest.raises(CacheNotQuantizableError) as excinfo:
        score_kv_config(
            _MarkerFetchFailsModel(),
            _kv_corpus(2),
            model_id="org/m",
            method=FakeKVMethod(stock_like=True),
        )
    msg = str(excinfo.value)
    assert "`affine:<k>:<v>`" in msg
    assert "turboquant" not in msg


def test_cache_smoke_never_relabels_an_unrelated_error(monkeypatch):
    """Bug: a catch-all smoke relabels a failure that has nothing to do with the cache (here an
    OSError from a lazily read shard) as a cache mismatch."""
    _patch_kv_caches_partial(monkeypatch)

    class _ShardModel(_LatentAttentionModel):
        def __call__(self, inp, cache=None):
            raise OSError("model-00002-of-00004.safetensors: unexpected end of file")

    with pytest.raises(OSError, match="unexpected end of file"):
        score_kv_config(_ShardModel(), _kv_corpus(2), model_id="org/m")


def test_score_kv_config_full_coverage_is_not_partial(monkeypatch):
    # a fully-quantizable model is never flagged partial (keeps its committed headline).
    _patch_kv_caches_divergent(monkeypatch)
    report = score_kv_config(_FakeDivergentModel(), _kv_corpus(2), model_id="org/m")
    assert report.kv_partial is False
    assert report.kv_layers_total is None


def test_score_kv_config_emits_warning_when_head_dim_unknown(monkeypatch):
    """score_kv_config appends a warning when head_dim is not derivable.

    Uses _FakeDivergentModel with head_dim=None and no hidden_size/num_attention_heads
    so _kv_head_dim returns None → method.check(...) returns a warning string.
    KLD is still > 0 (divergent caches) so _check_exact_zero does not fire.
    """

    class _UnknownHeadDimModel:
        args = type(
            "A",
            (),
            {
                "model_type": "mystery",
                "head_dim": None,
                "hidden_size": None,
                "num_attention_heads": None,
                "vocab_size": 3,
            },
        )()

        def __call__(self, inp, cache=None):  # inp [1, L]; returns [1, L, 3]
            bump = 1 if (cache is not None and getattr(cache[0], "bits", None) is not None) else 0
            out = mx.zeros((1, inp.shape[1], 3))
            out[:, :, bump] = 5.0
            return out

    _patch_kv_caches_divergent(monkeypatch)
    report = score_kv_config(_UnknownHeadDimModel(), _kv_corpus(1), model_id="org/m")
    assert len(report.warnings) == 1
    assert "mystery" in report.warnings[0]


def test_score_kv_config_raises_exact_zero_when_quant_indistinguishable(monkeypatch):
    """The exact-zero guard is wired into score_kv_config, not just unit-tested in isolation.

    Both caches are _FakeLayerCache (no .bits), so _FakeDivergentModel returns identical logits
    on the ref and quant paths -> KLD 0. score_kv_config MUST raise ExactZeroError rather than
    emit a silent "perfect fidelity" report. Guard mutation: deleting the _check_exact_zero(...)
    call in score_kv_config makes this return a report instead of raising.
    """
    from mlx_quant_fidelity.probes import kv_methods

    monkeypatch.setattr(
        kvmod,
        "make_prompt_cache",
        lambda model: [_FakeLayerCache(), _FakeLayerCache()],
        raising=False,
    )
    monkeypatch.setattr(
        kv_methods.StockKVMethod,
        "make_cache",
        lambda self, *, n_layers: [_FakeLayerCache() for _ in range(n_layers)],
    )
    with pytest.raises(ExactZeroError):
        score_kv_config(_FakeDivergentModel(), _kv_corpus(1), model_id="org/m")


# ---------------------------------------------------------------------------
# regression: _score_chunk_deployment — split-forward scorer for deployment mode
# ---------------------------------------------------------------------------


class _FakeLayerCachePreQ:
    """A full-precision layer cache (no .bits) whose to_quantized() yields a .bits-bearing cache.

    The existing _FakeLayerCache.to_quantized() returns self (still no .bits), which would make
    the post-boundary switch invisible to _FakeDivergentModel. `.state` is required because
    _score_chunk_deployment evals [c.state for c in quant_cache] before the boundary.
    """

    state = property(lambda self: ())

    def to_quantized(self, group_size, bits):
        return _FakeQuantCache()


def test_score_chunk_deployment_boundary():
    """Changed contract (Task 21): the four bundled arrays cover ONLY the post-boundary region.

    Was: shape (5,) with a prefix exact-0 slice `kl[:n]`; the prefix is no longer reduced.
    """
    from mlx_quant_fidelity.probes.kv import _score_chunk_deployment

    model = _FakeDivergentModel()  # peak-0 for no-.bits cache, peak-1 for .bits cache
    ids = mx.arange(6)  # L=6 -> 5 prediction positions, 3 of them after the boundary
    n = 2
    ref_cache = [_FakeLayerCachePreQ()]
    quant_cache = [_FakeLayerCachePreQ()]  # full-precision; converted at the boundary
    kl, flips, ref_nll, quant_nll, kl_c, flip_c = _score_chunk_deployment(
        model,
        ids,
        ref_cache,
        quant_cache,
        quantize_start=n,
        method=StockKVMethod(bits=4, group_size=64),
    )
    mx.eval(kl, flips, ref_nll, quant_nll)
    assert kl.shape == (3,)  # exactly L-1-N post-boundary positions
    assert float(kl.min()) > 0.0  # post-boundary drift engaged
    assert kl_c is None  # no control_method passed -> no control lane
    assert flip_c is None


def test_score_chunk_deployment_returns_post_boundary_only(monkeypatch):
    """Bug caught: segment 1 still runs lm_head + fp32 cast + four log-softmaxes + argmax and the
    caller then throws it away (~5% of chunk time). Also pins the values: the post-boundary
    KL / flip / NLL equal a float64 numpy softmax over the fake's literal logits.
    """
    import numpy as np

    from mlx_quant_fidelity.probes.kv import _score_chunk_deployment

    reduce_lengths: list[int] = []
    real_reduce = kvmod._reduce_pair

    def _spy(ref_logits, quant_logits, targets):
        reduce_lengths.append(int(quant_logits.shape[0]))
        return real_reduce(ref_logits, quant_logits, targets)

    monkeypatch.setattr(kvmod, "_reduce_pair", _spy)
    ids = mx.arange(6) % 4  # tokens [0, 1, 2, 3, 0, 1]; targets ids[1:] = [1, 2, 3, 0, 1]
    n = 2
    kl, flips, ref_nll, quant_nll, _, _ = _score_chunk_deployment(
        _FakeDivergentModel(),
        ids,
        [_FakeLayerCachePreQ()],
        [_FakeLayerCachePreQ()],
        quantize_start=n,
        method=StockKVMethod(bits=4, group_size=64),
    )
    mx.eval(kl, flips, ref_nll, quant_nll)

    assert reduce_lengths == [3]  # one reduce, over the 3 post-boundary positions
    for arr in (kl, flips, ref_nll, quant_nll):
        assert arr.shape == (3,)

    # Literal logits of the fake: ref peaks on class 0, the quantized cache on class 1.
    ref = np.array([5.0, 0.0, 0.0, 0.0])
    quant = np.array([0.0, 5.0, 0.0, 0.0])
    logp = ref - np.log(np.exp(ref).sum())
    logq = quant - np.log(np.exp(quant).sum())
    kl_expected = float((np.exp(logp) * (logp - logq)).sum())  # same at every position
    targets_post = [3, 0, 1]  # ids[n + 1:]
    np.testing.assert_allclose(np.asarray(kl), [kl_expected] * 3, atol=1e-4)
    assert kl_expected == pytest.approx(4.8679, abs=1e-3)  # 5 * (e^5 - 1) / (e^5 + 3)
    assert np.asarray(flips).astype(bool).tolist() == [True, True, True]  # argmax 0 vs 1
    np.testing.assert_allclose(np.asarray(ref_nll), [-logp[t] for t in targets_post], atol=1e-4)
    np.testing.assert_allclose(np.asarray(quant_nll), [-logq[t] for t in targets_post], atol=1e-4)


def test_score_chunk_deployment_evaluates_segment_one_cache_state():
    """Bug caught: dropping the state eval leaves the seg-1 graph un-collapsed at the boundary.

    The fake cache records `state` reads and the boundary `convert` in one event list, so the
    order is what is asserted, not just that a read happened.
    """
    from mlx_quant_fidelity.probes.kv import _score_chunk_deployment

    events: list[str] = []

    class _Cache(_FakeLayerCachePreQ):
        state = property(lambda self: events.append("state") or ())

        def to_quantized(self, group_size, bits):
            events.append("convert")
            return super().to_quantized(group_size, bits)

    _score_chunk_deployment(
        _FakeDivergentModel(),
        mx.arange(6) % 4,
        [_FakeLayerCachePreQ()],
        [_Cache()],
        quantize_start=2,
        method=StockKVMethod(bits=4, group_size=64),
    )
    assert "state" in events
    assert "convert" in events
    # the state is read (and evaluated) BEFORE the boundary conversion consumes the cache
    assert events.index("state") < events.index("convert")


# ---------------------------------------------------------------------------
# regression: score_kv_config deployment mode (quantize_start > 0)
# ---------------------------------------------------------------------------


def _patch_kv_caches_deployment(monkeypatch, n_layers=1):
    # Deployment builds BOTH caches from make_prompt_cache; the quant cache converts at the boundary.
    monkeypatch.setattr(
        kvmod,
        "make_prompt_cache",
        lambda model: [_FakeLayerCachePreQ() for _ in range(n_layers)],
        raising=False,
    )


def test_score_kv_config_deployment_reports_post_boundary(monkeypatch):
    _patch_kv_caches_deployment(monkeypatch)
    report = score_kv_config(
        _FakeDivergentModel(), _kv_corpus(1, 6), model_id="org/m", quantize_start=2
    )
    assert report.quantize_mode == "deployment"
    assert report.quantize_start == 2
    assert report.n_positions == 3  # post-boundary [2:5) only, NOT all 5 (pins the slice)
    assert report.kl.mean > 0


def test_score_kv_config_deployment_skips_short_chunk(monkeypatch):
    # A mixed corpus: one full (len 6) + one short (len 3 < N+2 for N=2). Short is skipped, not fatal.
    _patch_kv_caches_deployment(monkeypatch)
    mixed = Corpus(
        chunks=(mx.arange(6) % 4, mx.arange(3)),  # vocab_size=4: keep the long chunk in-vocab
        provenance=CorpusProvenance("x", "test", "org/m", 6, 6, "none", "drop", "raw", 9),
    )
    report = score_kv_config(_FakeDivergentModel(), mixed, model_id="org/m", quantize_start=2)
    assert report.n_positions == 3  # only the full chunk contributed (3 post-boundary)
    assert report.n_chunks == 1  # the short chunk was skipped


def test_score_kv_config_deployment_all_short_raises(monkeypatch):
    from mlx_quant_fidelity.errors import QuantizeStartError

    _patch_kv_caches_deployment(monkeypatch)
    short = Corpus(
        chunks=(mx.arange(3),),
        provenance=CorpusProvenance("x", "test", "org/m", 6, 6, "none", "drop", "raw", 3),
    )
    with pytest.raises(QuantizeStartError, match="no position"):
        score_kv_config(_FakeDivergentModel(), short, model_id="org/m", quantize_start=2)


def test_measure_kv_deployment_boundary_validated_before_load(monkeypatch):
    from mlx_quant_fidelity.errors import QuantizeStartError

    monkeypatch.setattr(kvmod, "install_memory_caps", lambda: (0, 0))
    with pytest.raises(QuantizeStartError):
        measure_kv_fidelity("any-model", quantize_start=511)  # == window-1 → zero quantized
    with pytest.raises(QuantizeStartError):
        measure_kv_fidelity("any-model", quantize_start=-1)


# ---------------------------------------------------------------------------
# 0031 — bits=6 packed-width mismatch gate (mlx-lm QuantizedKVCache append crash)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("head_dim", "bits", "expected"),
    [
        (128, 6, True),  # 128 // 5 = 25  vs  128 * 6 // 32 = 24 — the 0031 crash
        (96, 6, True),  # 96 // 5 = 19   vs  96 * 6 // 32 = 18
        (64, 6, False),  # 12 == 12
        (128, 3, False),  # 128 // 10 = 12 vs  128 * 3 // 32 = 12
        (128, 2, False),
        (128, 4, False),
        (128, 8, False),
    ],
)
def test_packed_width_mismatch(head_dim, bits, expected):
    assert packed_width_mismatch(head_dim, bits) is expected


def test_bits6_head_dim_128_rejected_package_rooted():
    # head_dim=128 % kv_group_size=32 == 0 (no head_dim warning); the packed-width gate fires
    # before make_prompt_cache / any forward, so a bare args stub is enough.
    model = _FakeDivergentModel(head_dim=128)
    with pytest.raises(CacheNotQuantizableError, match="mlx-lm"):
        score_kv_config(model, _kv_corpus(1), model_id="fake", kv_bits=6, kv_group_size=32)


def test_bits6_head_dim_64_still_measures(monkeypatch):
    # head_dim=64 agrees at bits=6 (12 == 12) so the gate does not fire — scoring proceeds.
    _patch_kv_caches_divergent(monkeypatch)
    report = score_kv_config(
        _FakeDivergentModel(head_dim=64),
        _kv_corpus(2),
        model_id="fake",
        kv_bits=6,
        kv_group_size=32,
    )
    assert report.kv_bits == 6


def test_bits5_head_dim_128_reports_unsupported_bits_not_packing_bug():
    # Regression: the packed-width gate must not shadow the unsupported-bits check.
    # packed_width_mismatch(128, 5) is True (128 // 6 = 21 != 128 * 5 // 32 = 20), but the
    # message users see must be the "unsupported kv_bits" one, not the mlx-lm packing message.
    model = _FakeDivergentModel(head_dim=128)
    with pytest.raises(CacheNotQuantizableError, match="unsupported kv_bits=5"):
        score_kv_config(model, _kv_corpus(1), model_id="fake", kv_bits=5, kv_group_size=32)


def test_bits0_head_dim_128_raises_clean_error_not_zerodivision():
    # Regression: packed_width_mismatch's `32 // bits` must never run on an unvalidated bits=0.
    model = _FakeDivergentModel(head_dim=128)
    with pytest.raises(CacheNotQuantizableError, match="unsupported kv_bits=0"):
        score_kv_config(model, _kv_corpus(1), model_id="fake", kv_bits=0, kv_group_size=32)


class _FakeBroadcastCrashModel:
    """head_dim=64 (agrees at any gated bits) so the early gate does NOT fire; the forward call
    against a quantized cache raises the raw mlx-lm broadcast_shapes ValueError instead, so this
    exercises the belt catch inside the stress-mode chunk loop.
    """

    def __init__(self):
        self.args = type(
            "A",
            (),
            {
                "model_type": "llama",
                "head_dim": 64,
                "hidden_size": None,
                "num_attention_heads": None,
                "vocab_size": 3,
            },
        )()

    def __call__(self, inp, cache=None):
        if cache is not None and getattr(cache[0], "bits", None) is not None:
            raise ValueError("[broadcast_shapes] Shapes (1,4,25) and (1,4,24) cannot be broadcast.")
        return mx.zeros((1, inp.shape[1], 3))


def test_score_kv_config_wraps_broadcast_shapes_crash(monkeypatch):
    _patch_kv_caches_divergent(monkeypatch)
    with pytest.raises(CacheNotQuantizableError, match="broadcast_shapes"):
        score_kv_config(_FakeBroadcastCrashModel(), _kv_corpus(1), model_id="fake")


class _FakeUnrelatedValueErrorModel(_FakeBroadcastCrashModel):
    """Same shape as _FakeBroadcastCrashModel but the quant-pass ValueError is unrelated to the
    packed-width bug — the belt catch must not swallow it into a misleading CacheNotQuantizableError.
    """

    def __call__(self, inp, cache=None):
        if cache is not None and getattr(cache[0], "bits", None) is not None:
            raise ValueError("some unrelated numerical error")
        return mx.zeros((1, inp.shape[1], 3))


def test_score_kv_config_reraises_unrelated_value_error(monkeypatch):
    _patch_kv_caches_divergent(monkeypatch)
    with pytest.raises(ValueError, match="unrelated numerical error"):
        score_kv_config(_FakeUnrelatedValueErrorModel(), _kv_corpus(1), model_id="fake")


def test_score_kv_config_deployment_wraps_broadcast_shapes_crash(monkeypatch):
    """The packed-width belt catch covers deployment mode too, not only the stress branch.

    ``_score_chunk_deployment`` quantizes the stored cache at the boundary and appends to it
    for segment 2, so it hits the same mlx-lm packed-width crash — without the shared wrap a
    raw ValueError escapes to the CLI as an unhandled traceback.
    """
    _patch_kv_caches_deployment(monkeypatch)
    with pytest.raises(CacheNotQuantizableError, match="broadcast_shapes"):
        score_kv_config(
            _FakeBroadcastCrashModel(), _kv_corpus(1, 6), model_id="fake", quantize_start=2
        )


def test_score_kv_config_deployment_reraises_unrelated_value_error(monkeypatch):
    """The deployment-side belt must not swallow an unrelated ValueError either."""
    _patch_kv_caches_deployment(monkeypatch)
    with pytest.raises(ValueError, match="unrelated numerical error"):
        score_kv_config(
            _FakeUnrelatedValueErrorModel(), _kv_corpus(1, 6), model_id="fake", quantize_start=2
        )


def test_packed_width_message_offers_only_workable_bits():
    """The remedy list is computed, not a fixed '2/3/4/8' string that can itself be wrong.

    At head_dim=160 both bits=3 and bits=6 mismatch, so a message naming
    bits 3 sends the user straight into a second crash.
    """
    model = _FakeDivergentModel(head_dim=160)
    with pytest.raises(CacheNotQuantizableError) as excinfo:
        score_kv_config(model, _kv_corpus(1), model_id="fake", kv_bits=6, kv_group_size=32)
    msg = str(excinfo.value)
    assert "use bits 2/4/8" in msg
    assert "2/3/4/8" not in msg


# ---------------------------------------------------------------------------
# regression: score_kv_config populates kl_by_depth in stress mode only
# ---------------------------------------------------------------------------


def test_stress_report_carries_depth_buckets(monkeypatch):
    # _kv_corpus(2) -> 2 chunks of chunk_len=4 -> 3 scored (teacher-forced) positions each.
    _patch_kv_caches_divergent(monkeypatch)
    report = score_kv_config(_FakeDivergentModel(), _kv_corpus(2), model_id="fake")
    assert report.kl_by_depth is not None
    assert sum(b.n_positions for b in report.kl_by_depth) == report.n_positions
    assert report.kl_by_depth[0].start == 0
    assert report.kl_by_depth[-1].end == 3  # scored positions per chunk (chunk_len-1)


def test_deployment_report_has_no_depth_buckets(monkeypatch):
    # Same shape as the deployment tests above (quantize_start > 0): kl_by_depth is stress-only.
    _patch_kv_caches_deployment(monkeypatch)
    report = score_kv_config(
        _FakeDivergentModel(), _kv_corpus(1, 6), model_id="fake", quantize_start=2
    )
    assert report.quantize_mode == "deployment"
    assert report.kl_by_depth is None


def test_unequal_chunks_warn_when_depth_suppressed(monkeypatch):
    # A corpus with a shorter final chunk (drop_final_partial=False is a supported Corpus
    # shape) -> per-chunk scored-position counts differ -> depth bucketing is skipped, and the
    # omission is reported as a warning, never silent.
    _patch_kv_caches_divergent(monkeypatch)
    chunks = (mx.arange(4), mx.arange(3))
    prov = CorpusProvenance("x", "test", "org/m", 4, 4, "none", "keep", "raw", 7)
    corpus = Corpus(chunks=chunks, provenance=prov)
    report = score_kv_config(_FakeDivergentModel(), corpus, model_id="org/m")
    assert report.kl_by_depth is None
    assert any("depth table omitted" in w for w in report.warnings)


# ---------------------------------------------------------------------------
# regression: chunk_length as a first-class knob + memory warning
# ---------------------------------------------------------------------------


def test_chunk_length_rejected_with_provided_corpus():
    corpus = Corpus(
        chunks=(mx.arange(4),),
        provenance=CorpusProvenance("x", "test", "t", 4, 4, "none", "drop", "raw", 4),
    )
    with pytest.raises(CorpusError, match="provided corpus"):
        measure_kv_fidelity("fake", corpus=corpus, chunk_length=1024)


def test_chunk_length_below_two_rejected():
    with pytest.raises(CorpusError, match="chunk_length"):
        measure_kv_fidelity("fake", chunk_length=1)


def test_chunk_length_above_ceiling_rejected():
    # the ceiling is a hard refusal (kernel-panic surface), not a warning
    with pytest.raises(CorpusError, match=r"MAX_CHUNK_LENGTH|maximum"):
        measure_kv_fidelity("fake", chunk_length=MAX_CHUNK_LENGTH + 1)


def test_corpus_chunk_length_above_ceiling_rejected():
    # A caller-provided corpus bypasses the chunk_length knob entirely (load_wikitext2 is
    # public with an unbounded chunk_length), so the ceiling must ALSO be enforced against
    # corpus.provenance.chunk_length directly -- a "warning, not refusal" hole otherwise.
    # chunk_length stays at its default (512) so this isolates the corpus-path check from the
    # separate "chunk_length set together with a corpus" mismatch check.
    corpus = Corpus(
        chunks=(mx.arange(4),),
        provenance=CorpusProvenance("x", "test", "t", 8192, 8192, "none", "drop", "raw", 4),
    )
    with pytest.raises(CorpusError, match="MAX_CHUNK_LENGTH"):
        measure_kv_fidelity("fake", corpus=corpus)
    # No mocked install_memory_caps/load: reaching either would hang/error on a real network
    # call, so pytest.raises firing fast is itself evidence no scoring was attempted.


def test_quantize_start_bound_follows_chunk_length():
    # chunk_length=8 -> valid boundary up to 6; quantize_start=7 must raise. A regression that
    # silently fell back to the old hardcoded window=512 would compute bound=510 and WRONGLY
    # accept quantize_start=7, so this specific (small chunk_length, near-boundary start) pair
    # is what actually discriminates the two implementations -- window=1024/start=1023 would
    # also raise under a hardcoded-512 fallback (1023 > 510 either way).
    from mlx_quant_fidelity.errors import QuantizeStartError

    with pytest.raises(QuantizeStartError):
        measure_kv_fidelity("fake", quantize_start=7, chunk_length=8)


def _pin_caps(monkeypatch, wired_gb=20, memory_gb=22):
    """Pin the installed-cap read so the pre-flight gate threshold is machine-independent.

    ``score_kv_config`` reads the cap through the kv module's own ``compute_safe_caps_gb``
    name, so that is what must be patched; patching ``_memory_caps.compute_safe_caps_gb``
    would be disconnected and leave these assertions machine-dependent.
    """
    monkeypatch.setattr(kvmod, "compute_safe_caps_gb", lambda: (wired_gb, memory_gb))
    # The resident-weights check reads the device working set through its own helper; pin it
    # too (24.96 GiB, or "not reported" alongside (0, 0) caps) so a 4.7 GiB CI runner agrees.
    monkeypatch.setattr(kvmod, "_max_working_set_bytes", lambda: 26_800_603_136 if wired_gb else 0)


def test_large_window_emits_memory_warning(monkeypatch):
    # window=2048, vocab=128_256 (Llama-3-class) -> paired fp32 logits peak
    # ~= 10*(2048-1)*128256*4 bytes = 10_501_601_280 ~= 9.8 GiB: over the 4 GiB warning
    # threshold but UNDER the 14.0 GiB pre-flight gate (0.7 x the pinned 20 GiB wired cap), so
    # this lands in the warn-only band.
    _patch_kv_caches_divergent(monkeypatch)
    _pin_caps(monkeypatch)
    model = _FakeDivergentModel(head_dim=64)
    model.args.vocab_size = 128_256
    report = score_kv_config(model, _kv_corpus(1, chunk_len=2048), model_id="fake")
    # Pins the 10x multiplier: a regression back to the old 7x would compute 6.8 GiB here.
    assert any("9.8 GiB" in w for w in report.warnings)


def test_window_over_wired_gate_raises_before_any_forward(monkeypatch):
    """A window x vocab whose paired-logits estimate exceeds the installed cap REFUSES to run.

    vocab=128_256 (Llama-3-class) at window 4096 estimates ~19.6 GiB, above the 14.0 GiB gate
    (0.7 x the pinned 20 GiB wired cap). Before this gate the same configuration only produced
    a report *warning* -- after the allocation that the ceiling exists to prevent.

    make_prompt_cache is deliberately NOT patched: if the gate did not fire first, the fake
    model would blow up in cache construction, so a clean CorpusError is itself evidence the
    refusal precedes any cache/forward work.
    """
    _pin_caps(monkeypatch)
    model = _FakeDivergentModel(head_dim=64)
    model.args.vocab_size = 128_256
    with pytest.raises(CorpusError, match="cap") as excinfo:
        score_kv_config(model, _kv_corpus(1, chunk_len=4096), model_id="fake")
    msg = str(excinfo.value)
    assert "4096" in msg  # names the window
    assert "128256" in msg  # names the vocab
    assert "19.6 GiB" in msg  # names the estimate: 10 * 4095 * 128_256 * 4 = 21_008_332_800
    assert "14.0 GiB" in msg  # names the gate derived from the installed cap


def test_gate_skipped_when_no_cap_reported(monkeypatch):
    """A device reporting no working-set size ((0, 0) caps) must not gate -- warn only."""
    _patch_kv_caches_divergent(monkeypatch)
    _pin_caps(monkeypatch, wired_gb=0, memory_gb=0)
    model = _FakeDivergentModel(head_dim=64)
    model.args.vocab_size = 151_936
    report = score_kv_config(model, _kv_corpus(1, chunk_len=4096), model_id="fake")
    assert any("GiB per chunk" in w for w in report.warnings)


def test_underivable_vocab_reports_unchecked_budget(monkeypatch):
    """No vocab_size on the model args -> the logits budget is neither gated nor silently OK."""
    _patch_kv_caches_divergent(monkeypatch)
    _pin_caps(monkeypatch)

    class _NoVocabModel(_FakeDivergentModel):
        def __init__(self):
            super().__init__(head_dim=64)
            self.args.vocab_size = None

    report = score_kv_config(_NoVocabModel(), _kv_corpus(1), model_id="fake")
    assert any("unchecked" in w.lower() for w in report.warnings)


def test_preflight_below_warn_band_returns_none(monkeypatch):
    """Reds if the zero-term path starts warning where 0.6.0 stayed silent."""
    _pin_caps(monkeypatch)
    # est(512, 128k) = 10 * 511 * 128000 * 4 ~= 2.44 GiB < the 4 GiB warn band -> None
    assert kvmod._preflight_logits_budget(512, 128_000) is None


def test_preflight_warn_band_text_unchanged(monkeypatch):
    """Reds if the zero-term path changes the legacy warning wording or threshold."""
    _pin_caps(monkeypatch)
    # est(2048, 128k) = 10 * 2047 * 128000 * 4 ~= 9.8 GiB: above 4 GiB warn, under the 14 GiB gate
    warning = kvmod._preflight_logits_budget(2048, 128_000)
    assert warning is not None and "GiB per chunk" in warning  # noqa: PT018


def test_control_bytes_tips_the_gate_with_drop_control_remedy(monkeypatch):
    """Reds unless control_bytes adds to the gate estimate and the remedy names --control.

    window=2048/vocab=128_000 (~9.8 GiB) is under the 14.0 GiB gate (0.7 x the pinned 20 GiB
    wired cap) with both extra terms at 0 (asserted below via margin > 0); tipping it by exactly
    margin + 1 bytes of control_bytes proves the term is additive to the byte, not merely
    "large enough to usually matter".
    """
    _pin_caps(monkeypatch)
    window, vocab = 2048, 128_000
    gate = int(kvmod.LOGITS_BUDGET_FRACTION * 20 * 1024**3)
    est = kvmod._paired_logits_bytes(window, vocab)
    margin = gate - est
    assert margin > 0  # sanity: confirms the zero-term estimate really is under the gate
    with pytest.raises(kvmod.LogitsBudgetError) as excinfo:
        kvmod._preflight_logits_budget(window, vocab, control_bytes=margin + 1)
    assert "drop --control" in str(excinfo.value)


def test_method_ws_bytes_tips_the_gate_without_drop_control_remedy(monkeypatch):
    """Reds unless method_ws_bytes adds to the gate estimate without naming --control.

    Same margin+1 tip as the control_bytes test above, but via method_ws_bytes -- the remedy
    must NOT suggest dropping --control when control was never the cause.
    """
    _pin_caps(monkeypatch)
    window, vocab = 2048, 128_000
    gate = int(kvmod.LOGITS_BUDGET_FRACTION * 20 * 1024**3)
    est = kvmod._paired_logits_bytes(window, vocab)
    margin = gate - est
    assert margin > 0
    with pytest.raises(kvmod.LogitsBudgetError) as excinfo:
        kvmod._preflight_logits_budget(window, vocab, method_ws_bytes=margin + 1)
    assert "drop --control" not in str(excinfo.value)


def _pin_device(monkeypatch, max_ws_gib=24.96):
    """Pin the installed working-set read (the kv module's own helper) machine-independently."""
    monkeypatch.setattr(kvmod, "_max_working_set_bytes", lambda: int(max_ws_gib * 1024**3))


def test_preflight_refuses_when_weights_plus_logits_exceed_working_set(monkeypatch):
    """Bug: the gate ignores resident weights, so a 15 GiB model at window 2048 runs
    (15 + 9.8 GiB against the 22.96 GiB limit)."""
    _pin_caps(monkeypatch)
    _pin_device(monkeypatch)
    with pytest.raises(kvmod.LogitsBudgetError) as excinfo:
        kvmod._preflight_logits_budget(2048, 128256, resident_bytes=15 * 1024**3)
    assert "GiB" in str(excinfo.value)
    assert "weights" in str(excinfo.value)
    # Same call without the resident term only warns: the new term is what refuses.
    assert isinstance(kvmod._preflight_logits_budget(2048, 128256, resident_bytes=0), str)


@pytest.mark.parametrize(
    ("window", "vocab", "resident"),
    [
        (512, 128256, int(0.7e9)),
        (512, 128256, int(1.8e9)),
        (512, 152064, int(4.3e9)),
        # The longest window Llama-3.2 vocabularies may use: 10 * 2930 * 128_256 * 4 bytes is
        # 15_031_603_200, under the 14 GiB (15_032_385_536) budget; one more token is over it.
        (2931, 128256, int(0.7e9)),
        (2931, 128256, int(1.8e9)),
    ],
)
def test_committed_sample_geometries_pass_gate(monkeypatch, window, vocab, resident):
    """Bug: an over-tight gate refuses the committed 512-token Llama-1B/3B and Qwen2.5-7B-4bit
    samples, or a longer window that still fits the budget."""
    _pin_caps(monkeypatch)
    _pin_device(monkeypatch)
    kvmod._preflight_logits_budget(window, vocab, resident_bytes=resident)  # must not raise


@pytest.mark.parametrize("window", [2932, 4096])
def test_llama_1b_windows_above_the_budget_are_refused(monkeypatch, window):
    """Bug: the per-window count drops back, so windows whose estimate is over the budget run.
    4096 is the window of the committed Llama-3.2-1B long-window samples."""
    _pin_caps(monkeypatch)
    _pin_device(monkeypatch)
    with pytest.raises(kvmod.LogitsBudgetError, match=r"14\.0 GiB pre-flight budget"):
        kvmod._preflight_logits_budget(window, 128256, resident_bytes=int(0.7e9))


@pytest.mark.parametrize(
    ("window", "vocab", "resident", "layers", "kv_heads", "head_dim"),
    [
        (512, 128256, int(0.7e9), 16, 8, 64),  # Llama-3.2-1B
        (2931, 128256, int(0.7e9), 16, 8, 64),  # the same at the longest window the gate allows
        (
            512,
            128256,
            int(1.8e9),
            28,
            8,
            128,
        ),  # Llama-3.2-3B (committed samples use the 512 default)
        (512, 152064, int(4.3e9), 28, 4, 128),  # Qwen2.5-7B-4bit
    ],
)
def test_committed_sample_geometries_pass_gate_with_kv_caches(
    monkeypatch, window, vocab, resident, layers, kv_heads, head_dim
):
    """Bug: adding the KV-cache terms to the gate over-tightens it and refuses a committed sample."""
    _pin_caps(monkeypatch)
    _pin_device(monkeypatch)
    args = type(
        "A",
        (),
        {"num_hidden_layers": layers, "num_key_value_heads": kv_heads, "head_dim": head_dim},
    )()
    ws, ctl, caches = kvmod._gate_extra_bytes(
        StockKVMethod(bits=4, group_size=64), None, window=window, args=args, head_dim=head_dim
    )
    kvmod._preflight_logits_budget(
        window,
        vocab,
        method_ws_bytes=ws,
        control_bytes=ctl,
        cache_bytes=caches,
        resident_bytes=resident,
    )


def test_gate_counts_the_fp16_reference_cache_and_the_stored_method_cache(monkeypatch):
    """Bug: the gate ignores the reference run's fp16 KV cache (step-256 padded) and the scored
    method's stored cache, so an MHA model (40 layers x 40 kv heads x 128) at window 4096 that
    only fits without them is waved through into a paging storm."""
    _pin_caps(monkeypatch)
    _pin_device(monkeypatch)
    window, vocab = 4096, 32000
    args = type(
        "A",
        (),
        {"num_hidden_layers": 40, "num_key_value_heads": 40, "head_dim": 128},
    )()
    method = StockKVMethod(bits=4, group_size=64)
    ws, ctl, caches = kvmod._gate_extra_bytes(method, None, window=window, args=args, head_dim=128)
    kv_fp = 2 * 40 * 40 * 128 * 2 * 4096  # K+V fp16, 4096 is already a multiple of 256
    stored = method.bytes_per_token(n_layers=40, n_kv_heads=40, head_dim=128) * window
    assert ctl == 0
    assert ws == 0  # stock has no fetch-path working set; the caches are the third figure
    assert caches == kv_fp + stored
    # A window that is not a multiple of 256 is padded up to the next step.
    _, _, caches300 = kvmod._gate_extra_bytes(method, None, window=300, args=args, head_dim=128)
    assert (
        caches300
        == 2 * 40 * 40 * 128 * 2 * 512
        + method.bytes_per_token(n_layers=40, n_kv_heads=40, head_dim=128) * 300
    )
    # Deployment mode holds one more full-precision prefix cache before conversion.
    _, _, caches_dep = kvmod._gate_extra_bytes(
        method, None, window=window, args=args, head_dim=128, quantize_start=100
    )
    assert caches_dep == caches + kv_fp
    # End to end: resident sized to fit WITHOUT the cache terms, refused WITH them.
    limit = int(24.96 * 1024**3) - kvmod.RESIDENT_HEADROOM_BYTES
    resident = limit - kvmod._paired_logits_bytes(window, vocab) - 500_000_000
    kvmod._preflight_logits_budget(window, vocab, resident_bytes=resident)  # old gate: passes
    with pytest.raises(kvmod.LogitsBudgetError):
        kvmod._preflight_logits_budget(
            window,
            vocab,
            method_ws_bytes=ws,
            control_bytes=ctl,
            cache_bytes=caches,
            resident_bytes=resident,
        )


def test_gate_extra_bytes_ignores_a_method_that_cannot_size_its_cache():
    """Bug: a method whose bytes_per_token raises CacheNotQuantizableError crashes the gate
    instead of contributing 0 (its own refusal is reported elsewhere)."""

    class _Refuses(FakeKVMethod):
        def bytes_per_token(self, **kwargs):
            raise CacheNotQuantizableError("no")

    args = type("A", (), {"num_hidden_layers": 4, "num_key_value_heads": 2, "head_dim": 64})()
    _, _, caches = kvmod._gate_extra_bytes(_Refuses(), None, window=256, args=args, head_dim=64)
    assert caches == 2 * 4 * 2 * 64 * 2 * 256  # exactly the fp16 reference cache


def test_model_arg_reads_text_config_and_treats_non_positive_as_missing():
    from types import SimpleNamespace

    wrapper = SimpleNamespace(model_type="qwen3_5", text_config={"vocab_size": 262144})
    assert kvmod._model_arg(wrapper, "vocab_size") == 262144
    obj = SimpleNamespace(text_config=SimpleNamespace(vocab_size=99))
    assert kvmod._model_arg(obj, "vocab_size") == 99
    assert kvmod._model_arg(SimpleNamespace(head_dim=0), "head_dim") is None
    assert kvmod._model_arg(SimpleNamespace(), "head_dim") is None


def test_gate_applies_to_text_config_wrapper_model(monkeypatch):
    """Bug: geometry hidden under text_config reads as None, so the gate is skipped."""
    _pin_caps(monkeypatch)
    _pin_device(monkeypatch)

    class _Wrapper:
        def __init__(self):
            self.args = type(
                "A",
                (),
                {
                    "model_type": "qwen3_5",
                    "text_config": {
                        "vocab_size": 262144,
                        "num_hidden_layers": 4,
                        "num_key_value_heads": 2,
                        "head_dim": 64,
                    },
                },
            )()

    with pytest.raises(kvmod.LogitsBudgetError):
        score_kv_config(_Wrapper(), _kv_corpus(1, chunk_len=4096), model_id="fake")


def test_unknown_vocab_refuses_above_default_window(monkeypatch):
    """Bug: an underivable vocab at a long window is waved through with a warning."""
    _pin_caps(monkeypatch)
    _pin_device(monkeypatch)
    with pytest.raises(kvmod.LogitsBudgetError, match="512"):
        kvmod._preflight_logits_budget(1024, None)
    warning = kvmod._preflight_logits_budget(512, None)
    assert warning is not None and "UNCHECKED" in warning  # noqa: PT018


def test_model_resident_bytes_sums_parameter_nbytes():
    class _M:
        def parameters(self):
            return {"a": mx.zeros((10,), dtype=mx.float32), "b": [mx.zeros((3, 2), mx.float16)]}

    assert kvmod.model_resident_bytes(_M()) == 10 * 4 + 6 * 2
    assert kvmod.model_resident_bytes(object()) == 0


def test_default_remedy_names_control_only_when_control_bytes(monkeypatch):
    _pin_caps(monkeypatch)
    _pin_device(monkeypatch)
    with pytest.raises(kvmod.LogitsBudgetError) as excinfo:
        kvmod._preflight_logits_budget(4096, 128256, control_bytes=10**10, remedy="Use X")
    assert "Use X" in str(excinfo.value)
    assert "drop --control" not in str(excinfo.value)


class _FakeFullGeometryModel(_FakeDivergentModel):
    """_FakeDivergentModel plus num_hidden_layers/num_key_value_heads on args.

    The pre-cache gate's geometry is args-derived (num_hidden_layers, num_key_value_heads,
    head_dim) and must be known BEFORE score_kv_config builds any cache; _FakeDivergentModel
    alone never resolves num_hidden_layers, so its gate terms always default to 0. This
    subclass lets a call-site test exercise the true (geometry-known) branch instead of only
    the always-0 branch every other fake model in this file exercises.
    """

    def __init__(self, *, head_dim=64, num_hidden_layers=2, num_key_value_heads=2):
        super().__init__(head_dim=head_dim)
        self.args.num_hidden_layers = num_hidden_layers
        self.args.num_key_value_heads = num_key_value_heads


class _FakeControlWithCost:
    """A control-method stand-in exposing only the cost members the pre-cache gate reads.

    Never reached beyond the gate call in the tests that use it -- LogitsBudgetError fires
    before score_kv_config builds any cache, so make_cache/convert_prefix are never needed.
    """

    def bytes_per_token(self, *, n_layers, n_kv_heads, head_dim):
        """Zero: the tip in these tests comes entirely from working_set_bytes."""
        return 0

    def working_set_bytes(self, *, window, n_layers, n_kv_heads, head_dim, dtype_bytes):
        """A cost that dwarfs any pinned cap used in these tests."""
        return 10**9


def test_method_ws_bytes_from_call_site_tips_the_gate(monkeypatch):
    """Reds unless score_kv_config computes method_ws_bytes from model.args geometry.

    make_prompt_cache is deliberately NOT patched: a clean LogitsBudgetError is itself
    evidence the gate (and the geometry read that feeds it) precedes any cache construction.
    """
    monkeypatch.setattr(kvmod, "compute_safe_caps_gb", lambda: (0.001, 0.001))
    model = _FakeFullGeometryModel()
    method = FakeKVMethod()
    method.working_set_bytes = lambda **kwargs: 10**9  # dwarfs the tiny pinned cap
    with pytest.raises(kvmod.LogitsBudgetError) as excinfo:
        score_kv_config(model, _kv_corpus(1, 4), model_id="org/m", method=method)
    assert "drop --control" not in str(excinfo.value)


def test_control_bytes_from_call_site_tips_the_gate_with_remedy(monkeypatch):
    """Reds unless score_kv_config folds the control cache's cost (args geometry) into the
    pre-cache gate estimate when --control is on, and the remedy names --control.

    make_prompt_cache is deliberately NOT patched, for the same reason as the sibling test
    above.
    """
    monkeypatch.setattr(kvmod, "compute_safe_caps_gb", lambda: (0.001, 0.001))
    model = _FakeFullGeometryModel()
    method = FakeKVMethod()
    method.control_method = lambda: _FakeControlWithCost()
    with pytest.raises(kvmod.LogitsBudgetError, match="drop --control"):
        score_kv_config(model, _kv_corpus(1, 4), model_id="org/m", method=method, control=True)


def test_score_kv_config_reports_device_from_device_string(monkeypatch):
    """The report's device provenance comes from device_string() -- not hardcoded/None.

    Mutating the call site to ``device=None`` currently survives the suite; this pins it.
    """
    _patch_kv_caches_divergent(monkeypatch)
    monkeypatch.setattr(kvmod, "device_string", lambda: "Sentinel Chip, 99 GB")
    report = score_kv_config(_FakeDivergentModel(), _kv_corpus(1), model_id="org/m")
    assert report.device == "Sentinel Chip, 99 GB"


# ---------------------------------------------------------------------------
# 0046 — score_kv_config routed through the KV-cache method seam
# ---------------------------------------------------------------------------


def _patch_prompt_cache(monkeypatch, n_layers=2):
    monkeypatch.setattr(
        kvmod,
        "make_prompt_cache",
        lambda model: [FakeFullCache() for _ in range(n_layers)],
        raising=False,
    )


def test_seam_stress_consumes_make_cache_and_records_method(monkeypatch):
    _patch_prompt_cache(monkeypatch)
    method = FakeKVMethod()
    report = score_kv_config(FakeMethodModel(), _kv_corpus(2, 4), model_id="org/m", method=method)
    # peak-shift [5,0,0] vs [0,5,0] -> 4.90 nats per position, hand-computed (same as _score_chunk test)
    assert math.isclose(report.kl.mean, 4.90, abs_tol=0.02)
    # pre-flight order is load-bearing (spec §2): check -> probe_capability -> guard -> make_cache
    assert method.calls[:4] == ["check", "probe_capability", "guard", "make_cache"]
    assert report.kv_method == "fake"
    assert report.kv_method_params == {"bits": 1}
    assert report.kv_method_provenance == {"package": "fake", "version": "0"}
    assert "fake method note" in report.warnings
    assert report.kv_bits == 1
    assert report.kv_group_size is None


def test_seam_records_measured_bytes_from_first_chunk_only(monkeypatch):
    _patch_prompt_cache(monkeypatch)
    method = FakeKVMethod()
    report = score_kv_config(FakeMethodModel(), _kv_corpus(3, 4), model_id="org/m", method=method)
    # first (and only) measurement: 144 B * 1 * 2 layers / offset 4 = 72 B/token
    assert report.measured_kv_bytes_per_token == 72
    assert method.calls.count("measured_bytes") == 1
    assert method.calls.count("make_cache") == 4  # one smoke cache per run + one per chunk (3)


def test_seam_warns_when_measured_disagrees_with_analytic(monkeypatch):
    _patch_prompt_cache(monkeypatch)
    # kv_heads known -> analytic = 100 * 2 layers = 200 B/token; measured = 72 -> warning
    report = score_kv_config(
        FakeMethodModel(kv_heads=2), _kv_corpus(1, 4), model_id="org/m", method=FakeKVMethod()
    )
    assert any(
        "measured KV bytes/token 72 differs from the analytic 200" in w for w in report.warnings
    )


def test_seam_fills_working_set_bytes_per_token_when_geometry_resolves(monkeypatch):
    """working_set_bytes_per_token needs window + n_layers/n_kv/head_dim, same guard as the
    analytic-vs-measured comparison above. FakeMethodModel(kv_heads=2) resolves n_kv (head_dim
    is always 64), so the seam calls FakeKVMethod.working_set_bytes(...) (which returns 0) and
    divides by the window -> 0. A default FakeMethodModel() leaves both num_key_value_heads and
    num_attention_heads None, so n_kv does NOT resolve there — see the sibling test below, which
    asserts None for exactly that case.
    """
    _patch_prompt_cache(monkeypatch)
    report = score_kv_config(
        FakeMethodModel(kv_heads=2), _kv_corpus(1, 4), model_id="org/m", method=FakeKVMethod()
    )
    assert report.working_set_bytes_per_token == 0


def test_seam_leaves_working_set_bytes_per_token_none_without_kv_head_count(monkeypatch):
    """A default FakeMethodModel() has num_key_value_heads=num_attention_heads=None, so n_kv
    never resolves — the seam must leave working_set_bytes_per_token None rather than guess.
    """
    _patch_prompt_cache(monkeypatch)
    report = score_kv_config(
        FakeMethodModel(), _kv_corpus(1, 4), model_id="org/m", method=FakeKVMethod()
    )
    assert report.working_set_bytes_per_token is None


def test_seam_reads_kv_heads_from_text_config_for_working_set_bytes(monkeypatch):
    """Bug: the report tail reads num_key_value_heads straight off args, so a text_config
    wrapper model reports working_set_bytes_per_token None even though the gate resolved it."""
    _patch_prompt_cache(monkeypatch)
    model = FakeMethodModel()
    model.args.text_config = {"num_key_value_heads": 2}
    report = score_kv_config(model, _kv_corpus(1, 4), model_id="org/m", method=FakeKVMethod())
    assert report.working_set_bytes_per_token == 0


class _NoOffsetCache:
    """A stored cache with no `.offset` — some third-party caches may not report one.

    ``marker = True`` keeps it on the quantized (peak-shifted) path in FakeMethodModel,
    same convention as fake_kv_method.FakeQuantCache.
    """

    marker = True

    @property
    def state(self):
        return (mx.zeros((1, 1, 4, 8), dtype=mx.uint32), mx.zeros((1, 1, 4), dtype=mx.float32))


class _NoOffsetMethod(FakeKVMethod):
    """FakeKVMethod whose make_cache returns caches without .offset."""

    def make_cache(self, *, n_layers):
        self.calls.append("make_cache")
        return [_NoOffsetCache() for _ in range(n_layers)]


def test_measured_bytes_per_token_is_none_without_offset(monkeypatch):
    """A cache with no `.offset` must report measured_kv_bytes_per_token=None, not crash or warn."""
    _patch_prompt_cache(monkeypatch)
    report = score_kv_config(
        FakeMethodModel(), _kv_corpus(1, 4), model_id="org/m", method=_NoOffsetMethod()
    )
    assert report.measured_kv_bytes_per_token is None
    assert not any("differs from the analytic" in w for w in report.warnings)


def test_seam_deployment_consumes_convert_prefix_positive(monkeypatch):
    _patch_prompt_cache(monkeypatch, n_layers=1)
    method = FakeKVMethod()
    report = score_kv_config(
        FakeMethodModel(), _kv_corpus(1, 6), model_id="org/m", method=method, quantize_start=2
    )
    assert "convert_prefix" in method.calls
    assert report.quantize_mode == "deployment"
    assert report.n_positions == 6 - 1 - 2
    assert math.isclose(
        report.kl.mean, 4.90, abs_tol=0.02
    )  # the RETURNED marked cache drove segment 2


def test_seam_deployment_noop_convert_trips_exact_zero(monkeypatch):
    _patch_prompt_cache(monkeypatch, n_layers=1)
    with pytest.raises(ExactZeroError):
        score_kv_config(
            FakeMethodModel(),
            _kv_corpus(1, 6),
            model_id="org/m",
            method=FakeKVMethod(convert_noop=True),
            quantize_start=2,
        )


def test_sugar_kwargs_and_explicit_stock_method_agree(monkeypatch):
    _patch_kv_caches_divergent(monkeypatch)
    a = score_kv_config(
        _FakeDivergentModel(), _kv_corpus(2, 4), model_id="org/m", kv_bits=4, kv_group_size=64
    )
    b = score_kv_config(
        _FakeDivergentModel(),
        _kv_corpus(2, 4),
        model_id="org/m",
        method=StockKVMethod(bits=4, group_size=64),
    )
    da, db = dataclasses.asdict(a), dataclasses.asdict(b)
    da.pop("peak_memory_bytes"), db.pop("peak_memory_bytes")  # process-wide high-water mark
    assert da == db


def test_method_with_non_default_sugar_raises():
    with pytest.raises(CompareConfigError, match="method"):
        score_kv_config(
            FakeMethodModel(), _kv_corpus(1, 4), model_id="org/m", method=FakeKVMethod(), kv_bits=8
        )


def test_warnings_order_head_dim_then_budget(monkeypatch):
    """Stock byte-identity depends on the 0.5.x warnings order: head_dim warning, then budget."""
    _patch_kv_caches_divergent(monkeypatch)
    monkeypatch.setattr(
        kvmod, "_preflight_logits_budget", lambda window, vocab, **kwargs: "budget note"
    )
    report = score_kv_config(_FakeDivergentModel(head_dim=None), _kv_corpus(1, 4), model_id="org/m")
    assert len(report.warnings) == 2
    assert "unverified for 'llama'" in report.warnings[0]
    assert report.warnings[1] == "budget note"


# ---------------------------------------------------------------------------
# review follow-up — non-stock large window gets a validation warning; stock never does
# ---------------------------------------------------------------------------


def test_nonstock_large_window_warns_stock_stays_silent(monkeypatch):
    """The chunk-length memory ceiling was validated on the stock cache only.

    Uses ``_kv_corpus``'s ``prov_chunk_len`` to declare a >512-token window while the
    actual scored chunk stays tiny, so this exercises the warning without a real
    long-window forward pass. Stock at the identical declared window must stay silent —
    the byte-identity gate (test_samples_regression.py) requires stock never carry a
    warning this rule wasn't already producing.
    """
    _patch_prompt_cache(monkeypatch)
    fake_report = score_kv_config(
        FakeMethodModel(),
        _kv_corpus(1, 4, prov_chunk_len=1024),
        model_id="org/m",
        method=FakeKVMethod(),
    )
    assert any(
        "chunk_length=1024" in w and "'fake'" in w and "additional full-precision" in w
        for w in fake_report.warnings
    )

    _patch_kv_caches_divergent(monkeypatch)
    stock_report = score_kv_config(
        _FakeDivergentModel(), _kv_corpus(1, 4, prov_chunk_len=1024), model_id="org/m"
    )
    assert not any("memory ceiling was validated" in w for w in stock_report.warnings)


class _ReceiptedNameMethod(FakeKVMethod):
    """FakeKVMethod reporting a receipted third-party name (see ``kvmod.RECEIPTED_METHODS``)."""

    @property
    def name(self):
        return "turboquant"


def test_receipted_method_name_large_window_stays_silent(monkeypatch):
    """A receipted method name, not only 'stock', must stay silent past the 512 warning band.

    Reds under the old ``method.name != "stock"`` condition, which warned for ANY non-stock
    name -- including one with a measured long-window receipt in
    docs/measurement-principles.md. ``RECEIPTED_METHODS`` narrows the warning to names with
    no receipt yet.
    """
    _patch_prompt_cache(monkeypatch)
    report = score_kv_config(
        FakeMethodModel(),
        _kv_corpus(1, 4, prov_chunk_len=1024),
        model_id="org/m",
        method=_ReceiptedNameMethod(),
    )
    assert not any("memory ceiling was validated" in w for w in report.warnings)


# ---------------------------------------------------------------------------
# review follow-up — out-of-vocab corpus tokens raise before any scoring
# ---------------------------------------------------------------------------


def test_out_of_vocab_corpus_raises_before_scoring(monkeypatch):
    _patch_prompt_cache(monkeypatch)
    chunks = (mx.array([0, 1, 5]),)  # 5 >= vocab_size 3
    prov = CorpusProvenance("x", "test", "org/m", 3, 3, "none", "drop", "raw", 3)
    with pytest.raises(CorpusError, match="vocab_size is 3"):
        score_kv_config(
            FakeMethodModel(),
            Corpus(chunks=chunks, provenance=prov),
            model_id="org/m",
            method=FakeKVMethod(),
        )


# ---------------------------------------------------------------------------
# regression: quantizer-only control lane in stress mode
# ---------------------------------------------------------------------------


def test_control_identical_to_reference_fires_exact_zero_guard(monkeypatch):
    """Reds if a bypassed control lane reports 0 drift instead of raising."""
    _patch_prompt_cache(monkeypatch)
    with pytest.raises(ExactZeroError, match="control"):
        score_kv_config(
            FakeMethodModel(control_peak=0, control_gain=5.0),
            _kv_corpus(1, 4),
            model_id="m",
            method=FakeKVMethod(stock_like=True),
            control=True,
        )


def test_control_lane_measured_and_bundled_unchanged(monkeypatch):
    """Reds if the control lane leaks into the bundled metrics or measures the wrong pair."""
    _patch_prompt_cache(monkeypatch)
    model = FakeMethodModel(control_peak=2)
    report = score_kv_config(
        model,
        _kv_corpus(1, 4),
        model_id="m",
        method=FakeKVMethod(stock_like=True),
        control=True,
    )
    baseline = score_kv_config(
        model,
        _kv_corpus(1, 4),
        model_id="m",
        method=FakeKVMethod(stock_like=True),
        control=False,
    )
    assert report.kl == baseline.kl
    assert report.flip_rate == baseline.flip_rate
    # peak [5,0,0] vs [0,0,5]: KL = 5 * (p0 - p2) ≈ 4.90 nats (p = softmax([5,0,0]))
    assert math.isclose(report.control_kl.mean, 4.90, abs_tol=0.02)
    assert report.control_flip_rate == 1.0
    assert report.drift_footing == "bundled"


def test_converse_oracle_bundled_drifts_control_small_nonzero(monkeypatch):
    """Reds if control metrics mirror the bundled lane instead of their own forward."""
    _patch_prompt_cache(monkeypatch)
    model = FakeMethodModel(control_peak=0, control_gain=4.0)  # same argmax, small KL
    report = score_kv_config(
        model,
        _kv_corpus(1, 4),
        model_id="m",
        method=FakeKVMethod(stock_like=True),
        control=True,
    )
    assert math.isclose(report.kl.mean, 4.90, abs_tol=0.02)
    import numpy as np

    p = np.exp([5.0, 0, 0])
    p /= p.sum()
    q = np.exp([4.0, 0, 0])
    q /= q.sum()
    expected = float((p * np.log(p / q)).sum())  # ≈ 0.00929
    assert math.isclose(report.control_kl.mean, expected, rel_tol=1e-4)
    assert report.control_flip_rate == 0.0  # argmax unchanged -> flips 0, KL > 0 -> no guard


def test_control_rejected_for_methods_without_a_control():
    """Reds if --control silently no-ops on an adapter method."""
    with pytest.raises(CompareConfigError, match="already quantizer-only"):
        score_kv_config(
            FakeMethodModel(),
            _kv_corpus(1, 4),
            model_id="m",
            method=FakeKVMethod(),
            control=True,
        )


# ---------------------------------------------------------------------------
# regression: control lane composed with deployment mode
# ---------------------------------------------------------------------------


def _corpus_from_chunks(chunks: list[mx.array]) -> Corpus:
    """Build a Corpus from EXACT chunk arrays -- no `% vocab` transform.

    Unlike ``_kv_corpus`` (which mods every id by 3 to stay under FakeMethodModel's default
    vocab_size=3), this helper hands the chunks through unchanged. Needed whenever a test's fake
    model keys its behavior off the literal token id (e.g. the position-keyed control-lane
    sentinel, which reads ``token_id % 2`` on the real input values).
    """
    declared_len = int(chunks[0].size) if chunks else 0
    total_tokens = sum(int(c.size) for c in chunks)
    prov = CorpusProvenance(
        "x", "test", "org/m", declared_len, declared_len, "none", "drop", "raw", total_tokens
    )
    return Corpus(chunks=tuple(chunks), provenance=prov)


def test_control_deployment_covers_exactly_the_post_boundary_positions(monkeypatch):
    """Reds if the deployment control lane is mis-sliced or mis-aligned by even one position."""
    import numpy as np

    _patch_prompt_cache(monkeypatch, n_layers=1)
    ids = mx.arange(6)  # sequential tokens 0..5 -> 5 scored positions, targets 1..5
    corpus = _corpus_from_chunks([ids])
    model = FakeMethodModel(control_gain=None)  # position-keyed control lane (see fake)
    # ids run 0..5; FakeMethodModel's default vocab_size=3 would otherwise trip the
    # out-of-vocab guard before scoring, which is irrelevant to what this test exercises
    # (the control lane's position slicing, not vocabulary validation).
    model.args.vocab_size = 6
    report = score_kv_config(
        model,
        corpus,
        model_id="m",
        method=FakeKVMethod(stock_like=True),
        quantize_start=2,
        control=True,
    )
    assert report.quantize_mode == "deployment"

    def _kl(gain: float) -> float:
        """First-principles KL([5,0,0,0,0,0] || [gain,0,0,0,0,0]) over vocab 6."""
        p = np.exp([5.0, 0, 0, 0, 0, 0])
        p /= p.sum()
        q = np.exp([gain, 0, 0, 0, 0, 0])
        q /= q.sum()
        return float((p * np.log(p / q)).sum())

    # control seg-2 inputs are tokens 2, 3, 4 -> gains 4.0, 4.5, 4.0
    expected = (_kl(4.0) + _kl(4.5) + _kl(4.0)) / 3
    assert math.isclose(report.control_kl.mean, expected, rel_tol=1e-4)


def test_control_multi_chunk_stress_aggregation(monkeypatch):
    """Reds if multi-chunk control aggregation drops or double-counts a chunk's arrays."""
    _patch_prompt_cache(monkeypatch)
    model = FakeMethodModel(control_peak=2)
    report = score_kv_config(
        model,
        _kv_corpus(2, 4),
        model_id="m",
        method=FakeKVMethod(stock_like=True),
        control=True,
    )
    assert math.isclose(report.control_kl.mean, 4.90, abs_tol=0.02)
    assert report.control_flip_rate == 1.0


def test_control_lane_nan_kl_is_refused(monkeypatch):
    """Bug: NaN control-lane KL skips the finite guard and is reported (and ranked) as a number."""
    from mlx_quant_fidelity.errors import NonFiniteMetricError

    _patch_prompt_cache(monkeypatch)
    with pytest.raises(NonFiniteMetricError, match="control"):
        score_kv_config(
            FakeMethodModel(control_peak=2, control_gain=float("nan")),
            _kv_corpus(1, 4),
            model_id="m",
            method=FakeKVMethod(stock_like=True),
            control=True,
        )


def test_score_kv_config_reports_chunk_progress(monkeypatch):
    """Reds if the chunk loop is silent, or emits every chunk (a 25-chunk run is 13 lines)."""
    _patch_kv_caches_divergent(monkeypatch)
    seen: list[str] = []
    score_kv_config(_FakeDivergentModel(), _kv_corpus(25), model_id="org/m", progress=seen.append)
    assert seen == [f"chunk {i}/25" for i in (2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 25)]


def test_score_kv_config_progress_every_chunk_when_few(monkeypatch):
    _patch_kv_caches_divergent(monkeypatch)
    seen: list[str] = []
    score_kv_config(_FakeDivergentModel(), _kv_corpus(3), model_id="org/m", progress=seen.append)
    assert seen == ["chunk 1/3", "chunk 2/3", "chunk 3/3"]


def test_score_kv_config_is_silent_without_progress(monkeypatch, capsys):
    _patch_kv_caches_divergent(monkeypatch)
    score_kv_config(_FakeDivergentModel(), _kv_corpus(3), model_id="org/m")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_custom_method_with_control_lane_reports_bundled_footing(monkeypatch):
    """Reds if drift_footing / the control lane key off the method NAME ('stock') rather than
    the presence of a control lane: a custom method with control_method is bundled."""
    _patch_prompt_cache(monkeypatch)
    report = score_kv_config(
        FakeMethodModel(control_peak=2),
        _kv_corpus(1, 4),
        model_id="m",
        method=FakeKVMethod(stock_like=True, name="custom"),
        control=True,
    )
    assert report.kv_method == "custom"
    assert report.drift_footing == "bundled"
    assert report.control_kl is not None


def test_custom_method_without_control_lane_reports_quantizer_only_footing(monkeypatch):
    _patch_prompt_cache(monkeypatch)
    report = score_kv_config(
        FakeMethodModel(),
        _kv_corpus(1, 4),
        model_id="m",
        method=FakeKVMethod(name="stock"),  # named stock but no control lane
    )
    assert report.drift_footing == "quantizer_only"


def test_measure_kv_fidelity_checks_availability_before_preload_and_load(monkeypatch):
    """Reds if ensure_available / bits validation run after preload_check (network) or load."""
    import mlx_lm

    from mlx_quant_fidelity.errors import MethodUnavailableError

    order: list[str] = []
    monkeypatch.setattr(
        kvmod,
        "preload_check",
        lambda m, r, *, allow_custom_code: order.append("preload") or PreloadResult({}, None),
    )
    monkeypatch.setattr(mlx_lm, "load", lambda *a, **k: order.append("load"))

    class _Unavailable(FakeKVMethod):
        def ensure_available(self):
            order.append("ensure_available")
            raise MethodUnavailableError("port missing")

    with pytest.raises(MethodUnavailableError):
        measure_kv_fidelity("any-model", method=_Unavailable())
    assert order == ["ensure_available"]


def test_report_provenance_n_tokens_matches_scored_chunks(monkeypatch):
    """Reds if max_chunks slices the chunks but the report keeps the full corpus token count."""
    _patch_prompt_cache(monkeypatch)
    report = score_kv_config(
        FakeMethodModel(),
        _kv_corpus(3, 4),  # provenance n_tokens = 12
        model_id="m",
        method=FakeKVMethod(),
        max_chunks=2,
    )
    assert report.n_chunks == 2
    assert report.corpus.n_tokens == 8


def test_report_provenance_untouched_when_max_chunks_does_not_slice(monkeypatch):
    _patch_prompt_cache(monkeypatch)
    corpus = _kv_corpus(2, 4)
    report = score_kv_config(
        FakeMethodModel(), corpus, model_id="m", method=FakeKVMethod(), max_chunks=5
    )
    assert report.corpus == corpus.provenance


def test_kv_rejects_single_token_chunk(monkeypatch):
    """Reds if a 1-token chunk (zero teacher-forced positions) reaches the scoring loop."""
    _patch_prompt_cache(monkeypatch)
    bad = Corpus(
        chunks=(mx.array([0, 1, 2, 0]), mx.array([1])),
        provenance=CorpusProvenance("x", "test", "org/m", 4, 4, "none", "drop", "raw", 5),
    )
    with pytest.raises(CorpusError, match="at least 2 tokens"):
        score_kv_config(FakeMethodModel(), bad, model_id="m", method=FakeKVMethod())


def test_deployment_converts_control_before_bundled():
    """Reds if the bundled conversion runs first: it mutates quant_cache in place, leaving the
    control lane nothing full-precision to replay."""
    from mlx_quant_fidelity.probes.kv import _score_chunk_deployment

    seen: list[str] = []

    class _OrderCheckingControl:
        name = "control"
        label = "control"

        def convert_prefix(self, fp_cache):
            seen.append("control")
            assert all(isinstance(c, FakeFullCache) for c in fp_cache), (
                "control lane saw an already-converted cache"
            )
            return [FakeControlCache() for _ in fp_cache]

    model = FakeMethodModel()
    ids = mx.array([0, 1, 2, 0, 1, 2])
    _score_chunk_deployment(
        model,
        ids,
        [FakeFullCache()],
        [FakeFullCache()],
        quantize_start=2,
        method=FakeKVMethod(),
        control_method=_OrderCheckingControl(),
    )
    assert seen == ["control"]


def test_kv_head_dim_gqa_divides_by_attention_heads_not_kv_heads():
    """Reds if the fallback divides hidden_size by num_key_value_heads (512, not 128)."""
    args = _Args(hidden_size=4096, num_attention_heads=32, num_key_value_heads=8)
    assert _kv_head_dim(_ModelWithArgs(args)) == 128


def test_resident_check_runs_even_when_vocab_is_underivable(monkeypatch):
    """Bug: an architecture with no derivable vocab_size returned the 'unchecked' warning
    before the resident-weights check, so a model bigger than the device still loaded."""
    _pin_caps(monkeypatch)
    _pin_device(monkeypatch)
    with pytest.raises(kvmod.LogitsBudgetError, match="does not fit"):
        kvmod._preflight_logits_budget(512, None, resident_bytes=30 * 1024**3)


def test_weights_alone_over_the_limit_say_the_model_does_not_fit(monkeypatch):
    """Bug: the refusal for a too-big model told the user to lower --chunk-length, which cannot
    help when the weights alone exceed the device."""
    _pin_caps(monkeypatch)
    _pin_device(monkeypatch)
    with pytest.raises(kvmod.LogitsBudgetError) as excinfo:
        kvmod._preflight_logits_budget(512, 32000, resident_bytes=30 * 1024**3)
    msg = str(excinfo.value)
    assert "does not fit" in msg
    assert "30.0 GiB" in msg
    assert "--chunk-length" not in msg


def test_model_resident_bytes_counts_a_shared_array_once():
    """Bug: tied weights (one array under two keys) are double-counted, refusing models that fit."""
    shared = mx.zeros((10,), dtype=mx.float32)

    class _M:
        def parameters(self):
            return {"embed": shared, "head": shared, "other": mx.zeros((2,), mx.float32)}

    assert kvmod.model_resident_bytes(_M()) == 10 * 4 + 2 * 4


def test_unknown_weight_size_is_a_report_warning(monkeypatch):
    """Bug: when the weight size cannot be read the memory gate silently drops the weights term."""
    _patch_kv_caches_divergent(monkeypatch)
    _pin_caps(monkeypatch)

    class _NoSizeModel(_FakeDivergentModel):
        def parameters(self):
            return {}

    report = score_kv_config(_NoSizeModel(), _kv_corpus(1), model_id="fake")
    assert any("weight size unknown" in w for w in report.warnings)

    # A model that does report weights carries no such warning.
    class _SizedModel(_FakeDivergentModel):
        def parameters(self):
            return {"w": mx.zeros((4,), mx.float32)}

    ok = score_kv_config(_SizedModel(), _kv_corpus(1), model_id="fake")
    assert not any("weight size unknown" in w for w in ok.warnings)


def test_kv_caches_count_against_the_working_set_not_the_wired_logits_budget(monkeypatch):
    """Bug: the KV caches are added to the 70%-of-wired budget, which refuses a plain Llama-3.2-3B
    run at window 2880 that passes both rules. That budget counts the paired logits and the
    method's and control's extra bytes. The working-set rule counts the same bytes plus the
    weights and the KV caches, and is the only one that counts those two."""
    _pin_caps(monkeypatch)  # 20 GiB wired -> 14.0 GiB logits budget
    _pin_device(monkeypatch)  # 24.96 GiB working set
    args = type(
        "A", (), {"num_hidden_layers": 28, "num_key_value_heads": 8, "head_dim": 128}
    )()  # Llama-3.2-3B
    ws, ctl, caches = kvmod._gate_extra_bytes(
        StockKVMethod(bits=4, group_size=64), None, window=2880, args=args, head_dim=128
    )
    assert ws == 0  # stock has no fetch-path working set
    assert ctl == 0  # no control lane
    assert (
        caches
        == 2 * 28 * 8 * 128 * 2 * 3072  # 2880 padded to the next multiple of 256
        + StockKVMethod(bits=4, group_size=64).bytes_per_token(
            n_layers=28, n_kv_heads=8, head_dim=128
        )
        * 2880
    )
    # 10 * 2879 * 128_256 * 4 = 14_769_960_960 bytes of logits leave 262_424_576 of the budget,
    # less than the caches need, so counting them there would refuse this run.
    assert caches > 262_424_576
    kvmod._preflight_logits_budget(  # must not raise: 13.8 GiB logits < 14.0 GiB budget
        2880,
        128256,
        method_ws_bytes=ws,
        control_bytes=ctl,
        cache_bytes=caches,
        resident_bytes=int(1.8e9),
    )


def _eval_spy(monkeypatch, events, params):
    """Record 'eval-params' when mx.eval receives the model's parameter tree, then delegate."""
    real_eval = mx.eval

    def spy(*args):
        if any(a is params for a in args):
            events.append("eval-params")
        return real_eval(*args)

    monkeypatch.setattr(kvmod.mx, "eval", spy)


def test_weights_are_materialized_after_the_gate_and_before_the_first_forward(monkeypatch):
    """Bug: with lazy loading the first weight read happened inside scoring (for a hybrid model,
    inside the partial-coverage smoke forward, whose catch-all relabels a corrupt shard as a
    mixed-cache failure). The weights must be read right after the memory gate passes."""
    _patch_kv_caches_divergent(monkeypatch)
    _pin_caps(monkeypatch)
    events: list[str] = []
    params = {"w": mx.zeros((4,), mx.float32)}

    class _Model(_FakeDivergentModel):
        def parameters(self):
            return params

        def __call__(self, *args, **kwargs):
            events.append("forward")
            return super().__call__(*args, **kwargs)

    _eval_spy(monkeypatch, events, params)
    score_kv_config(_Model(), _kv_corpus(1), model_id="fake")
    assert "eval-params" in events
    assert "forward" in events
    assert events.index("eval-params") < events.index("forward")


def test_weights_are_not_materialized_when_the_gate_refuses(monkeypatch):
    """Bug: materializing before the gate would load the weights the gate exists to refuse."""
    _patch_kv_caches_divergent(monkeypatch)
    _pin_caps(monkeypatch)
    events: list[str] = []
    params = {"w": mx.zeros((4,), mx.float32)}

    class _Huge(_FakeDivergentModel):
        def parameters(self):
            return params

    monkeypatch.setattr(kvmod, "model_resident_bytes", lambda model: 30 * 1024**3)
    _eval_spy(monkeypatch, events, params)
    with pytest.raises(kvmod.LogitsBudgetError, match="does not fit"):
        score_kv_config(_Huge(), _kv_corpus(1), model_id="fake")
    assert "eval-params" not in events


# ---------------------------------------------------------------------------
# TurboQuant on MLA caches: the kernels only ever get a width the gate saw
# ---------------------------------------------------------------------------

_V2_ARGS = {
    "model_type": "deepseek_v2",
    "hidden_size": 2048,
    "num_attention_heads": 16,
    "num_key_value_heads": 16,
    "vocab_size": 4,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,
    "kv_lora_rank": 512,
}
_TURBOQUANT_METHODS = [
    pytest.param(TurboQuantKVMethod(bits=4), id="turboquant"),
    pytest.param(TurboQuantVOnlyKVMethod(v_bits=4), id="turboquant-vonly"),
]


class _WidthsForwardModel:
    """One layer that hands its cache K and V at stated widths, as mlx-lm's attentions do
    (deepseek_v2.py:230). Logits depend on what the cache returns, so a lossy cache shows up."""

    def __init__(self, args, *, k_width=192, v_width=128):
        self.args = args
        self.k_width = k_width
        self.v_width = v_width

    def make_cache(self):
        return [KVCache()]

    def __call__(self, inp, cache=None):
        length = inp.shape[1]
        out = mx.zeros((1, length, 4))
        out[:, :, 0] = 5.0
        if cache is not None:
            keys = mx.sin(mx.arange(length * self.k_width) * 0.37)
            values = mx.sin(mx.arange(length * self.v_width) * 0.73)
            _, fetched = cache[0].update_and_fetch(
                keys.reshape(1, 1, length, self.k_width).astype(mx.float16),
                values.reshape(1, 1, length, self.v_width).astype(mx.float16),
            )
            out[:, :, 1] = 8.0 * mx.mean(mx.abs(fetched[:, :, -length:, :]), axis=(1, 3))
        return out


class _NoRunModel:
    """Fails loudly if a refused method got as far as a cache, a forward or a weight read."""

    def __init__(self, args):
        self.args = args

    def make_cache(self):
        raise AssertionError("a cache was built before the refusal")

    def parameters(self):
        raise AssertionError("the weights were read before the refusal")

    def __call__(self, inp, cache=None):
        raise AssertionError("a forward ran before the refusal")


def _no_field(name):
    return _Args(**{k: v for k, v in _V2_ARGS.items() if k != name})


def _kimi_k25_args(nest):
    """kimi_k25's ModelArgs: every width under text_config (kimi_k25.py:17-23), dict or object."""
    text = {k: v for k, v in _V2_ARGS.items() if k != "model_type"}
    return _Args(model_type="kimi_k25", text_config=nest(text))


def test_kv_layout_reads_flat_and_nested_args():
    """Bug: the resolver misses text_config, so a wrapper model reads as having no MLA fields."""
    flat = kvmod._kv_layout(_ModelWithArgs(_Args(**_V2_ARGS)))
    assert flat == KVLayout(k_dim=192, v_dim=128, modelled=True, n_heads=16)
    v3 = kvmod._kv_layout(_ModelWithArgs(_Args(**{**_V2_ARGS, "model_type": "deepseek_v3"})))
    assert v3.modelled is False
    assert kvmod._kv_layout(_ModelWithArgs(_kimi_k25_args(dict))).modelled is False
    no_args = kvmod._kv_layout(object())
    assert no_args == KVLayout(k_dim=None, v_dim=None, modelled=True)


def test_kv_layout_goes_by_the_outer_model_type():
    """Bug: a nested model_type picks the expanded rule, though only the outer one says what runs
    and what the refusal message reports."""
    wrapper = _ModelWithArgs(_Args(model_type="wrapper", text_config=dict(_V2_ARGS)))
    assert kvmod._kv_layout(wrapper).modelled is False
    no_outer_type = _ModelWithArgs(_Args(text_config=dict(_V2_ARGS)))
    assert kvmod._kv_layout(no_outer_type).modelled is False


def test_score_refuses_turboquant_on_deepseek_v2_naming_192_before_anything_runs():
    """Bug: the gate sees hidden//heads = 128 and K 192 reaches fused_quantize."""
    with pytest.raises(CacheNotQuantizableError) as excinfo:
        score_kv_config(
            _NoRunModel(_Args(**_V2_ARGS)),
            _kv_corpus(1),
            model_id="org/v2",
            method=TurboQuantKVMethod(bits=4),
        )
    assert "192" in str(excinfo.value)
    assert "deepseek_v2" in str(excinfo.value)


def test_score_allows_vonly_on_deepseek_v2(monkeypatch):
    """Bug: V-only is refused on K, which it keeps in plain fp16, though V 128 is fit."""
    install_fake_port(monkeypatch)
    report = score_kv_config(
        _WidthsForwardModel(_Args(**_V2_ARGS)),
        _kv_corpus(1),
        model_id="org/v2",
        method=TurboQuantVOnlyKVMethod(v_bits=4),
    )
    assert report.kv_method == "turboquant-vonly"
    assert report.kl.mean > 0


# Full DeepSeek-V2's geometry: hidden 5120 over 128 heads is 40, which is no cached width.
_V2_FULL_ARGS = {
    **_V2_ARGS,
    "hidden_size": 5120,
    "num_attention_heads": 128,
    "num_key_value_heads": 128,
}


def test_score_allows_vonly_when_hidden_over_heads_is_unfit(monkeypatch):
    """Bug: `check` still gates hidden//heads = 40 after the layout gate passed V 128, so V-only
    is refused on full DeepSeek-V2 with a spurious head_dim=40."""
    install_fake_port(monkeypatch)
    report = score_kv_config(
        _WidthsForwardModel(_Args(**_V2_FULL_ARGS)),
        _kv_corpus(1),
        model_id="org/v2",
        method=TurboQuantVOnlyKVMethod(v_bits=4),
    )
    assert report.kv_method == "turboquant-vonly"


def test_score_refuses_uniform_on_the_key_width_not_hidden_over_heads():
    """Bug: the layout gate is dropped or runs after `check`, so uniform is refused on
    hidden//heads = 40 instead of the cached key width 192."""
    with pytest.raises(CacheNotQuantizableError) as excinfo:
        score_kv_config(
            _NoRunModel(_Args(**_V2_FULL_ARGS)),
            _kv_corpus(1),
            model_id="org/v2",
            method=TurboQuantKVMethod(bits=4),
        )
    assert "key width=192" in str(excinfo.value)
    assert "head_dim=40" not in str(excinfo.value)


def test_score_layout_gate_runs_before_the_head_dim_check():
    """Bug: `check` runs first, so an unmodelled MLA layout whose hidden//heads is unfit (96) is
    refused on head_dim=96 rather than on widths the config cannot state."""
    args = _Args(
        **{**_V2_ARGS, "model_type": "deepseek_v3", "hidden_size": 768, "num_attention_heads": 8}
    )
    with pytest.raises(CacheNotQuantizableError) as excinfo:
        score_kv_config(
            _NoRunModel(args), _kv_corpus(1), model_id="org/v3", method=TurboQuantKVMethod(bits=4)
        )
    assert "cannot be read from its config" in str(excinfo.value)
    assert "head_dim=96" not in str(excinfo.value)


@pytest.mark.parametrize("method", _TURBOQUANT_METHODS)
@pytest.mark.parametrize(
    "args",
    [
        pytest.param(_Args(**{**_V2_ARGS, "model_type": "deepseek_v3"}), id="deepseek_v3-flat"),
        pytest.param(_kimi_k25_args(dict), id="kimi_k25-text_config-dict"),
        pytest.param(_kimi_k25_args(lambda text: _Args(**text)), id="kimi_k25-text_config-object"),
        pytest.param(_no_field("qk_rope_head_dim"), id="deepseek_v2-missing-qk_rope"),
    ],
)
def test_score_refuses_both_turboquant_methods_on_unmodelled_layouts(args, method):
    """Bug: a latent cache (K 512 on mlx-lm's default) or a partial config reaches the kernels."""
    with pytest.raises(CacheNotQuantizableError, match="cannot be read from its config"):
        score_kv_config(_NoRunModel(args), _kv_corpus(1), model_id="org/m", method=method)


@pytest.mark.parametrize("method", _TURBOQUANT_METHODS)
def test_score_llama_shape_runs_both_turboquant_methods(monkeypatch, method):
    """Bug: the new gate refuses a K == V model, whose behaviour must not change."""
    install_fake_port(monkeypatch)
    args = _Args(
        model_type="llama",
        hidden_size=512,
        num_attention_heads=8,
        num_key_value_heads=8,
        vocab_size=4,
    )
    model = _WidthsForwardModel(args, k_width=64, v_width=64)
    report = score_kv_config(model, _kv_corpus(1), model_id="org/m", method=method)
    assert report.kv_method == method.name
    assert report.kl.mean > 0


@pytest.mark.parametrize("method", _TURBOQUANT_METHODS)
@pytest.mark.parametrize(("hidden", "width"), [(768, 96), (4096, 512)], ids=["not-pow2", "over256"])
def test_score_llama_shape_keeps_the_head_dim_gate(method, hidden, width):
    """Bug: the helper replaces the existing gate instead of sitting in front of it."""
    args = _Args(model_type="llama", hidden_size=hidden, num_attention_heads=8, vocab_size=4)
    with pytest.raises(CacheNotQuantizableError, match=f"head_dim={width}"):
        score_kv_config(_NoRunModel(args), _kv_corpus(1), model_id="org/m", method=method)


@pytest.mark.parametrize("model_type", ["deepseek_v2", "deepseek_v3"])
def test_score_stock_is_not_refused_on_mla_args(monkeypatch, model_type):
    """Bug: the helper refuses stock on an MLA model; today's path decides that in its smoke."""
    _patch_kv_caches_divergent(monkeypatch)
    model = _FakeDivergentModel()
    for name, value in _V2_ARGS.items():
        setattr(model.args, name, value)
    model.args.model_type = model_type
    model.args.head_dim = None
    report = score_kv_config(
        model, _kv_corpus(2), model_id="org/m", method=StockKVMethod(bits=4, group_size=64)
    )
    assert report.kv_method == "stock"


@pytest.mark.parametrize("model_type", ["deepseek_v2", "deepseek_v3"])
def test_score_affine_is_not_refused_on_mla_args(model_type):
    """Bug: the helper refuses affine, the one method the stock refusal points at."""
    model = _WidthsForwardModel(_Args(**{**_V2_ARGS, "model_type": model_type}))
    report = score_kv_config(
        model, _kv_corpus(1), model_id="org/m", method=AffineKVMethod(k_bits=8, v_bits=4)
    )
    assert report.kv_method == "affine"


def test_compare_kv_takes_the_same_refusal_path(monkeypatch, tmp_path):
    """Bug: `compare kv` has a route to the kernels that skips the layout gate. Only the load is
    faked; compare_kv_fidelity and score_kv_config are the real ones. The refused config is a
    failed row, the run continues with the config the layout allows."""
    install_fake_port(monkeypatch)
    model = _WidthsForwardModel(_Args(**_V2_ARGS))
    monkeypatch.setattr(cmp, "install_memory_caps", lambda: (0, 0))
    monkeypatch.setattr(
        cmp, "preload_check", lambda model, revision, *, allow_custom_code: PreloadResult({}, None)
    )
    monkeypatch.setattr(cmp, "_load_model", lambda model_id, revision, **_: (model, object()))
    monkeypatch.setattr(
        cmp, "_load_corpus_for_kv", lambda tok, model_id, max_chunks, *, chunk_length: _kv_corpus(1)
    )
    report = cmp.compare_kv_fidelity(
        "org/v2",
        [TurboQuantKVMethod(bits=4), TurboQuantVOnlyKVMethod(v_bits=4)],
        artifacts_dir=tmp_path,
    )
    by_label = {r.label: r for r in report.results}
    assert by_label["turboquant:4"].status == "failed"
    assert by_label["turboquant:4"].error_type == "CacheNotQuantizableError"
    assert "192" in by_label["turboquant:4"].message
    assert by_label["turboquant-vonly:4"].status == "ok"


def test_compare_kv_schema_5_turboquant_partial_no_longer_replays(monkeypatch, tmp_path):
    """Bug: a partial written before the layout gate resumes without passing it, so a number
    measured at a width the gate never saw is still ranked. Everything in the seeded identity
    matches this run except the literal schema version."""
    install_fake_port(monkeypatch)
    model = _WidthsForwardModel(_Args(**_V2_ARGS))
    monkeypatch.setattr(cmp, "install_memory_caps", lambda: (0, 0))
    monkeypatch.setattr(
        cmp, "preload_check", lambda model, revision, *, allow_custom_code: PreloadResult({}, None)
    )
    monkeypatch.setattr(cmp, "_load_model", lambda model_id, revision, **_: (model, object()))
    monkeypatch.setattr(
        cmp, "_load_corpus_for_kv", lambda tok, model_id, max_chunks, *, chunk_length: _kv_corpus(1)
    )
    method = TurboQuantKVMethod(bits=4)
    identity = kv_run_identity(
        model_id="org/v2",
        model_revision=None,
        method_name=method.name,
        params=dict(method.params),
        method_provenance=dict(method.provenance()),
        quantize_start=0,
        max_chunks=None,
        chunk_length=512,
    )
    seeded = make_fid_report(
        model_id="org/v2",
        kv_bits=None,
        kv_group_size=None,
        kv_method=method.name,
        kv_method_params=dict(method.params),
        kv_method_provenance=dict(method.provenance()),
    )
    (tmp_path / "turboquant_4.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "report": dataclasses.asdict(seeded),
                "cost": 22032,
                "ranked_kl": 0.02,
                "ranked_verdict": "marginal",
                "ranked_footing": "quantizer_only",
                "run_identity": {**identity, "schema_version": 5},
            }
        )
    )
    report = cmp.compare_kv_fidelity(
        "org/v2", [method, TurboQuantVOnlyKVMethod(v_bits=4)], artifacts_dir=tmp_path
    )
    row = next(r for r in report.results if r.label == "turboquant:4")
    assert row.status == "failed"
    assert row.error_type == "CacheNotQuantizableError"
    assert "192" in row.message
    assert "turboquant:4" not in report.frontier


# ---------------------------------------------------------------------------
# K and V widths on the loaded path: memory gate, analytic note, unmodelled layouts
# ---------------------------------------------------------------------------

# DeepSeek-V2-Lite's args, with the layer count the memory gate reads.
_V2_GATE_ARGS = {**_V2_ARGS, "num_hidden_layers": 27}
_NOT_COVERED_V3 = (
    "this model's cache layout ('deepseek_v3') is not covered by the analytic cost, so no cost "
    "is computed; measured_kv_bytes_per_token is the stored figure."
)


def test_kv_head_dim_is_the_key_width_on_deepseek_v2():
    """Bug: _kv_head_dim keeps hidden // heads = 2048 // 16 = 128 on deepseek_v2, so the memory
    gate and the loaded-path cost count K at 128 instead of the cached 128 + 64 = 192."""
    assert _kv_head_dim(_ModelWithArgs(_Args(**_V2_ARGS))) == 192


def test_kv_head_dim_keeps_hidden_over_heads_on_an_unmodelled_layout():
    """Bug: an unmodelled layout gets None from _kv_head_dim, so the memory gate loses its KV
    figures (it degrades to 0) on exactly the models whose cache it cannot state."""
    assert _kv_head_dim(_ModelWithArgs(_Args(**{**_V2_ARGS, "model_type": "deepseek_v3"}))) == 128


@pytest.mark.parametrize(
    ("quantize_start", "expected"),
    [(0, 181_370_880), (1, 322_928_640)],
    ids=["stress", "deployment"],
)
def test_gate_extra_bytes_counts_k_and_v_at_their_widths(quantize_start, expected):
    """Bug: the fp16 reference cache is sized at 2·K (or the stored cache at V = K), so a K 192 /
    V 128 model is gated on the wrong figure. By hand, 27·16 = 432:
    fp16 cache 432·(192+128)·2 B·512 = 141_557_760; stock 4:64 stores 432·320·0.5625 = 77760
    B/token, ·512 = 39_813_120. Stress holds one fp16 cache, deployment two."""
    ws, ctl, caches = kvmod._gate_extra_bytes(
        StockKVMethod(bits=4, group_size=64),
        None,
        window=512,
        args=_Args(**_V2_GATE_ARGS),
        head_dim=192,
        v_dim=128,
        quantize_start=quantize_start,
    )
    assert (ws, ctl, caches) == (0, 0, expected)


def test_gate_extra_bytes_counts_both_widths_in_the_control_lane():
    """Bug: the control method is sized without v_dim, so V is counted at 192. Affine 4/4 g64:
    stored 432·320·0.5625·512 = 39_813_120 plus working set 432·512·320·2 = 141_557_760."""
    _, ctl, _ = kvmod._gate_extra_bytes(
        StockKVMethod(bits=4, group_size=64),
        AffineKVMethod(k_bits=4, v_bits=4),
        window=512,
        args=_Args(**_V2_GATE_ARGS),
        head_dim=192,
        v_dim=128,
    )
    assert ctl == 181_370_880


class _WidthAwareMethod(FakeKVMethod):
    """FakeKVMethod with the ``v_dim`` keyword. Its analytic figure is 36 B per 320 cached
    elements per layer, so on the two fake layers it equals the measured 72 B/token only when it
    is asked for K 192 and V 128 (K + V = 320); ``analytic`` overrides it with a fixed figure."""

    def __init__(self, *, analytic=None):
        super().__init__()
        self._analytic = analytic

    def check(self, *, head_dim, model_type, v_dim=None):
        self.calls.append("check")
        return []

    def bytes_per_token(self, *, n_layers, n_kv_heads, head_dim, v_dim=None):
        if self._analytic is not None:
            return self._analytic
        return n_layers * (head_dim + (head_dim if v_dim is None else v_dim)) * 36 // 320

    def working_set_bytes(self, *, window, n_layers, n_kv_heads, head_dim, dtype_bytes, v_dim=None):
        return 0


def _mla_method_model(model_type):
    """FakeMethodModel carrying DeepSeek-V2-Lite's MLA args under ``model_type``."""
    model = FakeMethodModel(kv_heads=2)
    for name in ("qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "kv_lora_rank"):
        setattr(model.args, name, _V2_ARGS[name])
    model.args.model_type = model_type
    model.args.head_dim = None
    model.args.hidden_size = 2048
    model.args.num_attention_heads = 16
    return model


def test_analytic_note_silent_when_formula_matches_on_k_ne_v(monkeypatch):
    """Bug: the seam asks for the analytic figure at hidden // heads or without v_dim (V counted
    at K's width), so a method whose formula is right on K 192 / V 128 is reported as differing.
    Asked correctly it gives 2·320·36/320 = 72, the measured figure."""
    _patch_prompt_cache(monkeypatch)
    report = score_kv_config(
        _mla_method_model("deepseek_v2"),
        _kv_corpus(1, 4),
        model_id="org/v2",
        method=_WidthAwareMethod(),
    )
    assert report.measured_kv_bytes_per_token == 72
    assert not any("differs from the analytic" in w for w in report.warnings)


def test_analytic_note_names_width_and_dtype(monkeypatch):
    """Bug: the note still blames only the scale/bias dtype, though a K or V width the config
    does not state is the other cause it cannot tell apart."""
    _patch_prompt_cache(monkeypatch)
    report = score_kv_config(
        _mla_method_model("deepseek_v2"),
        _kv_corpus(1, 4),
        model_id="org/v2",
        method=_WidthAwareMethod(analytic=200),
    )
    assert (
        "measured KV bytes/token 72 differs from the analytic 200 for method 'fake' (ranking uses "
        "the analytic figure; a K or V width the model's config does not state, or a scale/bias "
        "dtype other than fp16/bf16, is the usual cause)."
    ) in report.warnings


def test_latent_layout_reports_no_cost_note_and_no_working_set(monkeypatch):
    """Bug: a deepseek_v3 latent cache is costed at hidden // heads = 128, so the report blames a
    dtype for a gap its own formula made and states a working set for widths it cannot know."""
    _patch_prompt_cache(monkeypatch)
    report = score_kv_config(
        _mla_method_model("deepseek_v3"), _kv_corpus(1, 4), model_id="org/v3", method=FakeKVMethod()
    )
    assert report.measured_kv_bytes_per_token == 72
    assert not any("differs" in w for w in report.warnings)
    assert [w for w in report.warnings if "not covered" in w] == [_NOT_COVERED_V3]
    assert report.working_set_bytes_per_token is None


def test_latent_layout_without_a_measured_figure_has_no_not_covered_note(monkeypatch):
    """Bug: the not-covered note is added whenever the layout is unmodelled, though a run that
    measured nothing has no stored figure for it to point at."""
    _patch_prompt_cache(monkeypatch)
    report = score_kv_config(
        _mla_method_model("deepseek_v3"),
        _kv_corpus(1, 4),
        model_id="org/v3",
        method=_NoOffsetMethod(),
    )
    assert report.measured_kv_bytes_per_token is None
    assert not any("not covered" in w for w in report.warnings)


def test_stock_on_a_latent_layout_does_not_gate_hidden_over_heads(monkeypatch):
    """Bug: `check` gates hidden // heads = 128 on a latent cache, a width the cache does not
    hold, and reports the group size as verified. It must say the width is unverified."""
    _patch_kv_caches_divergent(monkeypatch)
    model = _FakeDivergentModel()
    for name, value in _V2_ARGS.items():
        setattr(model.args, name, value)
    model.args.model_type = "deepseek_v3"
    model.args.head_dim = None
    report = score_kv_config(
        model, _kv_corpus(2), model_id="org/m", method=StockKVMethod(bits=4, group_size=64)
    )
    assert any("compatibility unverified for 'deepseek_v3'" in w for w in report.warnings)


def test_old_signature_method_runs_on_symmetric_model(monkeypatch):
    """Bug: the seam always passes v_dim (even v_dim=None or v_dim=head_dim), so a third-party
    method written against the older signature raises TypeError on a K == V model."""
    _patch_prompt_cache(monkeypatch)
    report = score_kv_config(
        FakeMethodModel(kv_heads=2), _kv_corpus(1, 4), model_id="org/m", method=FakeKVMethod()
    )
    assert report.kv_method == "fake"
    assert report.working_set_bytes_per_token == 0
    assert any("differs from the analytic 200" in w for w in report.warnings)


def test_old_signature_method_runs_on_an_expanded_type_with_equal_widths(monkeypatch):
    """Bug: on deepseek_v2 with K = 128 + 64 = 192 and V = 192, the check call or the report's
    cost and working-set calls hand v_dim=192 to a method with the old signature (the key width
    is not compared, so K == V reads as a split layout), and the run dies with TypeError.
    By hand: the fake's analytic figure is 100 B · 2 layers = 200 against the measured 72."""
    _patch_prompt_cache(monkeypatch)
    model = _mla_method_model("deepseek_v2")
    model.args.v_head_dim = 192
    report = score_kv_config(model, _kv_corpus(1, 4), model_id="org/v2", method=FakeKVMethod())
    assert report.kv_method == "fake"
    assert report.measured_kv_bytes_per_token == 72
    assert report.working_set_bytes_per_token == 0
    assert any("differs from the analytic 200" in w for w in report.warnings)


def test_score_gate_counts_the_value_width_on_deepseek_v2(monkeypatch):
    """Bug: score_kv_config hands the memory gate no value width, so V is counted at K's 192 and
    a run that fits is refused. Window 4 pads to one 256-token block; 27 layers · 16 KV heads =
    432. K 192 / V 128: fp16 cache 432·320·2 B·256 = 70_778_880, plus stock 4:64's stored
    77760 B/token · 4 = 311_040, is 71_089_920. V at 192: 432·384·2·256 = 84_934_656 plus
    93312 · 4 = 373_248 is 85_307_904. The working set below leaves 78_000_000 B past the 2 GiB
    headroom, between the two (the paired logits at vocab 4 are 7·3·4·4 = 336 B)."""
    _pin_caps(monkeypatch)
    monkeypatch.setattr(kvmod, "_max_working_set_bytes", lambda: 2 * 1024**3 + 78_000_000)
    _patch_kv_caches_divergent(monkeypatch)
    model = _FakeDivergentModel()
    for name, value in _V2_GATE_ARGS.items():
        setattr(model.args, name, value)
    model.args.head_dim = None
    report = score_kv_config(
        model, _kv_corpus(2), model_id="org/v2", method=StockKVMethod(bits=4, group_size=64)
    )
    assert report.kv_method == "stock"


class _WidthWorkingSetMethod(_WidthAwareMethod):
    """A working set of one element per cached K and V column per token: ``window·(K + V)``."""

    def working_set_bytes(self, *, window, n_layers, n_kv_heads, head_dim, dtype_bytes, v_dim=None):
        return window * (head_dim + (head_dim if v_dim is None else v_dim))


def test_report_working_set_counts_the_value_width_on_deepseek_v2(monkeypatch):
    """Bug: the report asks the method for its working set without v_dim, so V is counted at
    K's 192 and working_set_bytes_per_token is 192 + 192 = 384 instead of 192 + 128 = 320 (on
    the committed affine:8:4 row that would publish 331.8 KB instead of 276.5 KB)."""
    _patch_prompt_cache(monkeypatch)
    report = score_kv_config(
        _mla_method_model("deepseek_v2"),
        _kv_corpus(1, 4),
        model_id="org/v2",
        method=_WidthWorkingSetMethod(),
    )
    assert report.working_set_bytes_per_token == 320


class _FakeRealCacheModel(_FakeDivergentModel):
    """_FakeDivergentModel that fills the real mlx-lm caches it is given: 2 layers, 2 KV heads,
    head_dim 64, float16."""

    def __init__(self):
        super().__init__()
        self.args.num_key_value_heads = 2
        self.layers = [object(), object()]

    def __call__(self, inp, cache=None):
        kv = mx.zeros((1, 2, inp.shape[1], 64), dtype=mx.float16)
        for layer in cache:
            layer.update_and_fetch(kv, kv)
        return super().__call__(inp, cache=cache)


@pytest.mark.parametrize("chunk_length", [300, 512])
def test_stock_report_on_real_caches_has_no_false_bytes_note(chunk_length):
    """Bug: the measured bytes include the unused tail of the cache buffer (299 or 511 stored
    tokens in a 512-token buffer), so a stock report says they differ from the analytic cost.

    By hand: a 64-wide row at 4 bits is 32 B + 4 B of fp16 scale and bias = 36 B; K and V,
    2 heads, 2 layers: 36 * 2 * 2 * 2 = 288 B/token.
    """
    report = score_kv_config(
        _FakeRealCacheModel(),
        _kv_corpus(1, chunk_length),
        model_id="org/m",
        method=StockKVMethod(bits=4, group_size=64),
    )
    assert [w for w in report.warnings if "differs from the analytic" in w] == []
    assert report.measured_kv_bytes_per_token == 288


# ---------------------------------------------------------------------------
# a corpus whose declared length is shorter than its chunks
# ---------------------------------------------------------------------------


class _CountingModel(_FakeDivergentModel):
    """Counts its forwards."""

    forwards = 0

    def __call__(self, inp, cache=None):
        self.forwards += 1
        return super().__call__(inp, cache=cache)


def _declared(declared, *lengths):
    """A corpus of chunks of those lengths whose provenance declares ``declared``."""
    chunks = tuple(mx.arange(length) % 3 for length in lengths)
    prov = CorpusProvenance(
        "x", "test", "org/m", declared, declared, "none", "keep", "raw", sum(lengths)
    )
    return Corpus(chunks=chunks, provenance=prov)


def test_kv_refuses_a_chunk_longer_than_declared(monkeypatch):
    """Bug: the memory check counts the declared 4 tokens and the run scores chunks of 6."""
    _patch_kv_caches_divergent(monkeypatch)
    _pin_caps(monkeypatch)
    model = _CountingModel()
    with pytest.raises(CorpusError) as refusal:
        score_kv_config(model, _declared(4, 4, 6, 5), model_id="org/m")
    assert str(refusal.value) == (
        "the longest corpus chunk to score has 6 tokens, but corpus.provenance.chunk_length "
        "declares 4. The memory check counts the declared length: declare 6, or pass shorter "
        "chunks."
    )
    assert model.forwards == 0


def test_kv_checks_the_declared_length_before_the_memory(monkeypatch):
    """Bug: the refusal comes after the memory check, which advises on a window that is wrong.
    At a vocabulary of 128,256 the declared 4096 tokens are over the budget as well."""
    _pin_caps(monkeypatch)
    model = _CountingModel()
    model.args.vocab_size = 128_256
    with pytest.raises(CorpusError) as refusal:
        score_kv_config(model, _declared(4096, 4097), model_id="org/m")
    assert refusal.type is CorpusError  # the memory check raises a subclass
    assert model.forwards == 0


@pytest.mark.parametrize("declared", [0, np.int64(4)])
def test_kv_compares_every_declared_integer(monkeypatch, declared):
    """Bug: a zero or a numpy length is taken for no declaration, and the run goes on."""
    _patch_kv_caches_divergent(monkeypatch)
    _pin_caps(monkeypatch)
    with pytest.raises(CorpusError, match="longest corpus chunk to score has 5 tokens"):
        score_kv_config(_FakeDivergentModel(), _declared(declared, 5), model_id="org/m")


@pytest.mark.parametrize(
    ("declared", "found"),
    [
        (4.0, 5),
        (float("nan"), 5),
        (decimal.Decimal(4), 5),
        (decimal.Decimal("NaN"), 5),
        ("4", 5),
        (np.float16(2048), 2049),  # 2049 rounds to 2048 at half precision and compares equal
    ],
)
def test_kv_refuses_a_declared_length_that_is_no_integer(monkeypatch, declared, found):
    """Bug: the length is compared in its own type, so a longer chunk passes or the comparison
    itself fails."""
    _patch_kv_caches_divergent(monkeypatch)
    _pin_caps(monkeypatch)
    with pytest.raises(CorpusError, match="declare a whole number") as refusal:
        score_kv_config(_FakeDivergentModel(), _declared(declared, found), model_id="org/m")
    assert repr(declared) in str(refusal.value)


def test_kv_budget_counts_a_numpy_length_without_overflow(monkeypatch):
    """Bug: 10 * 4095 * 128,256 * 4 = 21,008,332,800 bytes wrap round to a negative int32, and
    the window passes the 14 GiB budget."""
    _patch_kv_caches_divergent(monkeypatch)
    _pin_caps(monkeypatch)
    model = _CountingModel()
    model.args.vocab_size = 128_256
    with pytest.raises(kvmod.LogitsBudgetError, match=r"19\.6 GiB per chunk"):
        score_kv_config(model, _declared(np.int32(4096), 4), model_id="org/m")
    assert model.forwards == 0


@pytest.mark.parametrize("declared", [4096, np.int64(4096)])
def test_kv_counts_the_same_cache_bytes_for_a_numpy_length(monkeypatch, declared):
    """Bug: a numpy length counts no KV cache. The logits, 10 * 4095 * 32,000 * 4 =
    5,241,600,000 bytes, fit the 8 GiB limit alone. With the fp16 cache, 2 * 40 * 40 * 128 * 2 *
    4096 = 3,355,443,200, and the 4-bit one, 2 * 40 * 40 * 72 * 4096 = 943,718,400, they are
    8.9 GiB."""
    _patch_kv_caches_divergent(monkeypatch)
    _pin_caps(monkeypatch)
    _pin_device(monkeypatch, max_ws_gib=10)
    model = _FakeDivergentModel(head_dim=128)
    model.args.vocab_size = 32_000
    model.args.num_hidden_layers = model.args.num_key_value_heads = 40
    with pytest.raises(kvmod.LogitsBudgetError, match=r"per-chunk working set 8\.9 GiB"):
        score_kv_config(model, _declared(declared, 4), model_id="org/m")


@pytest.mark.parametrize(
    ("found", "advice"),
    [
        (4095, "declare 4095, or pass shorter chunks."),
        (4096, "declare 4096, or pass shorter chunks."),
        (4097, "pass chunks of at most 4096 tokens and declare their length."),
    ],
)
def test_kv_advises_no_length_above_the_ceiling(found, advice):
    """Bug: the text says to declare 4097 tokens, which the next run refuses."""
    model = _CountingModel()
    with pytest.raises(CorpusError) as refusal:
        score_kv_config(model, _declared(4, found), model_id="org/m")
    assert str(refusal.value) == (
        f"the longest corpus chunk to score has {found} tokens, but "
        "corpus.provenance.chunk_length declares 4. The memory check counts the declared "
        f"length: {advice}"
    )
    assert model.forwards == 0


def test_measure_kv_refuses_a_chunk_longer_than_declared_before_any_fetch(monkeypatch):
    """Bug: the model is downloaded and loaded before the corpus is refused."""
    reached: list[str] = []

    def _fetch(*_args, **_kwargs):
        reached.append("fetch")
        raise RuntimeError("past the corpus checks")

    monkeypatch.setattr(kvmod, "preload_check", _fetch)
    with pytest.raises(CorpusError, match=r"has 5 tokens, but .* declares 4\."):
        measure_kv_fidelity("org/m", corpus=_declared(4, 4, 5), max_chunks=2)
    assert reached == []
    with pytest.raises(RuntimeError, match="past the corpus checks"):
        measure_kv_fidelity("org/m", corpus=_declared(4, 4, 5), max_chunks=1)


@pytest.mark.parametrize(
    ("declared", "advice"),
    [
        (None, "declare the length of the longest chunk to score"),
        (decimal.Decimal("NaN"), "declare a whole number"),
    ],
)
def test_measure_kv_refuses_an_unusable_length_before_any_fetch(monkeypatch, declared, advice):
    """Bug: the length is compared with the ceiling first, and the caller gets the TypeError or
    InvalidOperation of that comparison."""

    def _fetch(*_args, **_kwargs):
        raise RuntimeError("past the corpus checks")

    monkeypatch.setattr(kvmod, "preload_check", _fetch)
    with pytest.raises(CorpusError, match=advice):
        measure_kv_fidelity("org/m", corpus=_declared(declared, 5))


@pytest.mark.parametrize(
    ("corpus", "max_chunks", "scored"),
    [
        pytest.param(_declared(4, 4, 4), None, 2, id="exactly-the-declared-length"),
        pytest.param(_declared(4, 4, 3), None, 2, id="shorter-last-chunk"),
        pytest.param(_declared(4, 4, 5), 1, 1, id="longer-chunk-left-out"),
    ],
)
def test_kv_accepts_chunks_up_to_the_declared_length(monkeypatch, corpus, max_chunks, scored):
    """Bug: the comparison is off by one, asks for equal lengths, or reads chunks that
    max_chunks leaves out."""
    _patch_kv_caches_divergent(monkeypatch)
    _pin_caps(monkeypatch)
    report = score_kv_config(_FakeDivergentModel(), corpus, model_id="org/m", max_chunks=max_chunks)
    assert report.n_chunks == scored


def test_kv_runs_a_corpus_without_a_declared_length(monkeypatch):
    """Bug: a missing length is compared with the chunks and raises, where the run used to go on
    with a warning that the memory was not checked."""
    _patch_kv_caches_divergent(monkeypatch)
    _pin_caps(monkeypatch)
    report = score_kv_config(_FakeDivergentModel(), _declared(None, 5), model_id="org/m")
    assert any("UNCHECKED" in w for w in report.warnings)


@pytest.mark.parametrize(
    ("max_chunks", "n_tokens"),
    [pytest.param(None, 8, id="unsliced"), pytest.param(1, 4, id="sliced")],
)
def test_kv_report_of_a_numpy_length_renders_as_json(monkeypatch, max_chunks, n_tokens):
    """Bug: the report carries a declared np.int64 on, and json cannot write it."""
    _patch_kv_caches_divergent(monkeypatch)
    _pin_caps(monkeypatch)
    corpus = _declared(np.int64(4), 4, 4)
    report = score_kv_config(_FakeDivergentModel(), corpus, model_id="org/m", max_chunks=max_chunks)
    written = json.loads(render_json(report))["corpus"]
    assert (written["chunk_length"], written["stride"], written["n_tokens"]) == (4, 4, n_tokens)


def test_scored_provenance_makes_a_numpy_token_count_a_plain_int():
    """Bug: only the lengths are converted, and an unsliced corpus keeps its np.int64 count."""
    plain = _declared(4, 4, 4)
    counted = dataclasses.replace(plain.provenance, n_tokens=np.int64(8))
    n_tokens = scored_provenance(dataclasses.replace(plain, provenance=counted), 2).n_tokens
    assert (type(n_tokens), n_tokens) == (int, 8)


@pytest.mark.parametrize("declared", [4, None, 4.0])
def test_scored_provenance_returns_the_same_object_when_nothing_changes(declared):
    """Bug: the provenance is copied for no reason, or a value that is no integer is converted
    or raises."""
    corpus = _declared(declared, 4, 4)
    assert scored_provenance(corpus, 2) is corpus.provenance
