"""Tests for compare_kv_fidelity: one-load loop, resume, isolation, validation guards."""

import dataclasses
import importlib.metadata
import json
import types

import pytest
from tests.factories import make_fid_report
from tests.probes.fake_kv_method import FakeKVMethod
from tests.probes.fake_turboquant import install_fake_port

from mlx_quant_fidelity.costs import KVLayout
from mlx_quant_fidelity.errors import CompareConfigError, CorpusError, LogitsBudgetError
from mlx_quant_fidelity.metrics import ScalarSummary
from mlx_quant_fidelity.policy import verdict_for
from mlx_quant_fidelity.probes._preload import PreloadResult
from mlx_quant_fidelity.probes.kv_methods import StockKVMethod, TurboQuantKVMethod
from mlx_quant_fidelity.runners import compare as cmp


def _stock_provenance_extras(bits: int, gs: int) -> dict[str, object]:
    """The three run_identity keys carrying numerics provenance, for the stock method."""
    return {
        "method_provenance": StockKVMethod(bits=bits, group_size=gs).provenance(),
        "mlx_version": importlib.metadata.version("mlx"),
        "mlx_lm_version": importlib.metadata.version("mlx-lm"),
    }


def _fid(label_bits: tuple[int, int], kl_mean: float):  # type: ignore[return]
    from mlx_quant_fidelity.corpora.provenance import CorpusProvenance
    from mlx_quant_fidelity.metrics import ScalarSummary
    from mlx_quant_fidelity.report import FidelityReport

    bits, gs = label_bits
    return FidelityReport(
        model_id="m",
        model_revision=None,
        kv_bits=bits,
        kv_group_size=gs,
        quantize_start=0,
        quantize_mode="stress",
        kl=ScalarSummary(kl_mean, kl_mean, kl_mean, kl_mean),
        flip_rate=0.01,
        perplexity_ref=10.0,
        perplexity_quant=10.1,
        perplexity_delta=0.1,
        n_positions=10,
        n_chunks=2,
        corpus=CorpusProvenance("wikitext-2-raw", "test", "m", 512, 512, "none", "drop", "raw", 10),
        mlx_version="0.21",
        mlx_lm_version="0.31.3",
        peak_memory_bytes=1,
        cache_supported=True,
        verdict="good",
        warnings=(),
    )


def _fid_with_control(
    label_bits: tuple[int, int],
    *,
    kl_mean: float,
    kl_p99: float,
    flip_rate: float,
    control_mean: float,
    control_p99: float,
    control_flip_rate: float,
):  # type: ignore[return]
    """A stock FidelityReport carrying both the bundled and quantizer-only (control) lanes.

    `kl`/`flip_rate`/`verdict` are the deployed quantized-attention (bundled) numbers;
    `control_kl`/`control_flip_rate` are the dequantize-then-standard-SDPA control lane
    `score_kv_config(control=True)` measures alongside it. The two lanes are deliberately
    given DIFFERENT verdicts (bundled "bad", control "marginal" by construction below) so a
    test asserting on `ranked_verdict` fails if the wrong lane's numbers feed the verdict.
    """
    base = _fid(label_bits, kl_mean)
    return dataclasses.replace(
        base,
        kl=ScalarSummary(kl_mean, kl_mean, kl_p99, kl_p99),
        flip_rate=flip_rate,
        verdict=verdict_for(kl_mean, kl_p99, flip_rate),
        control_kl=ScalarSummary(control_mean, control_mean, control_p99, control_p99),
        control_flip_rate=control_flip_rate,
    )


def _patch_kv_compare(
    monkeypatch,
    reports: dict,
    *,
    dims: tuple[int, int, int] = (16, 8, 64),
) -> list:
    """Patch all real-model helpers; return the call list for score_kv_config."""
    monkeypatch.setattr(cmp, "install_memory_caps", lambda: (0, 0))
    monkeypatch.setattr(
        cmp, "preload_check", lambda model, revision, *, allow_custom_code: PreloadResult({}, None)
    )
    monkeypatch.setattr(cmp, "_load_model", lambda model_id, revision, **_: (object(), object()))
    monkeypatch.setattr(cmp, "_kv_dims", lambda model: dims)
    calls: list[tuple[int, int]] = []

    def fake_score(model, corpus, *, method, **kw):  # type: ignore[return]
        key = (method.params["bits"], method.params.get("group_size", method.params.get("seed")))
        calls.append(key)
        rep = reports.get(key)
        if isinstance(rep, Exception):
            raise rep
        return rep

    monkeypatch.setattr(cmp, "score_kv_config", fake_score)
    monkeypatch.setattr(
        cmp,
        "_load_corpus_for_kv",
        lambda tokenizer, model_id, max_chunks, *, chunk_length: object(),
    )
    return calls


def test_compare_kv_refuses_custom_code_before_load(monkeypatch, tmp_path):
    """Bug: compare kv loads (and so executes) a repo's model_file with no opt-in."""
    from mlx_quant_fidelity.errors import UntrustedModelCodeError
    from mlx_quant_fidelity.probes import _preload

    monkeypatch.setattr(_preload, "_fetch_config", lambda m, r=None: ({"model_file": "m.py"}, None))

    def boom(*a, **k):
        raise AssertionError("must not load")

    monkeypatch.setattr(cmp, "_load_model", boom)
    with pytest.raises(UntrustedModelCodeError):
        cmp.compare_kv_fidelity("evil/repo", [(4, 64), (8, 64)], artifacts_dir=tmp_path)


def test_compare_kv_ranks_configs(monkeypatch, tmp_path):
    """Both configs score and land on the Pareto frontier (different cost, different quality)."""
    reports = {(4, 64): _fid((4, 64), 0.09), (8, 64): _fid((8, 64), 0.01)}
    _patch_kv_compare(monkeypatch, reports)
    report = cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    assert report.mode == "kv"
    assert report.model == "m"
    # 8-bit has better quality but bigger cost; 4-bit cheaper but worse quality →
    # neither dominates the other → both on the frontier
    assert set(report.frontier) == {"4:64", "8:64"}


def test_compare_kv_isolates_unsupported_config(monkeypatch, tmp_path):
    """A CacheNotQuantizableError for one config is isolated; others complete normally."""
    from mlx_quant_fidelity.errors import CacheNotQuantizableError

    reports = {
        (4, 64): _fid((4, 64), 0.09),
        (3, 128): CacheNotQuantizableError("no divide"),
    }
    _patch_kv_compare(monkeypatch, reports)
    report = cmp.compare_kv_fidelity("m", [(4, 64), (3, 128)], artifacts_dir=tmp_path)
    failed = next(r for r in report.results if r.label == "3:128")
    assert failed.status == "failed"
    assert failed.error_type == "CacheNotQuantizableError"
    assert "3:128" not in report.frontier
    # Fix 9: positive isolation assert — the good config IS on the frontier alone
    assert "4:64" in report.frontier
    assert len(report.frontier) == 1


def test_compare_kv_isolates_non_domain_error(monkeypatch, tmp_path):
    """A non-QuantFidelityError from score_kv_config is isolated as a failed result.

    The CHANGELOG promises any config failure is isolated, not abort-inducing. Previously
    only QuantFidelityError was caught; a RuntimeError (e.g. invalid repo / unexpected crash)
    aborted the whole run. Now any Exception is caught, written to a failed envelope, and the
    remaining configs continue.
    """
    reports = {
        (4, 64): _fid((4, 64), 0.09),
        (8, 64): RuntimeError("unexpected-hf-error"),
    }
    _patch_kv_compare(monkeypatch, reports)
    report = cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    failed = next(r for r in report.results if r.label == "8:64")
    assert failed.status == "failed"
    assert failed.error_type == "RuntimeError"
    assert "unexpected-hf-error" in (failed.message or "")
    # The good config is unaffected and lands on the frontier
    assert "4:64" in report.frontier
    assert "8:64" not in report.frontier


def test_compare_kv_requires_two_configs(tmp_path):
    """Fewer than 2 configs raises CompareConfigError before any model load."""
    with pytest.raises(CompareConfigError, match="at least 2"):
        cmp.compare_kv_fidelity("m", [(4, 64)], artifacts_dir=tmp_path)


def test_compare_kv_accepts_valid_deployment_start():
    from mlx_quant_fidelity.runners.compare import _validate_compare_kv_args

    _validate_compare_kv_args(
        [(4, 64), (8, 64)], quantize_start=5, max_chunks=None, chunk_length=512
    )  # no raise


def test_compare_kv_rejects_out_of_range_start():
    from mlx_quant_fidelity.errors import QuantizeStartError
    from mlx_quant_fidelity.runners.compare import _validate_compare_kv_args

    with pytest.raises(QuantizeStartError):
        _validate_compare_kv_args(
            [(4, 64), (8, 64)], quantize_start=5000, max_chunks=None, chunk_length=512
        )


def test_compare_kv_still_accepts_stress_zero():
    from mlx_quant_fidelity.runners.compare import _validate_compare_kv_args

    _validate_compare_kv_args(
        [(4, 64), (8, 64)], quantize_start=0, max_chunks=None, chunk_length=512
    )  # no raise


def test_compare_kv_rejects_bad_max_chunks(monkeypatch, tmp_path):
    """max_chunks < 1 raises CompareConfigError."""
    _patch_kv_compare(monkeypatch, {})
    with pytest.raises(CompareConfigError, match="max_chunks"):
        cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], max_chunks=0, artifacts_dir=tmp_path)


def test_compare_kv_rejects_duplicate_configs(monkeypatch, tmp_path):
    """Duplicate (bits, group_size) tuples raise CompareConfigError."""
    _patch_kv_compare(monkeypatch, {})
    with pytest.raises(CompareConfigError, match="duplicate"):
        cmp.compare_kv_fidelity("m", [(4, 64), (4, 64), (8, 64)], artifacts_dir=tmp_path)


def test_compare_kv_resume_skips_existing_partial(monkeypatch, tmp_path):
    """A config whose partial JSON already exists with a matching run_identity is not re-scored."""
    rep = _fid((4, 64), 0.09)
    partial_name = "4_64.json"  # ':' sanitized to '_'
    (tmp_path / partial_name).write_text(
        _kv_partial_with_identity(rep, 1234, bits=4, group_size=64)
    )
    calls = _patch_kv_compare(monkeypatch, {(8, 64): _fid((8, 64), 0.01)})
    cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    # only (8, 64) should have been scored — (4, 64) resumed from partial
    assert calls == [(8, 64)]


def test_compare_kv_corrupt_partial_reruns(monkeypatch, tmp_path):
    """A corrupt/truncated partial triggers a re-run, not a crash."""
    (tmp_path / "4_64.json").write_text("{bad json")
    calls = _patch_kv_compare(
        monkeypatch,
        {(4, 64): _fid((4, 64), 0.09), (8, 64): _fid((8, 64), 0.01)},
    )
    report = cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    # Fix 12: tighten the assert — both configs must have been scored, in order
    assert calls == [(4, 64), (8, 64)]
    assert len(report.results) == 2


def test_compare_kv_partial_filename_sanitizes_colon(monkeypatch, tmp_path):
    """The partial file for '4:64' is written as '4_64.json' (colon → underscore)."""
    reports = {(4, 64): _fid((4, 64), 0.09), (8, 64): _fid((8, 64), 0.01)}
    _patch_kv_compare(monkeypatch, reports)
    cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    assert (tmp_path / "4_64.json").exists()
    assert (tmp_path / "8_64.json").exists()
    # No colon-containing filenames should exist
    assert not any(":" in f.name for f in tmp_path.iterdir())


def test_compare_kv_cost_unavailable_when_dims_none(monkeypatch, tmp_path):
    """When _kv_dims returns any None, the config is unrankable (excluded_reason set)."""
    reports = {(4, 64): _fid((4, 64), 0.09), (8, 64): _fid((8, 64), 0.01)}
    _patch_kv_compare(monkeypatch, reports, dims=(None, None, None))
    report = cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    for r in report.results:
        if r.status == "ok":
            assert r.point is None
            assert r.excluded_reason == "cost unavailable"
    assert report.frontier == ()


def test_compare_kv_label_uses_colon(monkeypatch, tmp_path):
    """Report labels use '4:64' format (colon), not the filename format."""
    reports = {(4, 64): _fid((4, 64), 0.09), (8, 64): _fid((8, 64), 0.01)}
    _patch_kv_compare(monkeypatch, reports)
    report = cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    labels = {r.label for r in report.results}
    assert labels == {"4:64", "8:64"}


def test_compare_kv_model_loaded_once(monkeypatch, tmp_path):
    """_load_model is called exactly once and _load_corpus_for_kv is called exactly once."""
    reports = {(4, 64): _fid((4, 64), 0.09), (8, 64): _fid((8, 64), 0.01)}
    load_calls: list[str] = []

    def fake_load(model_id: str, revision, **_) -> tuple[object, object]:
        load_calls.append(model_id)
        return (object(), object())

    monkeypatch.setattr(cmp, "install_memory_caps", lambda: (0, 0))
    monkeypatch.setattr(
        cmp, "preload_check", lambda model, revision, *, allow_custom_code: PreloadResult({}, None)
    )
    monkeypatch.setattr(cmp, "_load_model", fake_load)
    monkeypatch.setattr(cmp, "_kv_dims", lambda model: (16, 8, 64))

    # Fix 10: count corpus-build calls with a wrapper, assert exactly once
    corpus_calls: list[object] = []

    def counting_load_corpus(tokenizer, model_id, max_chunks, *, chunk_length):  # type: ignore[return]
        corpus_calls.append(model_id)
        return object()

    def fake_score(model, corpus, *, method, **kw):  # type: ignore[return]
        key = (method.params["bits"], method.params.get("group_size", method.params.get("seed")))
        return reports[key]

    monkeypatch.setattr(cmp, "score_kv_config", fake_score)
    monkeypatch.setattr(cmp, "_load_corpus_for_kv", counting_load_corpus)
    cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    assert len(load_calls) == 1
    assert len(corpus_calls) == 1


# ── Fix A: model_revision threading test ─────────────────────────────────────


def test_compare_kv_threads_revision_and_tokenizer(monkeypatch, tmp_path):
    """model_revision is passed to _load_model AND the returned tokenizer reaches _load_corpus_for_kv.

    Verifies the fix end-to-end: _load_model is called with revision='rev123', returns
    (fake_model, SENTINEL_TOKENIZER), and _load_corpus_for_kv receives SENTINEL_TOKENIZER as
    its first argument — not the model, and not a separately-loaded tokenizer.
    """
    sentinel_tokenizer = object()

    load_model_calls: list[dict[str, object]] = []

    def fake_load_model(model_id: str, revision: "str | None", **_) -> "tuple[object, object]":
        load_model_calls.append({"model_id": model_id, "revision": revision})
        return (object(), sentinel_tokenizer)

    corpus_tokenizer_received: list[object] = []

    def fake_load_corpus(
        tokenizer: object, model_id: str, max_chunks: "int | None", *, chunk_length: int
    ) -> object:
        corpus_tokenizer_received.append(tokenizer)
        return object()

    monkeypatch.setattr(cmp, "install_memory_caps", lambda: (0, 0))
    monkeypatch.setattr(
        cmp, "preload_check", lambda model, revision, *, allow_custom_code: PreloadResult({}, None)
    )
    monkeypatch.setattr(cmp, "_load_model", fake_load_model)
    monkeypatch.setattr(cmp, "_kv_dims", lambda model: (16, 8, 64))
    monkeypatch.setattr(cmp, "_load_corpus_for_kv", fake_load_corpus)

    reports = {(4, 64): _fid((4, 64), 0.09), (8, 64): _fid((8, 64), 0.01)}

    def fake_score(model, corpus, *, method, **kw):  # type: ignore[return]
        key = (method.params["bits"], method.params.get("group_size", method.params.get("seed")))
        return reports[key]

    monkeypatch.setattr(cmp, "score_kv_config", fake_score)

    cmp.compare_kv_fidelity(
        "m", [(4, 64), (8, 64)], model_revision="rev123", artifacts_dir=tmp_path
    )

    # _load_model must have been called with the explicit revision
    assert len(load_model_calls) == 1
    assert load_model_calls[0]["revision"] == "rev123"

    # _load_corpus_for_kv must have received the sentinel_tokenizer from _load_model
    assert len(corpus_tokenizer_received) == 1
    assert corpus_tokenizer_received[0] is sentinel_tokenizer


# ── Fix 7a: _kv_dims unit tests (closes coverage gap) ─────────────────────────


def _make_fake_model(*, num_key_value_heads=None, num_attention_heads=None, n_layers=3):
    """Build a minimal fake model object for _kv_dims testing (no real MLX model required)."""
    args = types.SimpleNamespace(
        num_key_value_heads=num_key_value_heads,
        num_attention_heads=num_attention_heads,
    )
    model = types.SimpleNamespace(args=args)
    return model, n_layers


def test_kv_dims_uses_num_key_value_heads(monkeypatch):
    """_kv_dims returns num_key_value_heads when present."""
    model, n_layers = _make_fake_model(num_key_value_heads=4, num_attention_heads=8)
    import mlx_lm.models.cache as cache_mod

    import mlx_quant_fidelity.runners.compare as compare_mod

    monkeypatch.setattr(cache_mod, "make_prompt_cache", lambda m: [None] * n_layers)
    monkeypatch.setattr(compare_mod, "_kv_head_dim", lambda m: 64)

    result = compare_mod._kv_dims(model)
    assert result == (n_layers, 4, 64)


def test_kv_dims_falls_back_to_num_attention_heads(monkeypatch):
    """_kv_dims falls back to num_attention_heads when num_key_value_heads is absent."""
    model, n_layers = _make_fake_model(num_key_value_heads=None, num_attention_heads=8)
    import mlx_lm.models.cache as cache_mod

    import mlx_quant_fidelity.runners.compare as compare_mod

    monkeypatch.setattr(cache_mod, "make_prompt_cache", lambda m: [None] * n_layers)
    monkeypatch.setattr(compare_mod, "_kv_head_dim", lambda m: 128)

    result = compare_mod._kv_dims(model)
    assert result == (n_layers, 8, 128)


def test_kv_dims_zero_kv_heads_not_silenced(monkeypatch):
    """_kv_dims treats a non-positive num_key_value_heads as missing (spec change).

    A zero geometry field is how some configs say "derive it", so it falls through to
    num_attention_heads instead of being reported as a literal 0 KV heads.
    """
    model, n_layers = _make_fake_model(num_key_value_heads=0, num_attention_heads=8)
    import mlx_lm.models.cache as cache_mod

    import mlx_quant_fidelity.runners.compare as compare_mod

    monkeypatch.setattr(cache_mod, "make_prompt_cache", lambda m: [None] * n_layers)
    monkeypatch.setattr(compare_mod, "_kv_head_dim", lambda m: 64)

    result = compare_mod._kv_dims(model)
    # 0 is missing -> falls through to num_attention_heads=8
    assert result == (n_layers, 8, 64)


# ── Fix 7b: corrupt-at-collect test ───────────────────────────────────────────


def test_compare_kv_corrupt_at_collect_yields_failed_result(monkeypatch, tmp_path):
    """A partial that becomes corrupt AFTER the pending check (at collect time) is a failed result.

    Simulates a write failure or filesystem corruption between the pending-detection phase and
    the collect loop. We seed both partials as valid (so pending=[]), then inject a read_text
    side-effect that returns corrupt JSON on the second read of 4_64.json (the collect-phase
    read). The run must complete and that config becomes a 'failed' ComparisonTargetResult
    with error_type='CorruptPartial', while the other config's result is intact.
    """
    import pathlib

    rep_4 = _fid((4, 64), 0.09)
    rep_8 = _fid((8, 64), 0.01)

    # Pre-seed both partials as valid (with matching run_identity so they resume correctly)
    (tmp_path / "4_64.json").write_text(
        _kv_partial_with_identity(rep_4, 1000, bits=4, group_size=64)
    )
    (tmp_path / "8_64.json").write_text(
        _kv_partial_with_identity(rep_8, 2000, bits=8, group_size=64)
    )

    # Track read_text calls per path name; on the 2nd call for 4_64.json return corrupt data
    read_counts: dict[str, int] = {}
    original_read_text = pathlib.Path.read_text

    def patched_read_text(self, *args, **kwargs):  # type: ignore[return]
        name = self.name
        read_counts[name] = read_counts.get(name, 0) + 1
        if name == "4_64.json" and read_counts[name] >= 2:
            return "{corrupt json at collect time!!!"
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", patched_read_text)

    monkeypatch.setattr(cmp, "install_memory_caps", lambda: (0, 0))
    monkeypatch.setattr(
        cmp, "preload_check", lambda model, revision, *, allow_custom_code: PreloadResult({}, None)
    )
    monkeypatch.setattr(cmp, "_load_model", lambda model_id, revision, **_: (object(), object()))
    monkeypatch.setattr(cmp, "_kv_dims", lambda model: (16, 8, 64))
    monkeypatch.setattr(cmp, "_load_corpus_for_kv", lambda tok, mid, mc, *, chunk_length: object())
    # score_kv_config should NOT be called (pending=[]) — use a sentinel that would raise
    score_calls: list[object] = []
    monkeypatch.setattr(cmp, "score_kv_config", lambda *a, **kw: score_calls.append(None))

    report = cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)

    # scoring must not have been triggered (all-resumed path up to collect)
    assert score_calls == []

    # The corrupt config must be a failed result with CorruptPartial error_type
    failed = next(r for r in report.results if r.label == "4:64")
    assert failed.status == "failed"
    assert failed.error_type == "CorruptPartial"

    # The good config must be intact
    good = next(r for r in report.results if r.label == "8:64")
    assert good.status == "ok"

    # Overall run must have completed (2 results)
    assert len(report.results) == 2


# ── Fix 8: all-cached resume (pending=[]) ─────────────────────────────────────


def test_compare_kv_all_resumed_skips_model_load(monkeypatch, tmp_path):
    """When ALL configs have valid partials, _load_model is called 0 times."""
    rep_4 = _fid((4, 64), 0.09)
    rep_8 = _fid((8, 64), 0.01)

    (tmp_path / "4_64.json").write_text(
        _kv_partial_with_identity(rep_4, 1000, bits=4, group_size=64)
    )
    (tmp_path / "8_64.json").write_text(
        _kv_partial_with_identity(rep_8, 2000, bits=8, group_size=64)
    )

    load_calls: list[str] = []

    def fail_if_loaded(model_id: str, revision, **_) -> tuple[object, object]:
        load_calls.append(model_id)
        return (object(), object())

    def assert_not_scored(*a, **kw):  # type: ignore[return]
        raise AssertionError("score_kv_config should not be called when all configs are cached")

    monkeypatch.setattr(cmp, "install_memory_caps", lambda: (0, 0))
    monkeypatch.setattr(
        cmp, "preload_check", lambda model, revision, *, allow_custom_code: PreloadResult({}, None)
    )
    monkeypatch.setattr(cmp, "_load_model", fail_if_loaded)
    monkeypatch.setattr(cmp, "_kv_dims", lambda model: (16, 8, 64))
    monkeypatch.setattr(cmp, "_load_corpus_for_kv", lambda tok, mid, mc, *, chunk_length: object())
    monkeypatch.setattr(cmp, "score_kv_config", assert_not_scored)

    report = cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)

    # _load_model must not have been called
    assert load_calls == []

    # Report data must come from the pre-seeded partials
    labels = {r.label for r in report.results}
    assert labels == {"4:64", "8:64"}
    result_4 = next(r for r in report.results if r.label == "4:64")
    assert result_4.status == "ok"
    assert result_4.point is not None
    assert result_4.point.cost_bytes == 1000


# ── Fix 11: resume data integrity ─────────────────────────────────────────────


def test_compare_kv_resume_data_integrity(monkeypatch, tmp_path):
    """Rehydrated result carries the partial's exact data (cost and kl.mean)."""
    rep = _fid((4, 64), 0.09)
    seeded_cost = 1234
    seeded_kl_mean = 0.09

    (tmp_path / "4_64.json").write_text(
        _kv_partial_with_identity(rep, seeded_cost, bits=4, group_size=64)
    )
    calls = _patch_kv_compare(monkeypatch, {(8, 64): _fid((8, 64), 0.01)})
    report = cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)

    # (4, 64) was resumed, (8, 64) was scored
    assert calls == [(8, 64)]

    result_4 = next(r for r in report.results if r.label == "4:64")
    assert result_4.point is not None
    assert result_4.point.cost_bytes == seeded_cost
    assert result_4.report is not None
    assert result_4.report.kl.mean == seeded_kl_mean


# ── Fix 2: defensive ValueError for non-numeric cost in envelope ───────────────


@pytest.mark.parametrize("bad_cost", ["not_a_number", True, False, [1], {"a": 1}])
def test_kv_envelope_with_bad_cost_is_corrupt_partial(bad_cost):
    """A non-numeric cost (a bool included: `True` is an int to isinstance) becomes a
    CorruptPartial row instead of raising, like every other malformed-partial case.

    Changed from the old `pytest.raises(ValueError, match="unexpected cost type")` contract
    (Task 20): the row is isolated at the converter, not by the collect loop's catch.
    """
    rep = _fid((4, 64), 0.05)
    env = {"status": "ok", "report": dataclasses.asdict(rep), "cost": bad_cost}
    result = cmp._kv_envelope_to_result("4:64", env)
    assert result.status == "failed"
    assert result.error_type == "CorruptPartial"
    assert result.point is None
    assert "cost" in (result.message or "")


# ── Fix A: collect-loop isolates bad-cost partial instead of aborting ─────────


def test_compare_kv_collect_loop_isolates_bad_cost_partial(monkeypatch, tmp_path):
    """A valid-JSON partial with a non-numeric cost becomes a 'failed' result in the collect
    loop; the other config's result is unaffected and the overall run completes.

    The converter (_kv_envelope_to_result) isolates the bad cost as a CorruptPartial row; this
    exercises that through the whole collect loop, which must not propagate it.
    """
    rep_4 = _fid((4, 64), 0.05)
    rep_8 = _fid((8, 64), 0.01)

    # Pre-seed 4_64.json with a bad cost so it's skipped in PENDING but fails at collect.
    # The run_identity must match so _read_partial accepts it (the bad cost is invisible to
    # the identity check — cost is only validated at collect time by _kv_envelope_to_result).
    import mlx_quant_fidelity.runners.compare as compare_mod

    identity_4 = {
        "mode": "kv",
        "model_id": "m",
        "model_revision": None,
        "method": "stock",
        "params": {"bits": 4, "group_size": 64},
        **_stock_provenance_extras(4, 64),
        "quantize_start": 0,
        "max_chunks": None,
        "chunk_length": 512,
        "schema_version": compare_mod._KV_PARTIAL_SCHEMA_VERSION,
        "ranked_footing": "quantizer_only",
    }
    (tmp_path / "4_64.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "report": dataclasses.asdict(rep_4),
                "cost": "bad-cost",
                "run_identity": identity_4,
            }
        )
    )
    # Pre-seed 8_64.json with a valid partial so no model load occurs
    (tmp_path / "8_64.json").write_text(
        _kv_partial_with_identity(rep_8, 2000, bits=8, group_size=64)
    )

    _patch_kv_compare(monkeypatch, {})  # no scoring should happen (both pre-seeded)

    # Must NOT raise — bad cost is isolated, not propagated
    report = cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)

    assert len(report.results) == 2

    failed = next(r for r in report.results if r.label == "4:64")
    assert failed.status == "failed"
    assert failed.error_type == "CorruptPartial"
    assert "4:64" in (failed.message or "")

    good = next(r for r in report.results if r.label == "8:64")
    assert good.status == "ok"
    assert "8:64" in report.frontier


# ── Fix B (KV): stale-reference resume recomputes instead of resuming ─────────


def test_compare_kv_stale_model_partial_is_recomputed(monkeypatch, tmp_path):
    """A partial measured against model 'A' is not resumed when compare is called with model 'B'.

    Pre-seed a partial whose run_identity is a full, same-shape identity recording
    model_id='model-A', then call with model_id='model-B'. The two identities differ ONLY in
    model_id, so the recompute is driven by the model_id field mismatch specifically — a mutation
    that excluded model_id from the identity comparison would resume the stale partial and go red.
    (The earlier form wrote no run_identity at all, so it only proved "absent identity recomputes".)
    """
    rep_a = _fid((4, 64), 0.05)
    (tmp_path / "4_64.json").write_text(
        _kv_partial_with_identity(rep_a, 1000, bits=4, group_size=64, model_id="model-A")
    )

    # model-B call should recompute (4,64) and also score (8,64)
    reports = {(4, 64): _fid((4, 64), 0.07), (8, 64): _fid((8, 64), 0.01)}
    calls = _patch_kv_compare(monkeypatch, reports)

    cmp.compare_kv_fidelity("model-B", [(4, 64), (8, 64)], artifacts_dir=tmp_path)

    # (4,64) must have been re-scored — stale partial from model-A should not be resumed
    assert (4, 64) in calls


# ── Lines 376, 379: _read_partial returns None for non-ok / bad-report partials ──


def test_compare_kv_failed_partial_is_recomputed(monkeypatch, tmp_path):
    """A KV partial with status='failed' causes _read_partial to return None (line 376),
    putting that config in pending and re-scoring it.
    """
    # Pre-seed a failed partial for (4, 64)
    (tmp_path / "4_64.json").write_text(
        json.dumps({"status": "failed", "error_type": "CacheNotQuantizableError", "message": "x"})
    )
    reports = {(4, 64): _fid((4, 64), 0.09), (8, 64): _fid((8, 64), 0.01)}
    calls = _patch_kv_compare(monkeypatch, reports)
    cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    # (4, 64) must have been re-scored — the failed partial is not resumed
    assert (4, 64) in calls


def test_compare_kv_ok_partial_with_null_report_is_recomputed(monkeypatch, tmp_path):
    """A KV partial with status='ok' but report=null causes _read_partial to return None
    (line 379 — isinstance check fails), putting that config in pending and re-scoring it.
    """
    # Pre-seed a partial with ok status but report=null (not a dict)
    (tmp_path / "4_64.json").write_text(json.dumps({"status": "ok", "report": None, "cost": 100}))
    reports = {(4, 64): _fid((4, 64), 0.09), (8, 64): _fid((8, 64), 0.01)}
    calls = _patch_kv_compare(monkeypatch, reports)
    cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    # (4, 64) must have been re-scored — the null-report partial is not resumed
    assert (4, 64) in calls


# ── Run-identity validation (finding 1) ───────────────────────────────────────


def _kv_partial_with_identity(
    rep: object,
    cost: int,
    *,
    model_id: str = "m",
    model_revision: str | None = None,
    bits: int,
    group_size: int,
    quantize_start: int = 0,
    max_chunks: int | None = None,
    chunk_length: int = 512,
    schema_version: int | None = None,
) -> str:
    """Build a KV partial JSON with a run_identity block.

    schema_version defaults to _KV_PARTIAL_SCHEMA_VERSION (the live constant).
    Pass a different integer to simulate a version mismatch.
    """
    import mlx_quant_fidelity.runners.compare as compare_mod

    sv = schema_version if schema_version is not None else compare_mod._KV_PARTIAL_SCHEMA_VERSION
    identity = {
        "mode": "kv",
        "model_id": model_id,
        "model_revision": model_revision,
        "method": "stock",
        "params": {"bits": bits, "group_size": group_size},
        **_stock_provenance_extras(bits, group_size),
        "quantize_start": quantize_start,
        "max_chunks": max_chunks,
        "chunk_length": chunk_length,
        "schema_version": sv,
        "ranked_footing": "quantizer_only",
    }
    return json.dumps(
        {"status": "ok", "report": dataclasses.asdict(rep), "cost": cost, "run_identity": identity}
    )  # type: ignore[arg-type]


def test_compare_kv_stale_max_chunks_partial_is_recomputed(monkeypatch, tmp_path):
    """A partial scored at max_chunks=2 must NOT be resumed for a max_chunks=99 run.

    The run_identity in the partial records max_chunks=2; the orchestrator expects
    max_chunks=99 — the mismatch must cause _read_partial to return None, putting (4,64)
    in pending and calling score_kv_config for it.
    """
    rep = _fid((4, 64), 0.09)
    # Partial was written for max_chunks=2 (a smoke run)
    (tmp_path / "4_64.json").write_text(
        _kv_partial_with_identity(rep, 1000, bits=4, group_size=64, max_chunks=2)
    )
    reports = {(4, 64): _fid((4, 64), 0.09), (8, 64): _fid((8, 64), 0.01)}
    calls = _patch_kv_compare(monkeypatch, reports)

    # Call with max_chunks=99 — identity mismatch must trigger re-score
    cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], max_chunks=99, artifacts_dir=tmp_path)

    assert (4, 64) in calls, "(4,64) must be re-scored; stale max_chunks=2 partial must not resume"


def test_compare_kv_stale_model_revision_partial_is_recomputed(monkeypatch, tmp_path):
    """A partial scored at model_revision='rev-A' must NOT be resumed for model_revision='rev-B'.

    This is a generalization of the existing model_id check: model_revision is also part
    of the run identity and a mismatch must trigger recomputation.
    """
    rep = _fid((4, 64), 0.05)
    (tmp_path / "4_64.json").write_text(
        _kv_partial_with_identity(rep, 1000, bits=4, group_size=64, model_revision="rev-A")
    )
    reports = {(4, 64): _fid((4, 64), 0.07), (8, 64): _fid((8, 64), 0.01)}
    calls = _patch_kv_compare(monkeypatch, reports)

    cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], model_revision="rev-B", artifacts_dir=tmp_path)

    assert (4, 64) in calls, (
        "(4,64) must be re-scored; stale model_revision='rev-A' must not resume"
    )


def test_compare_kv_matching_identity_resumes(monkeypatch, tmp_path):
    """A partial with a fully matching run_identity is correctly resumed (not re-scored).

    This is the GREEN path for the identity check: when all identity fields match,
    _read_partial must return the envelope and score_kv_config must NOT be called.
    """
    rep = _fid((4, 64), 0.09)
    # Partial matches the upcoming call exactly
    (tmp_path / "4_64.json").write_text(
        _kv_partial_with_identity(rep, 1000, bits=4, group_size=64, max_chunks=5)
    )
    reports = {(8, 64): _fid((8, 64), 0.01)}
    calls = _patch_kv_compare(monkeypatch, reports)

    cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], max_chunks=5, artifacts_dir=tmp_path)

    assert (4, 64) not in calls, "(4,64) must be resumed from partial; run_identity matches"
    assert (8, 64) in calls, "(8,64) must be scored (no pre-existing partial)"


def test_validate_compare_kv_args_rejects_single_config():
    from mlx_quant_fidelity.runners.compare import _validate_compare_kv_args

    with pytest.raises(CompareConfigError, match="at least 2 KV configs"):
        _validate_compare_kv_args([(4, 64)], quantize_start=0, max_chunks=None, chunk_length=512)


def test_kv_envelope_with_invalid_verdict_is_corrupt_partial():
    import json

    from mlx_quant_fidelity.runners.compare import _kv_envelope_to_result

    env = json.loads(_kv_partial_with_identity(_fid((4, 64), 0.09), 1234, bits=4, group_size=64))
    # Precondition: the converter must return status=="ok" on the valid (un-tampered) envelope.
    # If this fails, the test below would be vacuously true (converter always fails).
    precondition_result = _kv_envelope_to_result("4:64", env)
    assert precondition_result.status == "ok", (
        f"Precondition failed: expected 'ok' on valid envelope, got {precondition_result.status!r}"
    )
    env["report"]["verdict"] = "nonsense"
    result = _kv_envelope_to_result("4:64", env)
    assert result.status == "failed"
    assert result.error_type == "CorruptPartial"


# ── regression: malformed persisted partials ───────────────────────────────────


def _kv_partial_env(bits: int, gs: int, *, kl_mean: float, cost: int) -> dict[str, object]:
    """A cached, identity-valid KV partial envelope (dict) for compare_kv_fidelity('org/m', ...)."""
    rep = dataclasses.replace(
        make_fid_report(),
        kv_bits=bits,
        kv_group_size=gs,
        kl=ScalarSummary(kl_mean, kl_mean, kl_mean, kl_mean),
    )
    return {
        "status": "ok",
        "report": dataclasses.asdict(rep),
        "cost": cost,
        "run_identity": {
            "mode": "kv",
            "model_id": "org/m",
            "model_revision": None,
            "method": "stock",
            "params": {"bits": bits, "group_size": gs},
            **_stock_provenance_extras(bits, gs),
            "quantize_start": 0,
            "max_chunks": None,
            "chunk_length": 512,
            "schema_version": cmp._KV_PARTIAL_SCHEMA_VERSION,
            "ranked_footing": "quantizer_only",
        },
    }


def test_kv_collect_isolates_missing_report_key(tmp_path):
    import json

    good = _kv_partial_env(4, 64, kl_mean=0.004, cost=100)
    bad = _kv_partial_env(8, 64, kl_mean=0.001, cost=200)
    del bad["report"]  # Fixture A: envelope has no "report" key (today: uncaught KeyError)
    (tmp_path / "4_64.json").write_text(json.dumps(good))
    (tmp_path / "8_64.json").write_text(json.dumps(bad))
    report = cmp.compare_kv_fidelity("org/m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    bad_res = next(r for r in report.results if r.label == "8:64")
    assert bad_res.status == "failed"
    assert bad_res.error_type == "CorruptPartial"
    assert "4:64" in report.frontier


def test_kv_collect_isolates_malformed_report_body(tmp_path):
    import json

    good = _kv_partial_env(4, 64, kl_mean=0.004, cost=100)
    bad = _kv_partial_env(8, 64, kl_mean=0.001, cost=200)
    del bad["report"]["kl"]  # Fixture B: "report" present, body missing "kl"
    (tmp_path / "4_64.json").write_text(json.dumps(good))
    (tmp_path / "8_64.json").write_text(json.dumps(bad))
    report = cmp.compare_kv_fidelity("org/m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    bad_res = next(r for r in report.results if r.label == "8:64")
    assert bad_res.status == "failed"
    assert bad_res.error_type == "CorruptPartial"
    assert "4:64" in report.frontier


# ── regression: deployment mode — resume regression ────────────────────────────


def test_compare_kv_stress_partial_recomputed_for_deployment(monkeypatch, tmp_path):
    """A cached stress partial (quantize_start=0) must NOT resume a deployment run (start=5).

    Both 4_64.json and 8_64.json are seeded as stress partials (quantize_start=0).
    Correct behaviour: both mismatch the deployment identity → both pending → _load_model
    fires once → RuntimeError raised → pytest.raises passes.
    Buggy behaviour (identity ignores quantize_start): both wrongly resumed → pending=[] →
    _load_model never called → no RuntimeError → pytest.raises fails ("DID NOT RAISE").
    """
    import json

    (tmp_path / "4_64.json").write_text(json.dumps(_kv_partial_env(4, 64, kl_mean=0.004, cost=100)))
    (tmp_path / "8_64.json").write_text(json.dumps(_kv_partial_env(8, 64, kl_mean=0.001, cost=200)))
    loaded = {"n": 0}

    def _fake_load(model_id, revision, **_):
        loaded["n"] += 1
        raise RuntimeError(
            "stop after load"
        )  # identity mismatch → pending non-empty → load attempted

    monkeypatch.setattr(cmp, "install_memory_caps", lambda: (0, 0))
    monkeypatch.setattr(
        cmp, "preload_check", lambda model, revision, *, allow_custom_code: PreloadResult({}, None)
    )
    monkeypatch.setattr(cmp, "_load_model", _fake_load)
    with pytest.raises(RuntimeError, match="stop after load"):
        cmp.compare_kv_fidelity(
            "org/m", [(4, 64), (8, 64)], quantize_start=5, artifacts_dir=tmp_path
        )
    assert loaded["n"] == 1  # both stress partials rejected → recompute triggered → load fires once


# ── regression: non-dict top-level partial isolation ───────────────────────────


def test_compare_kv_non_dict_toplevel_partial_is_recomputed(monkeypatch, tmp_path):
    """A partial file whose top-level JSON is valid but not an object (e.g. `[]`) must be
    treated as absent by `_read_partial` — the config becomes pending and is recomputed,
    not a crash (previously `raw.get("status")` raised AttributeError on a list).
    """
    (tmp_path / "8_64.json").write_text("[]")
    reports = {(4, 64): _fid((4, 64), 0.09), (8, 64): _fid((8, 64), 0.01)}
    calls = _patch_kv_compare(monkeypatch, reports)
    report = cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    # (8, 64) must have been re-scored — the non-dict partial is not resumed
    assert (8, 64) in calls
    result_8 = next(r for r in report.results if r.label == "8:64")
    assert result_8.status == "ok"


def test_kv_envelope_non_dict_is_corrupt_partial():
    """`_kv_envelope_to_result` on a non-dict envelope (collect-time guard) is a CorruptPartial,
    not an AttributeError crash.
    """
    from mlx_quant_fidelity.runners.compare import _kv_envelope_to_result

    result = _kv_envelope_to_result("4:64", [])  # type: ignore[arg-type]
    assert (result.status, result.error_type) == ("failed", "CorruptPartial")


# ── regression: chunk_length as a first-class knob ─────────────────────────────


def test_kv_partial_schema_version_is_8():
    # Literal pin (mirrors the weight-side == 1 pin in test_compare_weight.py): a future
    # unrelated edit that accidentally bumps or resets this constant goes red here, not just
    # against whatever the constant happens to be at the time.
    assert cmp._KV_PARTIAL_SCHEMA_VERSION == 8


def test_kv_partial_identity_includes_chunk_length(monkeypatch, tmp_path):
    """A freshly-scored KV partial's run_identity records chunk_length and the KV schema
    version, so a later run at a different chunk_length is correctly seen as stale.
    """
    reports = {(4, 64): _fid((4, 64), 0.09), (8, 64): _fid((8, 64), 0.01)}
    _patch_kv_compare(monkeypatch, reports)
    cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], chunk_length=1024, artifacts_dir=tmp_path)
    env = json.loads((tmp_path / "4_64.json").read_text())
    assert env["run_identity"]["chunk_length"] == 1024
    # Literal (not compared against the live constant -- see test_kv_partial_schema_version_is_8
    # for that pin; this asserts the ACTUAL persisted value, not a hardcoded guess).
    assert env["run_identity"]["schema_version"] == 8


def test_chunk_length_change_invalidates_partials(monkeypatch, tmp_path):
    """A partial written at chunk_length=512 must NOT resume a chunk_length=1024 run."""
    rep = _fid((4, 64), 0.09)
    (tmp_path / "4_64.json").write_text(
        _kv_partial_with_identity(rep, 1000, bits=4, group_size=64, chunk_length=512)
    )
    reports = {(4, 64): _fid((4, 64), 0.09), (8, 64): _fid((8, 64), 0.01)}
    calls = _patch_kv_compare(monkeypatch, reports)

    cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], chunk_length=1024, artifacts_dir=tmp_path)

    assert (4, 64) in calls, "(4,64) must be re-scored; stale chunk_length=512 must not resume"


def test_validate_compare_kv_args_rejects_chunk_length_above_ceiling():
    from mlx_quant_fidelity.errors import CompareConfigError
    from mlx_quant_fidelity.probes.kv import MAX_CHUNK_LENGTH
    from mlx_quant_fidelity.runners.compare import _validate_compare_kv_args

    with pytest.raises(CompareConfigError, match="MAX_CHUNK_LENGTH"):
        _validate_compare_kv_args(
            [(4, 64), (8, 64)],
            quantize_start=0,
            max_chunks=None,
            chunk_length=MAX_CHUNK_LENGTH + 1,
        )


def test_validate_compare_kv_args_quantize_start_bound_follows_chunk_length():
    from mlx_quant_fidelity.errors import QuantizeStartError
    from mlx_quant_fidelity.runners.compare import _validate_compare_kv_args

    # window=1024 -> valid boundary up to 1022; 1023 must raise
    with pytest.raises(QuantizeStartError):
        _validate_compare_kv_args(
            [(4, 64), (8, 64)], quantize_start=1023, max_chunks=None, chunk_length=1024
        )
    _validate_compare_kv_args(  # 1022 is the last valid boundary — no raise
        [(4, 64), (8, 64)], quantize_start=1022, max_chunks=None, chunk_length=1024
    )


# ── regression: compare kv --sweep + KV-byte budget filter ─────────────────────


def test_sweep_grid_from_head_dim_64():
    # 5 widths x {32, 64} (128 does not divide 64) -> 10 configs, hand-listed;
    # bits 6 has NO packed-width mismatch at head_dim 64, so nothing is skipped
    grid, skipped = cmp.generate_sweep_configs(64)
    assert grid == [
        (2, 32),
        (2, 64),
        (3, 32),
        (3, 64),
        (4, 32),
        (4, 64),
        (6, 32),
        (6, 64),
        (8, 32),
        (8, 64),
    ]
    assert skipped == []


def test_sweep_grid_head_dim_128_skips_broken_bits6():
    # packed_width_mismatch(128, 6) is True (the 0031 crash) -> bits-6 combos are
    # skipped with the upstream reason, never emitted as failed rows
    grid, skipped = cmp.generate_sweep_configs(128)
    assert all(bits != 6 for bits, _ in grid)
    assert {label for label, _ in skipped} == {"6:32", "6:64", "6:128"}
    assert all("mlx-lm" in reason for _, reason in skipped)


def test_sweep_grid_indivisible_head_dim_raises():
    with pytest.raises(CompareConfigError, match="head_dim=48"):
        cmp.generate_sweep_configs(48)


_SPLIT_GRID = [(2, 32), (2, 64), (4, 32), (4, 64), (8, 32), (8, 64)]
_SPLIT_SKIPPED = {"3:32", "3:64", "6:32", "6:64"}


def test_sweep_grid_deepseek_v2_widths_checks_the_key_width():
    """Bug: the sweep checks V only. K 192: group 128 does not divide it, bits 3 (19 vs 18) and
    6 (38 vs 36) mismatch; V 128 alone would keep group 128 and bits 3."""
    grid, skipped = cmp.generate_sweep_configs(192, v_dim=128)
    assert grid == _SPLIT_GRID
    assert {label for label, _ in skipped} == _SPLIT_SKIPPED
    reasons = dict(skipped)
    assert "key width=192" in reasons["3:32"]
    assert "mlx-lm" in reasons["3:32"]


def test_sweep_grid_checks_the_value_width():
    """Bug: the sweep checks K only. K 64 is clean at every bit width and group 32/64; V 192
    drops group 128 and skips bits 3 and 6. K alone would give ten configs and no skips."""
    grid, skipped = cmp.generate_sweep_configs(64, v_dim=192)
    assert grid == _SPLIT_GRID
    assert {label for label, _ in skipped} == _SPLIT_SKIPPED
    assert "value width=192" in dict(skipped)["6:32"]


def test_sweep_grid_explicit_equal_v_dim_is_the_symmetric_grid():
    """Bug: an explicit v_dim equal to head_dim changes the grid or the skip wording."""
    assert cmp.generate_sweep_configs(128, v_dim=128) == cmp.generate_sweep_configs(128)


def test_sweep_grid_no_group_divides_both_widths_raises():
    """Bug: the group filter tests K only, so V 48 (no divisor in 32/64/128) gets a grid."""
    with pytest.raises(CompareConfigError, match="value width=48"):
        cmp.generate_sweep_configs(64, v_dim=48)


def test_geometry_from_flat_and_nested_config():
    flat = {
        "num_hidden_layers": 16,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "hidden_size": 2048,
    }
    assert cmp.kv_geometry_from_config(flat) == (16, 8, 64)
    assert cmp.kv_geometry_from_config({"text_config": flat}) == (16, 8, 64)


def test_geometry_missing_head_dim_and_hidden_size_is_all_none():
    assert cmp.kv_geometry_from_config({}) == (None, None, None)


def test_budget_filter_partitions_and_names_reason():
    kept, skipped = cmp.filter_configs_by_kv_budget(
        [(8, 64), (2, 64)],
        n_layers=16,
        n_kv_heads=8,
        head_dim=64,
        max_kv_bytes_per_token=6000,
    )
    # hand-derived via kv_bytes_per_token: elements = 2*16*8*64 = 16384;
    # 8-bit: 16384*(1 + 4/64) = 17408 (over 6000); 2-bit: 16384*(0.25 + 4/64) = 5120 (under)
    assert kept == [(2, 64)]
    assert skipped[0][0] == "8:64"
    assert "B/token" in skipped[0][1]


def test_skipped_configs_appear_in_report_not_frontier(monkeypatch, tmp_path):
    """skipped_configs entries become 'skipped' results, excluded from the frontier, and
    listed under **Excluded (not ranked):** with the reason text in the markdown render.
    """
    from mlx_quant_fidelity.report import render_comparison_markdown

    reports = {(4, 64): _fid((4, 64), 0.09), (8, 64): _fid((8, 64), 0.01)}
    _patch_kv_compare(monkeypatch, reports)
    report = cmp.compare_kv_fidelity(
        "m",
        [(4, 64), (8, 64)],
        artifacts_dir=tmp_path,
        skipped_configs=[
            ("6:64", "17408 B/token exceeds the --max-kv-bytes-per-token budget of 1000")
        ],
    )
    skipped_result = next(r for r in report.results if r.label == "6:64")
    assert skipped_result.status == "skipped"
    assert skipped_result.point is None
    assert skipped_result.report is None
    assert "6:64" not in report.frontier
    md = render_comparison_markdown(report)
    assert "**Excluded (not ranked):**" in md
    assert "`6:64` — 17408 B/token exceeds the --max-kv-bytes-per-token budget of 1000" in md


# ── regression: compare kv over methods ─────────────────────────────────────────


def _fid_method(method_name: str, params: dict, kl_mean: float):
    rep = _fid((params["bits"], params.get("group_size", 0)), kl_mean)
    return dataclasses.replace(
        rep,
        kv_group_size=params.get("group_size"),
        kv_method=method_name,
        kv_method_params=params,
        kv_method_provenance={"package": "x", "version": "0"},
    )


def test_compare_kv_accepts_mixed_tuple_and_method_list(monkeypatch, tmp_path):
    install_fake_port(monkeypatch)  # ensure_available runs before the (patched) load
    reports = {
        (4, 64): _fid((4, 64), 0.09),
        (4, 42): _fid_method("turboquant", {"bits": 4, "seed": 42}, 0.03),
    }
    calls = _patch_kv_compare(monkeypatch, reports)
    report = cmp.compare_kv_fidelity(
        "m", [(4, 64), TurboQuantKVMethod(bits=4)], artifacts_dir=tmp_path
    )
    assert calls == [(4, 64), (4, 42)]
    assert {r.label for r in report.results} == {"4:64", "turboquant:4"}
    # cost comes from each method's analytic formula at dims (16, 8, 64): both 9216
    costs = {r.label: r.point.cost_bytes for r in report.results if r.point is not None}
    assert costs == {"4:64": 9216, "turboquant:4": 9216}
    # equal cost, better quality -> turboquant dominates stock (ranking.dominates)
    assert "turboquant:4" in report.frontier
    assert dict(report.dominated) == {"4:64": "turboquant:4"}
    assert (tmp_path / "4_64.json").exists()
    assert (tmp_path / "turboquant_4.json").exists()


def test_compare_kv_partial_identity_carries_method_and_schema_8(monkeypatch, tmp_path):
    reports = {(4, 64): _fid((4, 64), 0.09), (8, 64): _fid((8, 64), 0.01)}
    _patch_kv_compare(monkeypatch, reports)
    cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    ident = json.loads((tmp_path / "4_64.json").read_text())["run_identity"]
    assert ident["schema_version"] == 8
    assert ident["method"] == "stock"
    assert ident["params"] == {"bits": 4, "group_size": 64}
    assert "bits" not in ident
    assert "group_size" not in ident
    assert ident["method_provenance"] == StockKVMethod(bits=4, group_size=64).provenance()
    assert ident["mlx_version"] == importlib.metadata.version("mlx")
    assert ident["mlx_lm_version"] == importlib.metadata.version("mlx-lm")


def test_compare_kv_stale_method_provenance_commit_is_recomputed(monkeypatch, tmp_path):
    """A partial recorded at a different turboquant commit is not resumed — every other
    identity field matches, only method_provenance['commit'] differs.

    Uses the fake port (never the real turboquant_mlx) so this test passes in a clean CI
    checkout, where the `turboquant` dependency group is not installed by `uv sync --group dev`.
    """
    import mlx_quant_fidelity.probes.kv_methods as kvm

    install_fake_port(monkeypatch)
    monkeypatch.setattr(kvm, "_installed_commit", lambda: "current-commit")
    method = TurboQuantKVMethod(bits=4)
    reports = {
        (4, 42): _fid_method("turboquant", {"bits": 4, "seed": 42}, 0.03),
        (8, 64): _fid((8, 64), 0.01),
    }
    calls = _patch_kv_compare(monkeypatch, reports)

    stale_provenance = dict(method.provenance())
    stale_provenance["commit"] = "stale-commit"  # differs from the current installed commit
    identity = {
        "mode": "kv",
        "model_id": "m",
        "model_revision": None,
        "method": "turboquant",
        "params": {"bits": 4, "seed": 42},
        "method_provenance": stale_provenance,
        "mlx_version": importlib.metadata.version("mlx"),
        "mlx_lm_version": importlib.metadata.version("mlx-lm"),
        "quantize_start": 0,
        "max_chunks": None,
        "chunk_length": 512,
        "schema_version": cmp._KV_PARTIAL_SCHEMA_VERSION,
        "ranked_footing": "quantizer_only",
    }
    envelope = {
        "status": "ok",
        "report": dataclasses.asdict(reports[(4, 42)]),
        "cost": 100,
        "run_identity": identity,
    }
    (tmp_path / "turboquant_4.json").write_text(json.dumps(envelope))

    cmp.compare_kv_fidelity(
        "m", [method, StockKVMethod(bits=8, group_size=64)], artifacts_dir=tmp_path
    )

    assert (4, 42) in calls, (
        "turboquant must be re-scored; stale method_provenance commit must not resume"
    )


def test_compare_kv_recomputes_schema_2_partial(monkeypatch, tmp_path):
    reports = {(4, 64): _fid((4, 64), 0.09), (8, 64): _fid((8, 64), 0.01)}
    calls = _patch_kv_compare(monkeypatch, reports)
    legacy = {
        "status": "ok",
        "report": dataclasses.asdict(reports[(4, 64)]),
        "cost": 9216,
        "run_identity": {
            "mode": "kv",
            "model_id": "m",
            "model_revision": None,
            "bits": 4,
            "group_size": 64,
            "quantize_start": 0,
            "max_chunks": None,
            "chunk_length": 512,
            "schema_version": 2,
        },
    }
    (tmp_path / "4_64.json").write_text(json.dumps(legacy))
    cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    assert (4, 64) in calls  # not resumed: identity shape changed


def test_compare_kv_duplicate_methods_by_params_rejected():
    with pytest.raises(CompareConfigError, match="duplicate"):
        cmp._validate_compare_kv_args(
            [TurboQuantKVMethod(bits=4), TurboQuantKVMethod(bits=4, seed=42)],
            quantize_start=0,
            max_chunks=None,
            chunk_length=512,
        )


def test_compare_kv_filename_validation_rejects_bad_labels():
    class _Bad(StockKVMethod):
        @property
        def label(self):
            return "a/../b"

    with pytest.raises(CompareConfigError, match="path separator"):
        cmp._validate_compare_kv_args(
            [_Bad(bits=4, group_size=64), StockKVMethod(bits=8, group_size=64)],
            quantize_start=0,
            max_chunks=None,
            chunk_length=512,
        )


# ── regression: compare ranks every config on quantizer-only drift ─────────────


def test_ranked_kl_and_verdict_uses_control_when_present():
    """A report with a control lane ranks on the control (quantizer-only) numbers, not the
    bundled `kl`/`verdict` — that's the whole point of this ranking rule.
    """
    rep = _fid_with_control(
        (4, 64),
        kl_mean=0.15,
        kl_p99=0.20,
        flip_rate=0.02,
        control_mean=0.08,
        control_p99=0.09,
        control_flip_rate=0.005,
    )
    kl, verdict = cmp._ranked_kl_and_verdict(rep)
    assert kl == 0.08
    assert verdict == verdict_for(0.08, 0.09, 0.005)
    # Precondition: the bundled and ranked verdicts must actually differ, or this test would
    # pass even if the wrong lane's numbers were used.
    assert verdict != rep.verdict


def test_ranked_kl_and_verdict_falls_back_to_native_without_control():
    """A report with no control lane (native quantizer-only methods) ranks on its own kl/verdict."""
    rep = _fid((4, 64), 0.03)
    kl, verdict = cmp._ranked_kl_and_verdict(rep)
    assert kl == rep.kl.mean
    assert verdict == rep.verdict


def test_compare_kv_runs_control_only_for_stock(monkeypatch, tmp_path):
    """score_kv_config is called with control=True for a method exposing control_method
    (stock) and control=False for one that doesn't (turboquant) — proving the flow never
    AttributeErrors on a method lacking the attribute.
    """
    install_fake_port(monkeypatch)  # ensure_available runs before the (patched) load
    monkeypatch.setattr(cmp, "install_memory_caps", lambda: (0, 0))
    monkeypatch.setattr(
        cmp, "preload_check", lambda model, revision, *, allow_custom_code: PreloadResult({}, None)
    )
    monkeypatch.setattr(cmp, "_load_model", lambda model_id, revision, **_: (object(), object()))
    monkeypatch.setattr(cmp, "_kv_dims", lambda model: (16, 8, 64))
    monkeypatch.setattr(
        cmp,
        "_load_corpus_for_kv",
        lambda tokenizer, model_id, max_chunks, *, chunk_length: object(),
    )
    seen_control: dict[str, object] = {}

    def fake_score(model, corpus, *, method, control=False, **kw):  # type: ignore[return]
        seen_control[method.name] = control
        if method.name == "stock":
            return _fid_with_control(
                (4, 64),
                kl_mean=0.15,
                kl_p99=0.20,
                flip_rate=0.02,
                control_mean=0.08,
                control_p99=0.09,
                control_flip_rate=0.005,
            )
        return _fid_method("turboquant", {"bits": 4, "seed": 42}, 0.05)

    monkeypatch.setattr(cmp, "score_kv_config", fake_score)
    cmp.compare_kv_fidelity("m", [(4, 64), TurboQuantKVMethod(bits=4)], artifacts_dir=tmp_path)
    assert seen_control == {"stock": True, "turboquant": False}


def test_compare_kv_ranks_on_quantizer_only_kl(monkeypatch, tmp_path):
    """The ranked RankPoint quality is the quantizer-only KL, not the bundled one, for a
    control-ran stock config; a native quantizer-only config (no control) ranks on its own kl.
    """
    install_fake_port(monkeypatch)  # ensure_available runs before the (patched) load
    monkeypatch.setattr(cmp, "install_memory_caps", lambda: (0, 0))
    monkeypatch.setattr(
        cmp, "preload_check", lambda model, revision, *, allow_custom_code: PreloadResult({}, None)
    )
    monkeypatch.setattr(cmp, "_load_model", lambda model_id, revision, **_: (object(), object()))
    monkeypatch.setattr(cmp, "_kv_dims", lambda model: (16, 8, 64))
    monkeypatch.setattr(
        cmp,
        "_load_corpus_for_kv",
        lambda tokenizer, model_id, max_chunks, *, chunk_length: object(),
    )

    def fake_score(model, corpus, *, method, control=False, **kw):  # type: ignore[return]
        if method.name == "stock":
            return _fid_with_control(
                (4, 64),
                kl_mean=0.15,
                kl_p99=0.20,
                flip_rate=0.02,
                control_mean=0.08,
                control_p99=0.09,
                control_flip_rate=0.005,
            )
        return _fid_method("turboquant", {"bits": 4, "seed": 42}, 0.05)

    monkeypatch.setattr(cmp, "score_kv_config", fake_score)
    report = cmp.compare_kv_fidelity(
        "m", [(4, 64), TurboQuantKVMethod(bits=4)], artifacts_dir=tmp_path
    )
    stock_result = next(r for r in report.results if r.label == "4:64")
    turbo_result = next(r for r in report.results if r.label == "turboquant:4")
    assert stock_result.point is not None
    assert stock_result.point.quality == 0.08  # control (quantizer-only), NOT bundled 0.15
    assert stock_result.ranked_kl == 0.08
    assert turbo_result.point is not None
    assert turbo_result.point.quality == 0.05  # native quantizer-only, no control to prefer


def test_compare_kv_logits_budget_error_becomes_skipped_no_partial(monkeypatch, tmp_path):
    """A LogitsBudgetError from score_kv_config isolates that config as a 'skipped' row with
    the gate's message, writes NO partial for it, and lets the run complete with the other
    config scored normally.
    """
    reports = {
        (4, 64): LogitsBudgetError("chunk_length=4096: paired fp32 logits peak too large"),
        (8, 64): _fid((8, 64), 0.01),
    }
    _patch_kv_compare(monkeypatch, reports)
    report = cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)

    skipped = next(r for r in report.results if r.label == "4:64")
    assert skipped.status == "skipped"
    assert skipped.report is None
    assert skipped.point is None
    assert "too large" in (skipped.excluded_reason or "")
    assert not (tmp_path / "4_64.json").exists()

    good = next(r for r in report.results if r.label == "8:64")
    assert good.status == "ok"
    assert "8:64" in report.frontier


def test_compare_kv_plain_corpus_error_becomes_failed(monkeypatch, tmp_path):
    """A plain CorpusError (not the LogitsBudgetError subclass) is isolated as a 'failed' row
    via the generic handler — distinguishing it from the LogitsBudgetError-specific skip path.
    A partial IS still written for a 'failed' row (unlike the skip path).
    """
    reports = {
        (4, 64): CorpusError("corpus contains a token id outside the model's vocab_size"),
        (8, 64): _fid((8, 64), 0.01),
    }
    _patch_kv_compare(monkeypatch, reports)
    report = cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)

    failed = next(r for r in report.results if r.label == "4:64")
    assert failed.status == "failed"
    assert failed.error_type == "CorpusError"
    assert (tmp_path / "4_64.json").exists()


def test_compare_kv_schema_3_partial_recomputes(monkeypatch, tmp_path):
    """A partial written under the pre-Task-9 schema (schema_version=3, no ranked_footing)
    must NOT be resumed — the ranking-footing upgrade recomputes every old KV partial.
    """
    rep = _fid((4, 64), 0.09)
    (tmp_path / "4_64.json").write_text(
        _kv_partial_with_identity(rep, 1000, bits=4, group_size=64, schema_version=3)
    )
    reports = {(4, 64): _fid((4, 64), 0.09), (8, 64): _fid((8, 64), 0.01)}
    calls = _patch_kv_compare(monkeypatch, reports)
    cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    assert (4, 64) in calls, "schema_version=3 partial must not resume under a newer schema"


def test_kv_partial_with_ranked_footing_resumes(monkeypatch, tmp_path):
    """A partial built by the current `_kv_partial_with_identity` (which now carries
    `ranked_footing`) still resumes correctly — reds if the identity dict written by
    production code and the one built by the test helper drift apart.
    """
    rep = _fid((4, 64), 0.09)
    (tmp_path / "4_64.json").write_text(_kv_partial_with_identity(rep, 1000, bits=4, group_size=64))
    reports = {(8, 64): _fid((8, 64), 0.01)}
    calls = _patch_kv_compare(monkeypatch, reports)
    cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    assert (4, 64) not in calls, "helper-built partial (with ranked_footing) must still resume"
    assert (8, 64) in calls


def test_kv_run_identity_carries_ranked_footing(monkeypatch, tmp_path):
    """A freshly-scored KV partial's run_identity records the constant ranking footing."""
    reports = {(4, 64): _fid((4, 64), 0.09), (8, 64): _fid((8, 64), 0.01)}
    _patch_kv_compare(monkeypatch, reports)
    cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    ident = json.loads((tmp_path / "4_64.json").read_text())["run_identity"]
    assert ident["ranked_footing"] == "quantizer_only"


def test_compare_kv_isolates_partial_with_invalid_ranked_verdict(monkeypatch, tmp_path):
    """A partial carrying a garbage `ranked_verdict` (not in VALID_VERDICTS) is isolated as a
    'failed' CorruptPartial row, not left to crash the whole compare run.

    Reds if a garbage ranked_verdict crashes the whole compare instead of isolating the row:
    with no validation, this row keeps its RankPoint and enters `assemble_comparison_report`'s
    qualifying-set computation under `--min-tier`, which calls `tier_rank("excellent")` and
    raises an uncaught ValueError — the entire run aborts instead of the other config still
    ranking normally.
    """
    rep = _fid((4, 64), 0.09)
    env = json.loads(_kv_partial_with_identity(rep, 1000, bits=4, group_size=64))
    env["ranked_kl"] = 0.09
    env["ranked_verdict"] = "excellent"  # not in VALID_VERDICTS
    env["ranked_footing"] = "quantizer_only"
    (tmp_path / "4_64.json").write_text(json.dumps(env))

    reports = {(8, 64): _fid((8, 64), 0.01)}
    calls = _patch_kv_compare(monkeypatch, reports)

    # Must NOT raise, even with a --min-tier budget that forces tier_rank(ranked_verdict).
    report = cmp.compare_kv_fidelity(
        "m", [(4, 64), (8, 64)], min_tier="good", artifacts_dir=tmp_path
    )

    assert (4, 64) not in calls, "the corrupt partial resumes (identity matches); not re-scored"

    bad = next(r for r in report.results if r.label == "4:64")
    assert bad.status == "failed"
    assert bad.error_type == "CorruptPartial"
    assert "excellent" in (bad.message or "")
    assert bad.point is None
    assert "4:64" not in report.frontier

    good = next(r for r in report.results if r.label == "8:64")
    assert good.status == "ok"
    assert "8:64" in report.frontier


def test_kv_geometry_from_config_treats_zero_head_dim_as_missing():
    from mlx_quant_fidelity.runners.compare import kv_geometry_from_config

    geom = kv_geometry_from_config(
        {
            "head_dim": 0,
            "num_hidden_layers": 2,
            "num_key_value_heads": 2,
            "hidden_size": 0,
            "num_attention_heads": 0,
        }
    )
    assert geom[2] is None


def test_kv_geometry_from_config_reads_text_config_fallback():
    from mlx_quant_fidelity.runners.compare import kv_geometry_from_config

    cfg = {"text_config": {"head_dim": 128, "num_hidden_layers": 4, "num_key_value_heads": 8}}
    assert kv_geometry_from_config(cfg) == (4, 8, 128)


def test_compare_kv_control_gate_skip_names_real_remedy(monkeypatch, tmp_path):
    """Bug: the gate tells a `compare kv` user to "drop --control", a flag that command lacks.

    Drives a stock config through the REAL score_kv_config gate (nothing scoring-side patched).
    """
    import mlx.core as mx

    from mlx_quant_fidelity.corpora.provenance import Corpus, CorpusProvenance
    from mlx_quant_fidelity.probes import kv as kvmod

    monkeypatch.setattr(kvmod, "compute_safe_caps_gb", lambda: (1, 2))
    monkeypatch.setattr(kvmod, "_max_working_set_bytes", lambda: 0)
    args = types.SimpleNamespace(
        model_type="llama",
        vocab_size=128_000,
        num_hidden_layers=2,
        num_key_value_heads=2,
        head_dim=64,
    )
    prov = CorpusProvenance("x", "test", "m", 4096, 4096, "none", "drop", "raw", 4096)
    corpus = Corpus(chunks=(mx.arange(8) % 3,), provenance=prov)
    monkeypatch.setattr(cmp, "install_memory_caps", lambda: (0, 0))
    monkeypatch.setattr(
        cmp, "preload_check", lambda model, revision, *, allow_custom_code: PreloadResult({}, None)
    )
    monkeypatch.setattr(
        cmp,
        "_load_model",
        lambda model_id, revision, **_: (types.SimpleNamespace(args=args), object()),
    )
    monkeypatch.setattr(cmp, "_kv_dims", lambda model: (2, 2, 64))
    monkeypatch.setattr(
        cmp, "_load_corpus_for_kv", lambda tokenizer, model_id, max_chunks, *, chunk_length: corpus
    )
    report = cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    row = report.results[0]
    assert row.status == "skipped"
    reason = row.excluded_reason or ""
    assert "--control" not in reason
    assert "--chunk-length" in reason
    # 0.7 GiB = 751,619,276 bytes over 10 * 128,000 * 4 a position: 146 positions. The control
    # lane's few KB a token do not change that.
    assert (
        "The longest --chunk-length that fits is 147 (every stock row is ranked on its "
        "quantizer-only control lane, which needs its own cache at this window); see docs/"
    ) in reason


def test_compare_kv_non_finite_metric_becomes_failed_row(monkeypatch, tmp_path):
    """Bug: a NaN-metric config aborts the whole compare instead of being isolated as failed."""
    from mlx_quant_fidelity.errors import NonFiniteMetricError

    reports = {
        (4, 64): NonFiniteMetricError("per-position KL contains non-finite values"),
        (8, 64): _fid((8, 64), 0.01),
    }
    _patch_kv_compare(monkeypatch, reports)
    report = cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    failed = next(r for r in report.results if r.label == "4:64")
    assert failed.status == "failed"
    assert failed.error_type == "NonFiniteMetricError"
    assert failed.point is None
    assert "4:64" not in report.frontier


def test_compare_kv_reports_config_progress(monkeypatch, tmp_path):
    """Reds if a multi-config compare gives no per-config progress line."""
    reports = {(4, 64): _fid((4, 64), 0.09), (8, 64): _fid((8, 64), 0.01)}
    _patch_kv_compare(monkeypatch, reports)
    seen: list[str] = []
    cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path, progress=seen.append)
    assert seen == ["[1/2] 4:64", "[2/2] 8:64"]


def test_compare_kv_unavailable_method_is_a_failed_row_and_the_run_continues(monkeypatch, tmp_path):
    """Reds if a missing port aborts the run, or is only found (as a failed row) after the load."""
    import sys

    from mlx_quant_fidelity.errors import MethodUnavailableError

    monkeypatch.setitem(sys.modules, "turboquant_mlx", None)  # port absent
    reports = {(4, 64): _fid((4, 64), 0.02), (8, 64): _fid((8, 64), 0.01)}
    calls = _patch_kv_compare(monkeypatch, reports)
    report = cmp.compare_kv_fidelity(
        "m",
        [
            StockKVMethod(bits=4, group_size=64),
            TurboQuantKVMethod(bits=4),
            StockKVMethod(bits=8, group_size=64),
        ],
        artifacts_dir=tmp_path,
    )
    by_label = {r.label: r for r in report.results}
    assert by_label["turboquant:4"].status == "failed"
    assert by_label["turboquant:4"].error_type == MethodUnavailableError.__name__
    assert by_label["4:64"].status == by_label["8:64"].status == "ok"
    assert (4, 42) not in calls  # never handed to score_kv_config


def test_compare_kv_all_methods_unavailable_never_loads_the_model(monkeypatch, tmp_path):
    """Reds if the model is loaded just to record that every method is unavailable."""
    import sys

    monkeypatch.setitem(sys.modules, "turboquant_mlx", None)
    _patch_kv_compare(monkeypatch, {})

    def boom(*_a, **_k):
        raise AssertionError("model loaded although no method can run")

    monkeypatch.setattr(cmp, "_load_model", boom)
    report = cmp.compare_kv_fidelity(
        "m", [TurboQuantKVMethod(bits=4), TurboQuantKVMethod(bits=3)], artifacts_dir=tmp_path
    )
    assert {r.status for r in report.results} == {"failed"}


def test_compare_kv_forwards_quantize_start_and_control(monkeypatch, tmp_path):
    """Reds if compare_kv_fidelity stops handing quantize_start (or control) to score_kv_config:
    every row would silently be measured in stress mode while the comparison claims deployment."""
    _patch_kv_compare(monkeypatch, {})
    seen: dict[str, dict[str, object]] = {}

    def fake_score(model, corpus, *, method, **kw):  # type: ignore[return]
        seen[method.label] = kw
        start = kw.get("quantize_start", 0)  # absent kw -> stress, like the real default
        return dataclasses.replace(
            _fid((method.params["bits"], method.params["group_size"]), 0.05),
            quantize_start=start,
            quantize_mode="stress" if start == 0 else "deployment",
        )

    monkeypatch.setattr(cmp, "score_kv_config", fake_score)
    report = cmp.compare_kv_fidelity(
        "m", [(4, 64), (8, 64)], quantize_start=8, artifacts_dir=tmp_path
    )
    assert {k: (v["quantize_start"], v["control"]) for k, v in seen.items()} == {
        "4:64": (8, True),
        "8:64": (8, True),
    }
    for result in report.results:
        assert result.report is not None
        assert (result.report.quantize_start, result.report.quantize_mode) == (8, "deployment")


def test_sweep_bits_is_the_stock_bit_list():
    # bug caught: a second, hand-copied bit list that drifts from the stock method's own
    from mlx_quant_fidelity.probes.kv_methods import _STOCK_BITS

    assert cmp._SWEEP_BITS is _STOCK_BITS


def test_compare_kv_loads_exactly_the_checked_commit(monkeypatch, tmp_path):
    """Bug: compare kv loads the user revision (None -> main) rather than the commit the
    pre-load check inspected, so a repo swapped in between is loaded unchecked."""
    import huggingface_hub

    snap = tmp_path / "hub" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps({"vocab_size": 3}))
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", lambda *a, **k: str(snap / "config.json")
    )
    monkeypatch.setattr(cmp, "install_memory_caps", lambda: (0, 0))
    seen = {}

    class _StopError(Exception):
        pass

    def fake_load(model_id, revision, **_):
        seen["revision"] = revision
        raise _StopError

    monkeypatch.setattr(cmp, "_load_model", fake_load)
    with pytest.raises(_StopError):
        cmp.compare_kv_fidelity("org/m", [(4, 64), (8, 64)], artifacts_dir=tmp_path / "art")
    assert seen["revision"] == "abc123"


def test_compare_kv_resume_never_imports_a_squatter_turboquant(monkeypatch, tmp_path):
    """Bug: the resume identity calls provenance(), which imported turboquant_mlx without the
    install-source check, so a squatter distribution executed its code on a plain re-run."""
    import sys

    from mlx_quant_fidelity.probes.kv_methods import TurboQuantKVMethod

    monkeypatch.delitem(sys.modules, "turboquant_mlx", raising=False)
    monkeypatch.setattr("mlx_quant_fidelity.probes.kv_methods._turboquant_installed", lambda: True)
    monkeypatch.setattr(
        "mlx_quant_fidelity.probes.kv_methods._turboquant_direct_url",
        lambda: json.dumps({"url": "https://github.com/someone/turboquant-mlx", "vcs_info": {}}),
    )
    real_import = __import__

    def guarded(name, *a, **k):
        if name.split(".")[0] == "turboquant_mlx":
            raise AssertionError("turboquant_mlx imported during the resume-identity check")
        return real_import(name, *a, **k)

    monkeypatch.setattr("builtins.__import__", guarded)
    _patch_kv_compare(monkeypatch, {(4, 64): _fid((4, 64), 0.05)})
    tq = TurboQuantKVMethod(bits=4)
    (tmp_path / cmp._kv_partial_filename(tq)).write_text(json.dumps({"status": "ok"}))
    result = cmp.compare_kv_fidelity("org/m", [(4, 64), tq], artifacts_dir=tmp_path)
    assert "turboquant_mlx" not in sys.modules
    failed = [r for r in result.results if r.status == "failed"]
    assert failed
    assert all("squatter" in (r.message or "") for r in failed)
    assert "https git install" in failed[0].message


def test_compare_kv_schema_4_partial_recomputes(monkeypatch, tmp_path):
    """Bug: a 0.9-era partial (report provenance without bos_policy / dataset_revision /
    n_tokens) resumes into a report that silently lacks the new provenance."""
    rep = _fid((4, 64), 0.09)
    (tmp_path / "4_64.json").write_text(
        _kv_partial_with_identity(rep, 1000, bits=4, group_size=64, schema_version=4)
    )
    reports = {(4, 64): _fid((4, 64), 0.09), (8, 64): _fid((8, 64), 0.01)}
    calls = _patch_kv_compare(monkeypatch, reports)
    cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    assert (4, 64) in calls


def test_compare_kv_carries_the_caps_warning_into_every_config_report(monkeypatch, tmp_path):
    """Bug: compare kv drops install_memory_caps' result, so an unbounded run (caps not
    installed on a device that reports a working set) looks the same as a bounded one."""
    from mlx_quant_fidelity import _memory_caps

    reports = {(4, 64): _fid((4, 64), 0.09), (8, 64): _fid((8, 64), 0.01)}
    _patch_kv_compare(monkeypatch, reports)  # install_memory_caps -> (0, 0)
    monkeypatch.setattr(
        _memory_caps.mx, "device_info", lambda: {"max_recommended_working_set_size": 25 * 1024**3}
    )
    report = cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    assert len(report.results) == 2
    for result in report.results:
        assert result.report is not None
        assert any("memory caps could not be installed" in w for w in result.report.warnings)


def test_compare_kv_adds_no_caps_warning_when_caps_are_installed(monkeypatch, tmp_path):
    """Bug: the caps warning is attached to every run, not only an unbounded one."""
    reports = {(4, 64): _fid((4, 64), 0.09), (8, 64): _fid((8, 64), 0.01)}
    _patch_kv_compare(monkeypatch, reports)
    monkeypatch.setattr(cmp, "install_memory_caps", lambda: (20, 22))
    report = cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    for result in report.results:
        assert result.report is not None
        assert not any("memory caps" in w for w in result.report.warnings)


@pytest.mark.parametrize("allow", [True, False])
def test_compare_kv_passes_allow_custom_code_to_the_model_load(monkeypatch, tmp_path, allow):
    """Bug: compare kv drops --allow-custom-code before the tokenizer load, so an opted-in run
    still refuses a tokenizer that ships its own code (the default must stay False)."""
    _patch_kv_compare(monkeypatch, {})
    received: list[object] = []

    class _StopError(Exception):
        pass

    def recording_load_model(model_id, revision, **kw):
        received.append(kw.get("allow_custom_code", "<not passed>"))
        raise _StopError

    monkeypatch.setattr(cmp, "_load_model", recording_load_model)
    kwargs = {"allow_custom_code": True} if allow else {}
    with pytest.raises(_StopError):
        cmp.compare_kv_fidelity("org/m", [(4, 64), (8, 64)], artifacts_dir=tmp_path, **kwargs)
    assert received == [allow]


# ── K and V widths: compare costs, unmodelled layouts, old signatures, partials ───────────────

_V2_LAYOUT = KVLayout(k_dim=192, v_dim=128, modelled=True)
_UNMODELLED_LAYOUT = KVLayout(k_dim=None, v_dim=None, modelled=False)
# DeepSeek-V2-Lite's config.json at a33a8ad (the committed sample's pin); head_dim is absent.
_V2_CONFIG = {
    "model_type": "deepseek_v2",
    "hidden_size": 2048,
    "num_attention_heads": 16,
    "num_key_value_heads": 16,
    "num_hidden_layers": 27,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,
    "kv_lora_rank": 512,
}


def _two_stock_reports():
    return {(4, 64): _fid((4, 64), 0.09), (8, 64): _fid((8, 64), 0.01)}


def test_compare_cost_uses_both_widths(monkeypatch, tmp_path):
    """Bug: compare costs a row without v_dim, so V is counted at K's 192 (4:64 would cost
    432·384·0.5625 = 93312) instead of 432·(192+128)·0.5625 = 77760; 8:64 is 432·320·1.0625.
    Bug: the resolver reads DeepSeek-V2's args wrong (K at 128, 4:64 then costs 62208). Only the
    load and the scoring are faked; the widths come from the real resolver over V2's args."""
    report = _compare_on_args(monkeypatch, tmp_path, real_dims=True, **_V2_CONFIG)
    by_label = {r.label: r for r in report.results}
    assert by_label["4:64"].point.cost_bytes == 77760
    assert by_label["8:64"].point.cost_bytes == 146880


def test_compare_latent_layout_is_cost_unavailable(monkeypatch, tmp_path):
    """Bug: a layout the resolver cannot state is costed at hidden // heads and ranked on a
    number that is not its stored bytes."""
    _patch_kv_compare(monkeypatch, _two_stock_reports(), dims=(27, 16, 128))
    monkeypatch.setattr(cmp, "_kv_layout", lambda model: _UNMODELLED_LAYOUT)
    report = cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    assert [(r.status, r.point, r.excluded_reason) for r in report.results] == [
        ("ok", None, "cost unavailable"),
        ("ok", None, "cost unavailable"),
    ]
    assert report.frontier == ()


def _compare_on_args(monkeypatch, tmp_path, *, real_dims=False, **fields):
    """Run compare kv on stock 4:64 and 8:64 with the real layout resolver over these args.

    ``real_dims`` keeps the real ``_kv_dims`` too, so the KV heads and key width are read from
    the same args instead of a fixed (27, 16, 128); the model then carries one placeholder per
    ``num_hidden_layers`` for mlx-lm's ``make_prompt_cache`` to count."""
    real_kv_dims = cmp._kv_dims
    _patch_kv_compare(monkeypatch, _two_stock_reports(), dims=(27, 16, 128))
    model = types.SimpleNamespace(args=types.SimpleNamespace(**fields))
    if real_dims:
        monkeypatch.setattr(cmp, "_kv_dims", real_kv_dims)
        model.layers = [None] * fields["num_hidden_layers"]
    monkeypatch.setattr(cmp, "_load_model", lambda model_id, revision, **_: (model, object()))
    return cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)


def test_compare_minicpm3_is_cost_unavailable(monkeypatch, tmp_path):
    """minicpm3 caches V at hidden_size // num_attention_heads (mlx-lm minicpm3.py:52); no field
    of its config states that width. Bug: compare reads its MLA fields as cache widths, or costs
    it at hidden // heads, and ranks a number."""
    report = _compare_on_args(
        monkeypatch,
        tmp_path,
        model_type="minicpm3",
        qk_nope_head_dim=64,
        qk_rope_head_dim=32,
        kv_lora_rank=256,
        hidden_size=2560,
        num_attention_heads=40,
    )
    assert {(r.point, r.excluded_reason) for r in report.results} == {(None, "cost unavailable")}


def test_compare_mimo_v2_flash_is_cost_unavailable(monkeypatch, tmp_path):
    """mimo_v2_flash picks its K/V widths per layer, full vs sliding-window attention (mlx-lm
    mimo_v2_flash.py:61-72), so one width pair cannot cost it. Bug: compare costs it on one pair."""
    report = _compare_on_args(
        monkeypatch,
        tmp_path,
        model_type="mimo_v2_flash",
        head_dim=192,
        v_head_dim=128,
        swa_head_dim=192,
        swa_v_head_dim=128,
    )
    assert {(r.point, r.excluded_reason) for r in report.results} == {(None, "cost unavailable")}


def test_old_signature_method_on_asymmetric_model_is_a_failed_row(monkeypatch, tmp_path):
    """Bug: v_dim is left out on a K != V model, so a method written against the older signature
    is silently costed with V at K's width; or its TypeError aborts the run instead of being
    that config's failed row. Only the load is faked; score_kv_config is the real one."""
    monkeypatch.setattr(cmp, "install_memory_caps", lambda: (0, 0))
    monkeypatch.setattr(
        cmp, "preload_check", lambda model, revision, *, allow_custom_code: PreloadResult({}, None)
    )
    model = types.SimpleNamespace(args=types.SimpleNamespace(**_V2_CONFIG))
    monkeypatch.setattr(cmp, "_load_model", lambda model_id, revision, **_: (model, object()))
    monkeypatch.setattr(cmp, "_kv_dims", lambda model: (27, 16, 192))
    monkeypatch.setattr(
        cmp, "_load_corpus_for_kv", lambda tok, model_id, max_chunks, *, chunk_length: object()
    )
    report = cmp.compare_kv_fidelity(
        "org/v2", [FakeKVMethod(), StockKVMethod(bits=4, group_size=64)], artifacts_dir=tmp_path
    )
    row = next(r for r in report.results if r.label == "fake:1")
    assert row.status == "failed"
    assert row.error_type == "TypeError"
    assert "v_dim" in row.message


def test_old_signature_method_on_an_expanded_type_with_equal_widths_is_costed(
    monkeypatch, tmp_path
):
    """Bug: compare's cost call hands v_dim=192 to a method with the old signature on a
    deepseek_v2 model whose K (128 + 64) and V are both 192 (the key width is not compared),
    so its row fails with TypeError instead of being ranked. Only the load and the scoring are
    faked; the widths come from the real resolver over the args. By hand: the fake costs
    100 B per layer · 27 layers = 2700; stock 4:64 costs 432·(192 + 192)·0.5625 = 93312."""
    real_kv_dims = cmp._kv_dims
    reports = {(1, None): _fid((1, 64), 0.05), (4, 64): _fid((4, 64), 0.09)}
    _patch_kv_compare(monkeypatch, reports)
    model = types.SimpleNamespace(
        args=types.SimpleNamespace(**{**_V2_CONFIG, "v_head_dim": 192}),
        layers=[None] * 27,
    )
    monkeypatch.setattr(cmp, "_load_model", lambda model_id, revision, **_: (model, object()))
    monkeypatch.setattr(cmp, "_kv_dims", real_kv_dims)
    report = cmp.compare_kv_fidelity(
        "org/v2", [FakeKVMethod(), StockKVMethod(bits=4, group_size=64)], artifacts_dir=tmp_path
    )
    by_label = {r.label: r for r in report.results}
    assert by_label["fake:1"].status == "ok"
    assert by_label["fake:1"].point.cost_bytes == 2700
    assert by_label["4:64"].point.cost_bytes == 93312


def test_schema_6_partial_with_old_cost_recomputes(monkeypatch, tmp_path):
    """Bug: the partial schema stays 6, so a 4:64 partial costed with K and V at one shared width
    (hidden // heads = 128) resumes and is ranked at its old 62208 (432·256·0.5625) instead of
    being scored again at 77760."""
    (tmp_path / "4_64.json").write_text(
        _kv_partial_with_identity(
            _fid((4, 64), 0.09), 62208, bits=4, group_size=64, schema_version=6
        )
    )
    calls = _patch_kv_compare(monkeypatch, _two_stock_reports(), dims=(27, 16, 192))
    monkeypatch.setattr(cmp, "_kv_layout", lambda model: _V2_LAYOUT)
    report = cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    assert (4, 64) in calls
    row = next(r for r in report.results if r.label == "4:64")
    assert row.point.cost_bytes == 77760


def test_schema_7_partial_with_padded_bytes_recomputes(monkeypatch, tmp_path):
    """Bug: the partial schema stays 7, so a stock partial whose measured bytes include unused
    buffer space (289 against 288) resumes and the report shows 289."""
    old = dataclasses.replace(_fid((4, 64), 0.09), measured_kv_bytes_per_token=289)
    new = dataclasses.replace(_fid((4, 64), 0.09), measured_kv_bytes_per_token=288)
    (tmp_path / "4_64.json").write_text(
        _kv_partial_with_identity(old, 1000, bits=4, group_size=64, schema_version=7)
    )
    calls = _patch_kv_compare(monkeypatch, {(4, 64): new, (8, 64): _fid((8, 64), 0.01)})
    report = cmp.compare_kv_fidelity("m", [(4, 64), (8, 64)], artifacts_dir=tmp_path)
    assert calls == [(4, 64), (8, 64)]
    row = next(r for r in report.results if r.label == "4:64")
    assert row.report.measured_kv_bytes_per_token == 288


def test_geometry_from_config_is_the_key_width_on_deepseek_v2():
    """Bug: head_dim stays hidden // heads = 128 on deepseek_v2, whose cache holds K at 192."""
    assert cmp.kv_geometry_from_config(_V2_CONFIG) == (27, 16, 192)


def test_v_dim_from_config_reads_the_value_width():
    """Bug: the sweep and the budget have no value width to pass, so V is costed at K's 192."""
    assert cmp.kv_v_dim_from_config(_V2_CONFIG) == 128


def test_v_dim_from_config_is_none_without_mla_fields():
    """Bug: a K == V model gets a v_dim, which an old-signature method cannot take."""
    flat = {"num_hidden_layers": 16, "num_attention_heads": 32, "hidden_size": 2048}
    assert cmp.kv_v_dim_from_config(flat) is None


@pytest.mark.parametrize(
    "config",
    [
        pytest.param({**_V2_CONFIG, "model_type": "deepseek_v3"}, id="deepseek_v3-latent"),
        pytest.param(
            {
                # hidden / heads also sit at the top level, so a layout reader that skips the
                # nested MLA fields derives 2048 // 16 = 128 and the head_dim check reds.
                "model_type": "kimi_k25",
                "hidden_size": 2048,
                "num_attention_heads": 16,
                "text_config": {k: v for k, v in _V2_CONFIG.items() if k != "model_type"},
            },
            id="kimi_k25-text_config",
        ),
        pytest.param(
            {k: v for k, v in _V2_CONFIG.items() if k != "qk_rope_head_dim"},
            id="deepseek_v2-missing-qk_rope",
        ),
    ],
)
def test_geometry_from_config_has_no_head_dim_on_an_unmodelled_layout(config):
    """Bug: a latent cache (K is kv_lora_rank there) or a deepseek_v2 config missing a width is
    swept and budgeted at hidden // heads = 128, a width its cache does not hold."""
    assert cmp.kv_geometry_from_config(config)[2] is None
    assert cmp.kv_v_dim_from_config(config) is None


def test_budget_filter_counts_both_widths():
    """Bug: the budget costs V at K's width, or K at 128: 4:64 then costs 93312 or 62208, and
    62208 would keep it under 70000. Both widths: 4:64 is 432·320·0.5625 = 77760 (over),
    2:64 is 432·320·0.3125 = 43200 (under)."""
    kept, skipped = cmp.filter_configs_by_kv_budget(
        [(2, 64), (4, 64)],
        n_layers=27,
        n_kv_heads=16,
        head_dim=192,
        v_dim=128,
        max_kv_bytes_per_token=70000,
    )
    assert kept == [(2, 64)]
    assert skipped[0][0] == "4:64"
    assert "77760" in skipped[0][1]
