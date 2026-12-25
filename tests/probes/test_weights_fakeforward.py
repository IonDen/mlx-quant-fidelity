"""Offline fake-forward tests for the weight-quant probe (no real model load)."""

import decimal
import json
import math

import mlx.core as mx
import numpy as np
import pytest

# Bound here, at collection, so these tests can run the real one: a fixture replaces the
# package's own name with a refusal for every test.
from huggingface_hub import snapshot_download as real_snapshot_download

from mlx_quant_fidelity.corpora.provenance import Corpus, CorpusProvenance
from mlx_quant_fidelity.errors import (
    CorpusError,
    ExactZeroError,
    InsufficientMemoryError,
    ModelMismatchError,
)
from mlx_quant_fidelity.probes._preload import PreloadResult
from mlx_quant_fidelity.probes.weights import (
    TOKENIZER_ASSUMPTION_WARNING,
    QuantMeta,
    _gate_configs,
    _leaf_modules,
    _preflight_memory,
    _resolve_weight_bytes,
    _score_weight_chunk,
    _tokenizer_warnings,
    bits_per_weight,
    extract_quant_meta,
    measure_weight_fidelity,
    measured_geometry,
)


@pytest.fixture(autouse=True)
def _pinned_device(monkeypatch):
    """Hermetic device: the memory pre-flight reads mx.device_info() directly, so pin the 32 GB
    M1 Max working set instead of whatever the host (or a small CI runner) reports. Tests that
    exercise the gate override it."""
    monkeypatch.setattr(
        mx, "device_info", lambda: {"max_recommended_working_set_size": 26_800_603_136}
    )


def test_extract_native_quantization():
    meta = extract_quant_meta({"quantization": {"group_size": 64, "bits": 4, "mode": "affine"}})
    assert meta == QuantMeta(bits=4, group_size=64, mode="affine", per_layer=False)


def test_extract_per_layer_native_quantization():
    cfg = {"quantization": {"group_size": 64, "bits": 4, "model.layers.0.mlp": {"bits": 8}}}
    meta = extract_quant_meta(cfg)
    assert meta is not None
    assert meta.bits == 4
    assert meta.per_layer is True


def test_extract_hf_quantization_config():
    meta = extract_quant_meta({"quantization_config": {"quant_method": "awq", "bits": 4}})
    assert meta is not None
    assert meta.bits == 4
    assert meta.mode == "awq"


def test_extract_nested_text_config():
    cfg = {"text_config": {"quantization": {"group_size": 32, "bits": 8, "mode": "affine"}}}
    meta = extract_quant_meta(cfg)
    assert meta is not None
    assert meta.bits == 8
    assert meta.group_size == 32


def test_extract_returns_none_when_not_quantized():
    assert extract_quant_meta({"model_type": "llama", "vocab_size": 128256}) is None


def test_extract_rejects_bool_bits():
    # bool is a subclass of int but is not a valid bits value -> treated as unknown
    meta = extract_quant_meta({"quantization": {"bits": True, "group_size": 64}})
    assert meta is not None
    assert meta.bits is None


def test_extract_empty_native_block_is_quantized_with_unknown_bits():
    # {"quantization": {}} declares quantization (key present) but carries no params:
    # returns a non-None QuantMeta with bits=None. The gate rejects bits=None with
    # ModelMismatchError; see test_gate_rejects_unknown_bits.
    meta = extract_quant_meta({"quantization": {}})
    assert meta is not None
    assert meta.bits is None
    assert meta.per_layer is False


class _FakeWeightModel:
    """No-cache forward returning a fixed one-hot-peaked logit tensor (peak index `peak`)."""

    def __init__(self, peak: int):
        self._peak = peak

    def __call__(self, inp):  # inp [1, L]; returns [1, L, 3]
        length = inp.shape[1]
        out = mx.zeros((1, length, 3))
        out[:, :, self._peak] = 5.0
        return out


def test_score_weight_chunk_detects_divergence():
    ids = mx.array([0, 1, 2])  # vocab=3; targets [1, 2]
    kl, flips, ref_nll, quant_nll = _score_weight_chunk(
        _FakeWeightModel(0), _FakeWeightModel(1), ids
    )
    mx.eval(kl, flips, ref_nll, quant_nll)
    assert kl.shape == (2,)  # L-1 teacher-forced positions
    # ref peak [5,0,0] vs quant peak [0,5,0] -> per-position KL(ref||quant) ~ 4.90 nats (hand-computed)
    assert math.isclose(float(kl.mean()), 4.90, abs_tol=0.02)
    assert int(flips.astype(mx.int32).sum()) == 2  # both positions flip
    # A bypass that called ref_model twice would give KLD 0 -> this assertion goes red.


def test_score_weight_chunk_identical_is_zero():
    ids = mx.array([0, 1, 2])
    kl, _flips, _r, _q = _score_weight_chunk(_FakeWeightModel(0), _FakeWeightModel(0), ids)
    mx.eval(kl)
    assert float(kl.mean()) == 0.0


class _FakeLogitsModel:
    """No-cache forward returning a fixed logit row broadcast over all positions."""

    def __init__(self, row):
        self._row = mx.array(row)

    def __call__(self, inp):  # inp [1, L]; returns [1, L, V]
        length = inp.shape[1]
        return mx.broadcast_to(self._row, (1, length, self._row.shape[0]))


def test_score_weight_chunk_respects_kl_direction():
    # asymmetric pair so KL(P_ref || Q_quant) != KL(Q_quant || P_ref); a ref/quant swap is detectable
    from mlx_quant_fidelity.metrics import kl_divergence

    ref = _FakeLogitsModel([3.0, 1.0, 0.0])
    quant = _FakeLogitsModel([0.0, 0.5, 2.0])
    ids = mx.array([0, 1, 2])
    kl_probe = _score_weight_chunk(ref, quant, ids)[0]
    # the probe must compute KL(P_ref || Q_quant): compare to the metric on the same logit rows
    ref_logits = mx.broadcast_to(mx.array([3.0, 1.0, 0.0]), (2, 3))  # L-1 = 2 positions
    quant_logits = mx.broadcast_to(mx.array([0.0, 0.5, 2.0]), (2, 3))
    kl_metric = kl_divergence(ref_logits, quant_logits)
    kl_swapped = kl_divergence(quant_logits, ref_logits)
    mx.eval(kl_probe, kl_metric, kl_swapped)
    assert math.isclose(
        float(kl_probe.mean()), float(kl_metric.mean()), abs_tol=1e-5
    )  # correct direction
    assert not math.isclose(
        float(kl_metric.mean()), float(kl_swapped.mean()), abs_tol=0.05
    )  # asymmetric


_Q_NATIVE = {
    "model_type": "llama",
    "vocab_size": 128,
    "quantization": {"bits": 4, "group_size": 64},
}
_REF_FP = {"model_type": "llama", "vocab_size": 128}


def test_gate_passes_and_records_reference_bits_when_reference_quantized():
    ref_q8 = {
        "model_type": "llama",
        "vocab_size": 128,
        "quantization": {"bits": 8, "group_size": 64},
    }
    meta, reference_bits = _gate_configs(quant_config=_Q_NATIVE, reference_config=ref_q8)
    assert meta.bits == 4
    assert reference_bits == 8


def test_gate_passes_for_full_precision_reference():
    meta, reference_bits = _gate_configs(quant_config=_Q_NATIVE, reference_config=_REF_FP)
    assert meta.bits == 4
    assert reference_bits is None


def test_gate_rejects_unquantized_quant_repo():
    with pytest.raises(ModelMismatchError, match="no quantization"):
        _gate_configs(quant_config=_REF_FP, reference_config=_REF_FP)


def test_gate_rejects_model_type_mismatch():
    bad = {"model_type": "qwen2", "vocab_size": 128}
    with pytest.raises(ModelMismatchError, match="model_type"):
        _gate_configs(quant_config=_Q_NATIVE, reference_config=bad)


def test_gate_rejects_vocab_size_mismatch():
    bad = {"model_type": "llama", "vocab_size": 99}
    with pytest.raises(ModelMismatchError, match="vocab_size"):
        _gate_configs(quant_config=_Q_NATIVE, reference_config=bad)


class _Tok:
    def __init__(self, bos, eos):
        self.bos_token_id = bos
        self.eos_token_id = eos


def test_tokenizer_warnings_standing_plus_mismatch():
    same = _tokenizer_warnings(_Tok(1, 2), _Tok(1, 2))
    assert same == [TOKENIZER_ASSUMPTION_WARNING]
    # eos mismatch
    diff_eos = _tokenizer_warnings(_Tok(1, 2), _Tok(1, 9))
    assert len(diff_eos) == 2
    assert any("eos" in w for w in diff_eos)
    # bos mismatch (independent check — a misspelled attr in the comprehension would pass eos but fail here)
    diff_bos = _tokenizer_warnings(_Tok(9, 2), _Tok(1, 2))
    assert len(diff_bos) == 2
    assert any("bos" in w for w in diff_bos)
    # both mismatch
    diff_both = _tokenizer_warnings(_Tok(9, 9), _Tok(1, 2))
    assert len(diff_both) == 3


def test_gate_rejects_both_none_model_type():
    """Two configs that both omit model_type must not silently pass as 'matched'."""
    quant_no_type = {"vocab_size": 128, "quantization": {"bits": 4, "group_size": 64}}
    ref_no_type = {"vocab_size": 128}
    with pytest.raises(ModelMismatchError, match="model_type"):
        _gate_configs(quant_config=quant_no_type, reference_config=ref_no_type)


def test_gate_rejects_both_none_vocab_size():
    """Two configs that both omit vocab_size must not silently pass as 'matched'."""
    quant_no_vocab = {"model_type": "llama", "quantization": {"bits": 4, "group_size": 64}}
    ref_no_vocab = {"model_type": "llama"}
    with pytest.raises(ModelMismatchError, match="vocab_size"):
        _gate_configs(quant_config=quant_no_vocab, reference_config=ref_no_vocab)


def test_gate_rejects_unknown_bits():
    """A quantization block with no 'bits' key must be rejected at the gate, not passed through."""
    quant_no_bits = {"model_type": "llama", "vocab_size": 128, "quantization": {}}
    with pytest.raises(ModelMismatchError, match="bits"):
        _gate_configs(quant_config=quant_no_bits, reference_config=_REF_FP)


def test_resolve_weight_bytes_local_dir(tmp_path):
    # standard HF sharded naming, summed across shards
    (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"x" * 2048)
    (tmp_path / "model-00002-of-00002.safetensors").write_bytes(b"x" * 1024)
    (tmp_path / "tokenizer.json").write_bytes(b"y" * 10)  # not summed (only model*.safetensors)
    assert _resolve_weight_bytes(str(tmp_path), None) == 3072


def test_resolve_weight_bytes_none_when_no_weights(tmp_path):
    assert _resolve_weight_bytes(str(tmp_path), None) is None


def test_preflight_raises_when_over_budget(monkeypatch):
    from mlx_quant_fidelity.probes import weights as w

    monkeypatch.setattr(
        w.mx, "device_info", lambda: {"max_recommended_working_set_size": 10 * 1024**3}
    )
    with pytest.raises(InsufficientMemoryError, match="exceed"):
        _preflight_memory(quant_bytes=6 * 1024**3, reference_bytes=6 * 1024**3)


def test_preflight_silent_when_within_budget(monkeypatch):
    from mlx_quant_fidelity.probes import weights as w

    monkeypatch.setattr(
        w.mx, "device_info", lambda: {"max_recommended_working_set_size": 32 * 1024**3}
    )
    _preflight_memory(quant_bytes=4 * 1024**3, reference_bytes=14 * 1024**3)  # no raise


def test_preflight_skips_when_size_unknown(monkeypatch):
    from mlx_quant_fidelity.probes import weights as w

    monkeypatch.setattr(w.mx, "device_info", lambda: {"max_recommended_working_set_size": 1})
    # Spec change: an unknown size no longer skips silently; the caller gets a warning to surface.
    warning = _preflight_memory(quant_bytes=None, reference_bytes=14 * 1024**3)
    assert warning is not None
    assert "memory pre-flight skipped" in warning


# ---------------------------------------------------------------------------
# Orchestration tests (measure_weight_fidelity)
# ---------------------------------------------------------------------------


def _corpus(n_chunks: int, chunk_len: int = 4) -> Corpus:
    # Token ids stay below the fake models' vocabulary of 3: a target of 3 reads past the logits.
    chunks = tuple(mx.arange(chunk_len) % 3 for _ in range(n_chunks))
    prov = CorpusProvenance(
        "x", "test", "org/m-bf16", chunk_len, chunk_len, "none", "drop", "raw", chunk_len * n_chunks
    )
    return Corpus(chunks=chunks, provenance=prov)


def _patch_loads(monkeypatch, ref_peak, quant_peak, *, calls, ref_quantized=False, sizes=1000):
    """Patch weights.* so two fake models load with known configs; record call order.

    Returns ``(quant_fake, handed)``: the fake quantized-model instance, and a list that
    records which model instance ``measured_geometry``/``bits_per_weight`` were each called
    with (as ``("geometry", model)`` / ``("bpw", model)`` tuples) — separate from ``calls``
    so tests asserting ``calls == [...]`` against plain strings are unaffected.
    """
    import mlx_lm

    from mlx_quant_fidelity.probes import weights as w

    monkeypatch.setattr(w, "install_memory_caps", lambda: calls.append("caps") or (0, 0))
    # host-independent: the fake install returns (0, 0), which on a real Mac would add the
    # "caps not installed" warning and disturb the warning-order assertions.
    monkeypatch.setattr(w, "caps_warning", lambda installed: None)
    monkeypatch.setattr(w, "_resolve_weight_bytes", lambda *a, **k: sizes)
    monkeypatch.setattr(w, "_hub_weight_bytes", lambda *a, **k: sizes)  # never reach the network
    ref_fake = _FakeWeightModel(ref_peak)
    quant_fake = _FakeWeightModel(quant_peak)
    # The fake models are plain objects, not nn.Modules — keep the real geometry/bpw helpers
    # from ever touching them; individual tests override these where they need to. Record the
    # model instance each helper receives so a test can pin it's the quantized model, not the
    # reference.
    handed: list[tuple[str, object]] = []
    monkeypatch.setattr(w, "_leaf_modules", lambda model: [])
    monkeypatch.setattr(
        w,
        "measured_geometry",
        lambda model, **_: handed.append(("geometry", model)) or (((4, 64, 3),), 0),
    )
    monkeypatch.setattr(
        w, "bits_per_weight", lambda model, **_: handed.append(("bpw", model)) or 4.5
    )
    ref_cfg = {"model_type": "llama", "vocab_size": 3}
    if ref_quantized:
        ref_cfg = {**ref_cfg, "quantization": {"bits": 8, "group_size": 64}}
    cfgs = {
        "ref": ref_cfg,
        "quant": {
            "model_type": "llama",
            "vocab_size": 3,
            "quantization": {"bits": 4, "group_size": 64},
        },
    }
    toks = type("T", (), {"bos_token_id": 1, "eos_token_id": 2})()
    monkeypatch.setattr(
        w,
        "preload_check",
        lambda model, revision, *, allow_custom_code: PreloadResult(
            cfgs["ref" if model == "ref" else "quant"], None
        ),
    )

    def fake_load(repo, **kw):
        if repo == "ref":
            calls.append("load_ref")
            return ref_fake, toks, cfgs["ref"]
        calls.append("load_quant")
        return quant_fake, toks, cfgs["quant"]

    monkeypatch.setattr(mlx_lm, "load", fake_load)
    return quant_fake, handed


def test_measure_weight_fills_measured_geometry_fields(monkeypatch):
    """Reds if the report still carries only the nominal bits (the four fields stay None)."""
    calls: list[str] = []
    _patch_loads(monkeypatch, 0, 1, calls=calls)
    report = measure_weight_fidelity("quant", "ref", corpus=_corpus(2))
    assert report.quant_geometry == ((4, 64, 3),)
    assert report.quant_n_full_precision == 0
    assert report.quant_bits_per_weight == 4.5
    assert report.quant_precision == "uniform"


def test_measure_weight_marks_mixed_precision_from_geometry(monkeypatch):
    """Reds if precision is derived from the config's nominal 4-bit instead of the measured
    geometry (this fake config says 4-bit; the measured geometry says 4/5)."""
    calls: list[str] = []
    _patch_loads(monkeypatch, 0, 1, calls=calls)
    from mlx_quant_fidelity.probes import weights as w

    monkeypatch.setattr(w, "measured_geometry", lambda model, **_: (((4, 64, 2), (5, 64, 1)), 1))
    report = measure_weight_fidelity("quant", "ref", corpus=_corpus(2))
    assert report.quant_precision == "mixed"
    assert report.quant_n_full_precision == 1


def test_measure_weight_warnings_are_ordered_tokenizer_method_reference(monkeypatch):
    """Reds if the standing method note is missing or the order drifts (Markdown determinism)."""
    from mlx_quant_fidelity.probes.weights import METHOD_NOT_RECORDED_WARNING

    calls: list[str] = []
    _patch_loads(monkeypatch, 0, 1, calls=calls, ref_quantized=True)
    report = measure_weight_fidelity("quant", "ref", corpus=_corpus(2))
    assert report.warnings[0] == TOKENIZER_ASSUMPTION_WARNING
    assert report.warnings[1] == METHOD_NOT_RECORDED_WARNING
    assert report.warnings[-1].startswith("reference is itself 8-bit")


def test_measure_weight_measures_the_quant_model_not_the_reference(monkeypatch):
    """Reds if either helper is handed the reference model — the report would describe the
    wrong model's geometry while every other assertion stayed green."""
    calls: list[str] = []
    quant_fake, handed = _patch_loads(monkeypatch, 0, 1, calls=calls)
    measure_weight_fidelity("quant", "ref", corpus=_corpus(2))
    assert handed == [("geometry", quant_fake), ("bpw", quant_fake)]


def test_measure_weight_caps_before_both_loads(monkeypatch):
    calls: list[str] = []
    _patch_loads(monkeypatch, ref_peak=0, quant_peak=1, calls=calls)
    report = measure_weight_fidelity("quant", "ref", corpus=_corpus(2))
    assert calls == ["caps", "load_ref", "load_quant"]
    assert report.n_chunks == 2
    assert report.n_positions == 6  # 2 chunks x (4-1) positions, pooled
    assert report.kl.mean > 0.1
    assert report.reference_bits is None
    assert any("share a tokenizer" in w for w in report.warnings)


def test_measure_weight_reports_device_from_device_string(monkeypatch):
    """The report's device provenance comes from device_string() -- not hardcoded/None.

    Mirrors the KV-probe device test; mutating the call site to ``device=None`` currently
    survives the suite.
    """
    from mlx_quant_fidelity.probes import weights as w

    calls: list[str] = []
    _patch_loads(monkeypatch, ref_peak=0, quant_peak=1, calls=calls)
    monkeypatch.setattr(w, "device_string", lambda: "Sentinel Chip, 99 GB")
    report = measure_weight_fidelity("quant", "ref", corpus=_corpus(1))
    assert report.device == "Sentinel Chip, 99 GB"


def test_measure_weight_records_quantized_reference_bits(monkeypatch):
    calls: list[str] = []
    _patch_loads(monkeypatch, ref_peak=0, quant_peak=1, calls=calls, ref_quantized=True)
    report = measure_weight_fidelity("quant", "ref", corpus=_corpus(1))
    assert report.reference_bits == 8
    assert any("not full precision" in w for w in report.warnings)


def test_measure_weight_exact_zero_when_identical(monkeypatch):
    calls: list[str] = []
    _patch_loads(monkeypatch, ref_peak=0, quant_peak=0, calls=calls)  # identical models
    with pytest.raises(ExactZeroError, match="identical"):
        measure_weight_fidelity("quant", "ref", corpus=_corpus(1))


def test_measure_weight_rejects_bad_max_chunks():
    with pytest.raises(CorpusError, match="max_chunks"):
        measure_weight_fidelity("quant", "ref", max_chunks=0)


def test_measure_weight_rejects_empty_corpus():
    empty = Corpus(
        chunks=(), provenance=CorpusProvenance("x", "t", "t", 4, 4, "none", "drop", "raw", 0)
    )
    with pytest.raises(CorpusError, match="no chunks"):
        measure_weight_fidelity("quant", "ref", corpus=empty)


def test_measure_weight_max_chunks_caps_provided_corpus(monkeypatch):
    calls: list[str] = []
    _patch_loads(monkeypatch, ref_peak=0, quant_peak=1, calls=calls)
    report = measure_weight_fidelity("quant", "ref", corpus=_corpus(5), max_chunks=2)
    assert report.n_chunks == 2
    assert report.n_positions == 6  # 2 chunks x (4-1) positions


# ---------------------------------------------------------------------------
# Defensive / fallback branch coverage
# ---------------------------------------------------------------------------


def test_resolve_weight_bytes_via_snapshot(tmp_path, monkeypatch):
    import huggingface_hub

    (tmp_path / "model.safetensors").write_bytes(b"z" * 512)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(tmp_path))
    assert _resolve_weight_bytes("org/some-repo", None) == 512


def test_resolve_weight_bytes_none_on_error(tmp_path, monkeypatch):
    import pathlib

    def _boom(self, pattern):
        raise OSError("boom")

    monkeypatch.setattr(pathlib.Path, "glob", _boom)
    assert _resolve_weight_bytes(str(tmp_path), None) is None


def test_preflight_skips_when_device_info_raises(monkeypatch):
    from mlx_quant_fidelity.probes import weights as w

    def _boom():
        raise RuntimeError("no device")

    monkeypatch.setattr(w.mx, "device_info", _boom)
    _preflight_memory(quant_bytes=4 * 1024**3, reference_bytes=4 * 1024**3)  # no raise


def test_preflight_skips_when_working_set_zero(monkeypatch):
    from mlx_quant_fidelity.probes import weights as w

    monkeypatch.setattr(w.mx, "device_info", dict)  # missing key -> int(...get(...,0)) == 0
    _preflight_memory(quant_bytes=4 * 1024**3, reference_bytes=4 * 1024**3)  # no raise


def test_measure_weight_rejects_single_token_chunk():
    bad = Corpus(
        chunks=(mx.array([0, 1]), mx.array([2])),
        provenance=CorpusProvenance("x", "t", "t", 2, 2, "none", "drop", "raw", 3),
    )
    with pytest.raises(CorpusError, match="at least 2 tokens"):
        measure_weight_fidelity("quant", "ref", corpus=bad)


def test_gate_rejects_reference_quantized_without_bits():
    ref_bad = {"model_type": "llama", "vocab_size": 128, "quantization": {"group_size": 64}}
    with pytest.raises(ModelMismatchError, match="readable 'bits'"):
        _gate_configs(quant_config=_Q_NATIVE, reference_config=ref_bad)


@pytest.mark.parametrize("bad_repo", ["ref", "quant"])
def test_measure_weight_refuses_custom_code_in_either_repo_before_load(monkeypatch, bad_repo):
    """Bug: only one of the two repos is checked (or the check runs after load), so the other
    repo's model_file executes."""
    import mlx_lm

    from mlx_quant_fidelity.errors import UntrustedModelCodeError
    from mlx_quant_fidelity.probes import _preload

    def fake_read(model, revision=None):
        return {"model_file": "m.py"} if model == bad_repo else {"model_type": "llama"}

    monkeypatch.setattr(_preload, "_fetch_config", lambda m, r=None: (fake_read(m, r), None))
    monkeypatch.setattr(_preload, "_fetch_tokenizer_config", lambda m, r=None: {})

    def boom(*a, **k):
        raise AssertionError("mlx_lm.load must not run")

    monkeypatch.setattr(mlx_lm, "load", boom)
    with pytest.raises(UntrustedModelCodeError, match="--allow-custom-code"):
        measure_weight_fidelity("quant", "ref", corpus=_corpus(2))


_GIB = 1024**3


def test_gate_runs_before_any_load(monkeypatch):
    """Bug: a llama-vs-qwen pair is only refused after both models were loaded (minutes and
    tens of GB wasted, or a memory panic)."""
    import mlx_lm

    from mlx_quant_fidelity.probes import _preload

    configs = {
        "ref": {"model_type": "llama", "vocab_size": 3},
        "quant": {
            "model_type": "qwen2",
            "vocab_size": 3,
            "quantization": {"bits": 4, "group_size": 64},
        },
    }
    monkeypatch.setattr(_preload, "_fetch_config", lambda m, r=None: (configs[m], None))
    monkeypatch.setattr(_preload, "_fetch_tokenizer_config", lambda m, r=None: {})

    def boom(*a, **k):
        raise AssertionError("loaded")

    monkeypatch.setattr(mlx_lm, "load", boom)
    with pytest.raises(ModelMismatchError, match="model_type mismatch"):
        measure_weight_fidelity("quant", "ref", corpus=_corpus(2))


def test_hub_weight_bytes_sums_root_model_safetensors_only(monkeypatch):
    """Bug: an uncached repo has no size, so the pair is never pre-flighted; or the sum counts
    a duplicate root checkpoint that mlx-lm never loads."""
    import huggingface_hub

    from mlx_quant_fidelity.probes.weights import _hub_weight_bytes

    def sib(name, size):
        return type("S", (), {"rfilename": name, "size": size})()

    info = type(
        "I",
        (),
        {
            "siblings": [
                sib("model-00001-of-00002.safetensors", 9_000_000_000),
                sib("model-00002-of-00002.safetensors", 1_000_000_000),
                sib("consolidated.safetensors", 5_000_000_000),
                sib("sub/model.safetensors", 7_000_000_000),
            ]
        },
    )()
    seen = {}

    class FakeApi:
        def model_info(self, repo, **kw):
            seen.update(repo=repo, **kw)
            return info

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    assert _hub_weight_bytes("org/big", "rev1") == 10_000_000_000
    assert seen == {"repo": "org/big", "revision": "rev1", "files_metadata": True}


def test_hub_weight_bytes_none_on_error(monkeypatch):
    import huggingface_hub

    from mlx_quant_fidelity.probes.weights import _hub_weight_bytes

    class Boom:
        def model_info(self, *a, **k):
            raise OSError("offline")

    monkeypatch.setattr(huggingface_hub, "HfApi", Boom)
    assert _hub_weight_bytes("org/x", None) is None


def test_uncached_pair_is_preflighted_from_hub_metadata(monkeypatch):
    """Bug: with nothing cached the size check is skipped, and two 20 GiB models load anyway."""
    import mlx_lm

    from mlx_quant_fidelity.probes import weights as w

    calls: list[str] = []
    _patch_loads(monkeypatch, 0, 1, calls=calls)
    monkeypatch.setattr(w, "_resolve_weight_bytes", lambda *a, **k: None)
    monkeypatch.setattr(w, "_hub_weight_bytes", lambda *a, **k: 20 * _GIB)
    monkeypatch.setattr(
        w.mx, "device_info", lambda: {"max_recommended_working_set_size": int(24.96 * _GIB)}
    )
    monkeypatch.setattr(
        mlx_lm, "load", lambda *a, **k: (_ for _ in ()).throw(AssertionError("loaded"))
    )
    with pytest.raises(InsufficientMemoryError):
        measure_weight_fidelity("quant", "ref", corpus=_corpus(2))


def test_preflight_counts_logits_working_set(monkeypatch):
    """Bug: the pair fits on weights alone but not once the per-chunk paired logits
    (512 x 262144 vocab, ~5.0 GiB) are added; the weight-only check lets it through."""
    from mlx_quant_fidelity.probes import weights as w
    from mlx_quant_fidelity.probes.kv import _paired_logits_bytes

    monkeypatch.setattr(
        w.mx, "device_info", lambda: {"max_recommended_working_set_size": int(24.96 * _GIB)}
    )
    each = int(10.5 * _GIB)
    assert _preflight_memory(quant_bytes=each, reference_bytes=each) is None  # weights fit
    logits = _paired_logits_bytes(512, 262144)
    with pytest.raises(InsufficientMemoryError):
        _preflight_memory(quant_bytes=each, reference_bytes=each, logits_bytes=logits)


def test_weight_probe_refuses_caller_corpus_over_max_chunk_length(monkeypatch):
    """Bug: a caller corpus with a 8192-token window skips the ceiling the auto-loaded one obeys."""
    from mlx_quant_fidelity.probes.kv import MAX_CHUNK_LENGTH

    calls: list[str] = []
    _patch_loads(monkeypatch, 0, 1, calls=calls)
    prov = CorpusProvenance("x", "test", "t", 8192, 8192, "none", "drop", "raw", 8192)
    corpus = Corpus(chunks=(mx.arange(4),), provenance=prov)
    assert prov.chunk_length > MAX_CHUNK_LENGTH
    with pytest.raises(CorpusError, match="MAX_CHUNK_LENGTH"):
        measure_weight_fidelity("quant", "ref", corpus=corpus)
    assert calls == []  # refused before caps/load


def test_preflight_skip_surfaces_as_report_warning(monkeypatch):
    """Bug: unknown model sizes skip the memory pre-flight silently; the report says nothing."""
    calls: list[str] = []
    from mlx_quant_fidelity.probes import weights as w

    _patch_loads(monkeypatch, 0, 1, calls=calls)
    monkeypatch.setattr(w, "_resolve_weight_bytes", lambda *a, **k: None)
    monkeypatch.setattr(w, "_hub_weight_bytes", lambda *a, **k: None)
    report = measure_weight_fidelity("quant", "ref", corpus=_corpus(2))
    assert any("memory pre-flight skipped" in msg for msg in report.warnings)


def test_measure_weight_reports_chunk_progress(monkeypatch, capsys):
    """Reds if the weight chunk loop is silent (a long ladder looks hung)."""
    calls: list[str] = []
    _patch_loads(monkeypatch, 0, 1, calls=calls)
    seen: list[str] = []
    measure_weight_fidelity("quant", "ref", corpus=_corpus(3), progress=seen.append)
    assert seen == ["chunk 1/3", "chunk 2/3", "chunk 3/3"]
    measure_weight_fidelity("quant", "ref", corpus=_corpus(3))  # default: silent
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_weight_report_provenance_n_tokens_matches_scored_chunks(monkeypatch):
    """Reds if max_chunks slices the chunks but the weight report keeps the full token count."""
    calls: list[str] = []
    _patch_loads(monkeypatch, ref_peak=0, quant_peak=1, calls=calls)
    corpus = _corpus(5)  # 5 chunks x 4 tokens
    report = measure_weight_fidelity("quant", "ref", corpus=corpus, max_chunks=2)
    assert corpus.provenance.n_tokens == 20
    assert report.corpus.n_tokens == 8


def test_measure_weight_appends_the_caps_warning_when_caps_are_missing(monkeypatch):
    # bug caught: the weights probe dropping the "caps could not be installed" warning
    from mlx_quant_fidelity.probes import weights as w

    calls: list[str] = []
    _patch_loads(monkeypatch, ref_peak=0, quant_peak=1, calls=calls)
    monkeypatch.setattr(w, "caps_warning", lambda installed: f"SENTINEL caps {installed}")
    report = measure_weight_fidelity("quant", "ref", corpus=_corpus(2))
    assert "SENTINEL caps (0, 0)" in report.warnings


def test_pre_load_gate_admits_legacy_quantization_config_without_bits():
    """Bug: the pre-load gate demanded 'bits' in the RAW config, refusing mxfp4 / awq / gptq
    repos that mlx-lm's load_model rewrites into a native block (with default bits) afterwards."""
    raw = {
        "model_type": "llama",
        "vocab_size": 128,
        "quantization_config": {"quant_method": "mxfp4"},
    }
    _gate_configs(quant_config=raw, reference_config=_REF_FP, pre_load=True)
    # The post-load gate still refuses a loaded config that truly has no bits.
    with pytest.raises(ModelMismatchError, match="bits"):
        _gate_configs(quant_config=raw, reference_config=_REF_FP)


def test_pre_load_gate_still_refuses_undeclared_quantization_and_mismatches():
    """Bug: relaxing the bits check also drops the cheap checks that must precede the load."""
    with pytest.raises(ModelMismatchError, match="no quantization"):
        _gate_configs(quant_config=_REF_FP, reference_config=_REF_FP, pre_load=True)
    with pytest.raises(ModelMismatchError, match="model_type"):
        _gate_configs(
            quant_config=_Q_NATIVE,
            reference_config={"model_type": "qwen2", "vocab_size": 128},
            pre_load=True,
        )


def test_underivable_vocab_is_a_report_warning(monkeypatch):
    """Bug: with no integer vocab_size the per-chunk logits silently drop out of the memory
    pre-flight and the report gives no hint."""
    from mlx_quant_fidelity.probes import weights as w

    calls: list[str] = []
    _patch_loads(monkeypatch, 0, 1, calls=calls)
    cfg = {"model_type": "llama", "vocab_size": "3", "quantization": {"bits": 4}}
    monkeypatch.setattr(
        w, "preload_check", lambda model, revision, *, allow_custom_code: PreloadResult(cfg, None)
    )
    report = measure_weight_fidelity("quant", "ref", corpus=_corpus(2))
    assert any("per-chunk logits were not counted" in x for x in report.warnings)


def test_derivable_vocab_adds_no_logits_warning(monkeypatch):
    calls: list[str] = []
    _patch_loads(monkeypatch, 0, 1, calls=calls)
    report = measure_weight_fidelity("quant", "ref", corpus=_corpus(2))
    assert not any("per-chunk logits were not counted" in x for x in report.warnings)


def test_hub_weight_bytes_never_queries_the_hub_for_a_local_directory(monkeypatch, tmp_path):
    """Bug: a local model directory (no safetensors) is sent to the Hub as a repo id, leaking
    the path and stalling offline."""
    import huggingface_hub

    from mlx_quant_fidelity.probes.weights import _hub_weight_bytes

    queried: list[str] = []

    class RecordingApi:
        def model_info(self, repo, **k):
            queried.append(repo)  # recorded, not raised: the function swallows exceptions
            raise RuntimeError("offline")

    monkeypatch.setattr(huggingface_hub, "HfApi", RecordingApi)
    assert _hub_weight_bytes(str(tmp_path), None) is None
    assert queried == []


@pytest.mark.parametrize("method", ["fp8", "bitsandbytes", "bitnet"])
def test_pre_load_gate_refuses_bitless_methods_mlx_lm_does_not_rewrite(method):
    """Bug: the pre-load relaxation admitted every bits-less quantization_config, so an fp8 repo
    downloaded and loaded both models before the post-load gate refused it. mlx-lm rewrites only
    mxfp4, compressed-tensors, awq and gptq into a native block with bits."""
    raw = {
        "model_type": "llama",
        "vocab_size": 128,
        "quantization_config": {"quant_method": method},
    }
    with pytest.raises(ModelMismatchError, match="bits"):
        _gate_configs(quant_config=raw, reference_config=_REF_FP, pre_load=True)


# ---------------------------------------------------------------------------
# Partially cached snapshots (an interrupted download)
# ---------------------------------------------------------------------------


def _sharded_snapshot(tmp_path, *, present, total_size=None):
    """A snapshot whose index lists two shards (2048 B and 1024 B on disk); only `present` exist.

    ``total_size`` is the index's ``metadata.total_size`` (tensor bytes, which HF writes a little
    below the file sizes because it leaves out each shard's header); None omits the metadata.
    """
    import json

    shards = {"model-00001-of-00002.safetensors": 2048, "model-00002-of-00002.safetensors": 1024}
    index: dict[str, object] = {
        "weight_map": {"a.weight": next(iter(shards)), "b.weight": list(shards)[1]}
    }
    if total_size is not None:
        index["metadata"] = {"total_size": total_size}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    for name in present:
        (tmp_path / name).write_bytes(b"x" * shards[name])
    return tmp_path


def test_partial_snapshot_is_sized_from_the_index_not_the_shards_present(tmp_path, monkeypatch):
    """Bug: an interrupted download left 1 of 2 shards cached and the pre-flight summed only that
    shard (2048 B), so a pair too large for the device passed the check. The index says the
    model is 3000 B of tensors."""
    import huggingface_hub

    snap = _sharded_snapshot(
        tmp_path, present=["model-00001-of-00002.safetensors"], total_size=3000
    )
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(snap))
    assert _resolve_weight_bytes("org/big", None) == 3000


def test_partial_snapshot_without_index_metadata_has_no_local_size(tmp_path, monkeypatch):
    """Bug: with no metadata.total_size to fall back on, the partial sum (2048 B) is still
    returned; None is what sends the caller to the Hub metadata."""
    import huggingface_hub

    snap = _sharded_snapshot(tmp_path, present=["model-00001-of-00002.safetensors"])
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(snap))
    assert _resolve_weight_bytes("org/big", None) is None


def test_complete_snapshot_keeps_the_on_disk_sum(tmp_path, monkeypatch):
    """Guards the other partition: a fully cached snapshot is sized from its files (2048 + 1024),
    not from the index's tensor-byte total (3000). Reds if the index total always wins."""
    import huggingface_hub

    snap = _sharded_snapshot(
        tmp_path,
        present=["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"],
        total_size=3000,
    )
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(snap))
    assert _resolve_weight_bytes("org/big", None) == 3072


@pytest.mark.parametrize(
    "index_text",
    [
        pytest.param("{not json", id="not-json"),
        pytest.param(b"\xff\xfe\x00{".decode("latin-1"), id="not-utf8-json"),
        pytest.param("[]", id="top-level-list"),
        pytest.param('{"metadata": {"total_size": 1}}', id="no-weight-map"),
        pytest.param('{"weight_map": ["model-00001-of-00002.safetensors"]}', id="list-map"),
        pytest.param('{"weight_map": {"a.weight": 7}}', id="non-string-value"),
        pytest.param('{"weight_map": {"a.weight": null}}', id="null-value"),
        pytest.param('{"weight_map": {"a.weight": ["x.safetensors"]}}', id="list-value"),
        pytest.param('{"weight_map": {"a.weight": {"x": "y.safetensors"}}}', id="dict-value"),
        pytest.param('{"weight_map": {"a.weight": "/nonexistent/x.safetensors"}}', id="absolute"),
        pytest.param('{"weight_map": {"a.weight": "../x.safetensors"}}', id="parent-dir"),
        pytest.param('{"weight_map": {"a.weight": "sub/../../x.safetensors"}}', id="nested-up"),
    ],
)
def test_malformed_index_in_a_complete_folder_keeps_the_on_disk_sum(
    tmp_path, monkeypatch, index_text
):
    """Bug: a malformed shard index (bad JSON, no or non-dict ``weight_map``, non-string
    names) raises inside the sizing helper, or an absolute / ``..`` name that is not on disk
    reads as a missing shard, and a complete local folder loses its size (pre-flight
    skipped) where summing its shards used to work. Both shards are on disk: 2048 + 1024 B."""
    import huggingface_hub

    snap = _sharded_snapshot(
        tmp_path,
        present=["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"],
    )
    (snap / "model.safetensors.index.json").write_text(index_text, encoding="latin-1")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(snap))
    assert _resolve_weight_bytes("org/big", None) == 3072


def test_index_naming_a_relative_shard_in_a_subfolder_still_flags_a_partial(tmp_path, monkeypatch):
    """Guards the other side of the name check: a plain relative name (here in a subfolder)
    that is missing is still evidence of an interrupted download, sized from the index."""
    import json

    import huggingface_hub

    snap = _sharded_snapshot(
        tmp_path,
        present=["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"],
    )
    index = {
        "weight_map": {"a.weight": "model-00001-of-00002.safetensors", "b.weight": "sub/c.st"},
        "metadata": {"total_size": 5000},
    }
    (snap / "model.safetensors.index.json").write_text(json.dumps(index))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(snap))
    assert _resolve_weight_bytes("org/big", None) == 5000


def test_partial_snapshot_pair_is_preflighted_from_hub_metadata(tmp_path, monkeypatch):
    """Bug: two half-downloaded 20 GiB repos pass the pre-flight on the few cached bytes and
    both load; the Hub sizes (20 GiB each) must refuse the pair on a 24.96 GiB device first."""
    import huggingface_hub
    import mlx_lm

    from mlx_quant_fidelity.probes import weights as w
    from mlx_quant_fidelity.probes.weights import _hub_weight_bytes

    calls: list[str] = []
    _patch_loads(monkeypatch, 0, 1, calls=calls)
    monkeypatch.setattr(w, "_resolve_weight_bytes", _resolve_weight_bytes)
    monkeypatch.setattr(w, "_hub_weight_bytes", _hub_weight_bytes)
    snap = _sharded_snapshot(tmp_path, present=["model-00001-of-00002.safetensors"])
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(snap))
    shard = type("S", (), {"rfilename": "model-00001-of-00001.safetensors", "size": 20 * _GIB})()

    class FakeApi:
        def model_info(self, repo, **kw):
            return type("I", (), {"siblings": [shard]})()

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(
        w.mx, "device_info", lambda: {"max_recommended_working_set_size": int(24.96 * _GIB)}
    )
    monkeypatch.setattr(
        mlx_lm, "load", lambda *a, **k: (_ for _ in ()).throw(AssertionError("loaded"))
    )
    with pytest.raises(InsufficientMemoryError):
        measure_weight_fidelity("org/quant", "org/ref", corpus=_corpus(2))


# ---------------------------------------------------------------------------
# A cached snapshot the Hub client itself calls incomplete
# ---------------------------------------------------------------------------


class _IncompleteSnapshotError(Exception):
    """Stands in for huggingface_hub's IncompleteSnapshotError, which older releases lack."""

    def __init__(self, snapshot_path):
        super().__init__("the cached snapshot is incomplete")
        self.snapshot_path = snapshot_path


def _raise_from_snapshot_download(monkeypatch, exc):
    import huggingface_hub

    def fake(*_a, **_k):
        raise exc

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)


SHARD_1, SHARD_2 = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"


@pytest.mark.parametrize(
    ("present", "total_size", "expected"),
    [
        pytest.param([SHARD_1, SHARD_2], 3000, 3072, id="weights complete"),
        pytest.param([SHARD_1], 3000, 3000, id="a shard missing"),
        pytest.param([SHARD_1], None, None, id="a shard missing, no total_size"),
        pytest.param([], None, None, id="no shard at all"),
    ],
)
def test_a_snapshot_reported_incomplete_is_sized_like_any_other(
    tmp_path, monkeypatch, present, total_size, expected
):
    """Bug: the client's "incomplete" refusal is read as "not cached" and the size is lost, or
    the files present are summed without looking for missing shards (2048 B, not 3000 B)."""
    snap = _sharded_snapshot(tmp_path, present=present, total_size=total_size)
    _raise_from_snapshot_download(monkeypatch, _IncompleteSnapshotError(str(snap)))
    assert _resolve_weight_bytes("org/big", None) == expected


def test_a_snapshot_reported_incomplete_without_any_weight_file_has_no_size(tmp_path, monkeypatch):
    """Bug: a snapshot holding only config.json is sized 0 B, so any pair passes the pre-flight."""
    (tmp_path / "config.json").write_text("{}")
    _raise_from_snapshot_download(monkeypatch, _IncompleteSnapshotError(str(tmp_path)))
    assert _resolve_weight_bytes("org/big", None) is None


@pytest.mark.parametrize(
    "exc",
    [
        pytest.param(OSError("not cached"), id="no path on the error"),
        pytest.param(_IncompleteSnapshotError(None), id="the path is None"),
    ],
)
def test_an_error_that_carries_no_snapshot_path_has_no_size(tmp_path, monkeypatch, exc):
    """Bug: an uncached repo raises out of the sizing helper, or falls through to whatever
    folder the process runs in (here one with a 512 B model file)."""
    (tmp_path / "model.safetensors").write_bytes(b"x" * 512)
    monkeypatch.chdir(tmp_path)
    _raise_from_snapshot_download(monkeypatch, exc)
    assert _resolve_weight_bytes("org/big", None) is None


def _part(number, total):
    return f"model-{number:05d}-of-{total:05d}.safetensors"


@pytest.mark.parametrize("reported_incomplete", [False, True], ids=["returned", "on-the-error"])
@pytest.mark.parametrize(
    ("names", "expected"),
    [
        pytest.param([_part(1, 3)], None, id="one part of three"),
        pytest.param([_part(1, 3), _part(3, 3)], None, id="two parts of three"),
        pytest.param([_part(1, 3), _part(2, 3), _part(3, 3)], 3000, id="all three"),
        pytest.param([_part(1, 2), _part(2, 3)], None, id="two totals, neither complete"),
        pytest.param([_part(1, 2), _part(2, 2), _part(1, 3)], None, id="two totals, one complete"),
        pytest.param(["model.safetensors"], 1000, id="one plain file"),
        pytest.param(["model.safetensors", "model-extra.safetensors"], 2000, id="other names"),
    ],
)
def test_without_an_index_the_shard_names_say_whether_weights_are_missing(
    tmp_path, monkeypatch, names, expected, reported_incomplete
):
    """Bug: an interrupted download left some shards and no index, and those shards are summed
    as if they were the model, so a pair too large for the device passes the memory check.
    Every file is 1000 B."""
    import huggingface_hub

    for name in names:
        (tmp_path / name).write_bytes(b"x" * 1000)
    if reported_incomplete:
        _raise_from_snapshot_download(monkeypatch, _IncompleteSnapshotError(str(tmp_path)))
    else:
        monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(tmp_path))
    assert _resolve_weight_bytes("org/big", None) == expected


@pytest.mark.parametrize(
    ("index", "expected"),
    [
        pytest.param({"weight_map": {"a.weight": _part(1, 3)}}, 1000, id="valid: it decides"),
        pytest.param({"weight_map": []}, None, id="malformed: the names decide"),
    ],
)
def test_the_shard_names_count_only_without_a_usable_index(tmp_path, index, expected):
    """Bug: the names overrule a valid index whose files are all on disk, or an unusable index
    turns the name check off and a lone part of three is summed."""
    (tmp_path / _part(1, 3)).write_bytes(b"x" * 1000)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    assert _resolve_weight_bytes(str(tmp_path), None) == expected


@pytest.mark.parametrize("online", [True, False])
def test_an_interrupted_download_without_an_index_takes_the_hub_sizes(
    tmp_path, monkeypatch, online
):
    """Bug: one cached 1000 B part of three stands in for the model, so the Hub's 3000 B is never
    asked for, and offline the report does not say that the memory check was skipped."""
    import huggingface_hub

    from mlx_quant_fidelity.probes import weights as w
    from mlx_quant_fidelity.probes.weights import _hub_weight_bytes

    class FakeApi:
        def model_info(self, *_a, **_k):
            if not online:
                raise OSError("offline")
            shards = [type("S", (), {"rfilename": _part(n, 3), "size": 1000})() for n in (1, 2, 3)]
            return type("I", (), {"siblings": shards})()

    _patch_loads(monkeypatch, 0, 1, calls=[])
    monkeypatch.setattr(w, "_resolve_weight_bytes", _resolve_weight_bytes)
    monkeypatch.setattr(w, "_hub_weight_bytes", _hub_weight_bytes)
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    (tmp_path / _part(1, 3)).write_bytes(b"x" * 1000)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(tmp_path))
    report = measure_weight_fidelity("quant", "ref", corpus=_corpus(2))
    skipped = [msg for msg in report.warnings if "pre-flight skipped" in msg]
    assert report.quant_model_bytes == (3000 if online else None)
    assert len(skipped) == (0 if online else 1)


def _hub_cache(tmp_path, monkeypatch, repos):
    """A real hub cache: each repo has config.json and 2048 B of weights, and no README.md.

    Written as huggingface_hub lays it out, with the repo's own file listing (``trees/<commit>``),
    which names the README that was never fetched. Releases without that listing ignore the file.
    """
    import huggingface_hub
    from huggingface_hub import constants

    cache = tmp_path / "hub"
    commit = "a" * 40
    files = {"config.json": b"{}", "model.safetensors": b"x" * 2048}
    listing = {name: {"size": len(data), "blob_id": "b" * 40} for name, data in files.items()}
    listing["README.md"] = {"size": 10, "blob_id": "c" * 40}
    for repo in repos:
        root = cache / f"models--{repo.replace('/', '--')}"
        for folder in ("refs", "trees", f"snapshots/{commit}"):
            (root / folder).mkdir(parents=True)
        (root / "refs" / "main").write_text(commit)
        (root / "trees" / f"{commit}.json").write_text(
            json.dumps({"format_version": 1, "files": listing})
        )
        for name, data in files.items():
            (root / "snapshots" / commit / name).write_bytes(data)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", real_snapshot_download)


def test_a_cached_repo_without_its_readme_is_sized_from_a_real_hub_cache(tmp_path, monkeypatch):
    """Bug: mlx-lm never fetches README.md, so a newer huggingface_hub calls every snapshot it
    downloaded incomplete and the model has no size offline. Real cache, real client."""
    from huggingface_hub import errors as hub_errors

    _hub_cache(tmp_path, monkeypatch, ["org/m"])
    if hasattr(hub_errors, "IncompleteSnapshotError"):
        # The cache above must be one this client refuses, or the test would show nothing.
        with pytest.raises(hub_errors.IncompleteSnapshotError, match=r"README\.md"):
            real_snapshot_download("org/m", local_files_only=True)
    else:
        assert real_snapshot_download("org/m", local_files_only=True)
    assert _resolve_weight_bytes("org/m", None) == 2048
    assert _resolve_weight_bytes("org/never-cached", None) is None


@pytest.mark.parametrize("fits", [False, True])
def test_an_offline_cached_pair_is_still_checked_against_the_device(tmp_path, monkeypatch, fits):
    """Bug: offline, a cached pair has no size, so the memory check is skipped with a warning and
    a pair too large for the device is loaded. The weights are 2 x 2048 B; the device has 3000 B
    (too small) or 1 MiB (enough) beyond the 2 GiB headroom."""
    import huggingface_hub

    from mlx_quant_fidelity.probes import weights as w
    from mlx_quant_fidelity.probes.weights import _hub_weight_bytes

    class Offline:
        def model_info(self, *_a, **_k):
            raise OSError("offline")

    calls: list[str] = []
    _patch_loads(monkeypatch, 0, 1, calls=calls)
    monkeypatch.setattr(w, "_resolve_weight_bytes", _resolve_weight_bytes)
    monkeypatch.setattr(w, "_hub_weight_bytes", _hub_weight_bytes)
    monkeypatch.setattr(huggingface_hub, "HfApi", Offline)
    _hub_cache(tmp_path, monkeypatch, ["quant", "ref"])
    room = 2 * 1024**3 + (1024**2 if fits else 3000)
    monkeypatch.setattr(w.mx, "device_info", lambda: {"max_recommended_working_set_size": room})
    if not fits:
        with pytest.raises(InsufficientMemoryError):
            measure_weight_fidelity("quant", "ref", corpus=_corpus(2))
        assert calls == []  # refused before the caps and before any load
        return
    report = measure_weight_fidelity("quant", "ref", corpus=_corpus(2))
    assert not [msg for msg in report.warnings if "pre-flight skipped" in msg]


def test_measure_weight_walks_the_quant_model_leaves_once(monkeypatch):
    """Bug: the report walks the quantized model's leaf modules twice (once for the geometry,
    once for bits/weight). The real helpers run here on a one-leaf 4-bit group-64 model:
    weight uint32[8, 8] 256 B + scales and biases fp16[8, 1] 16 B each = 288 B = 2304 bits
    over 8 x 64 = 512 params -> 4.50 bits/weight, one (4, 64, 1) triple."""
    import mlx.nn as nn
    import mlx_lm

    from mlx_quant_fidelity.probes import weights as w

    class _Leaf(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bits = 4
            self.group_size = 64
            self.weight = mx.zeros((8, 8), dtype=mx.uint32)
            self.scales = mx.zeros((8, 1), dtype=mx.float16)
            self.biases = mx.zeros((8, 1), dtype=mx.float16)

    class _CountingQuant(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q = _Leaf()
            self.walks = 0

        def leaf_modules(self):
            self.walks += 1
            return super().leaf_modules()

        def __call__(self, inp):
            return _FakeWeightModel(1)(inp)

    calls: list[str] = []
    _patch_loads(monkeypatch, 0, 1, calls=calls)
    monkeypatch.setattr(w, "measured_geometry", measured_geometry)
    monkeypatch.setattr(w, "bits_per_weight", bits_per_weight)
    monkeypatch.setattr(w, "_leaf_modules", _leaf_modules)
    quant = _CountingQuant()
    toks = type("T", (), {"bos_token_id": 1, "eos_token_id": 2})()
    quant_cfg = {"model_type": "llama", "vocab_size": 3, "quantization": {"bits": 4}}

    def fake_load(repo, **kw):
        if repo == "ref":
            return _FakeWeightModel(0), toks, {"model_type": "llama", "vocab_size": 3}
        return quant, toks, quant_cfg

    monkeypatch.setattr(mlx_lm, "load", fake_load)
    report = measure_weight_fidelity("quant", "ref", corpus=_corpus(2))
    assert report.quant_geometry == ((4, 64, 1),)
    assert report.quant_bits_per_weight == 4.5
    assert quant.walks == 1


def _weight_refusal(monkeypatch, window, *, reference, quant):
    """The refusal text for a pair of that size on a 32 GB machine; None when it is let past."""
    from mlx_quant_fidelity.probes import weights as w

    calls: list[str] = []
    _patch_loads(monkeypatch, 0, 1, calls=calls)
    sizes = {"ref": reference, "quant": quant}
    monkeypatch.setattr(w, "_resolve_weight_bytes", lambda repo, _revision: sizes[repo])
    configs = {
        "ref": {"model_type": "llama", "vocab_size": 128_256},
        "quant": {"model_type": "llama", "vocab_size": 128_256, "quantization": {"bits": 4}},
    }
    monkeypatch.setattr(
        w, "preload_check", lambda repo, _revision, **_: PreloadResult(configs[repo], None)
    )

    class _PastThePreflightError(Exception):
        pass

    def _caps():
        raise _PastThePreflightError

    monkeypatch.setattr(w, "install_memory_caps", _caps)
    prov = CorpusProvenance("x", "test", "t", window, window, "none", "drop", "raw", 4)
    try:
        measure_weight_fidelity("quant", "ref", corpus=Corpus((mx.arange(4),), prov))
    except InsufficientMemoryError as refusal:
        return str(refusal)
    except _PastThePreflightError:
        return None
    raise AssertionError("the run passed the pre-flight and installed no caps")


def test_weight_refusal_names_the_longest_window_that_fits(monkeypatch):
    """Bug: the text says "a smaller window" without saying which, or names a flag this command
    lacks. Room 26,800,603,136 - 2,147,483,648 - 23 * 10**9 = 1,653,119,488 bytes over
    10 * 128,256 * 4 = 5,130,240 a position: 322 positions, 323 tokens."""
    pair = {"reference": 16 * 10**9, "quant": 7 * 10**9}
    assert _weight_refusal(monkeypatch, 512, **pair) == (
        "reference (16.0 GB) + quant (7.0 GB) + per-chunk logits working set (2.6 GB) + headroom "
        "exceed the device working set (26.8 GB); the longest window that fits is 323 tokens "
        "(from Python, pass a corpus built with that chunk_length); or use smaller models or a "
        "larger machine."
    )
    assert _weight_refusal(monkeypatch, 323, **pair) is None
    assert _weight_refusal(monkeypatch, 324, **pair) is not None
    # Room for exactly 322 positions (1,651,937,280 bytes) still takes 323 tokens.
    exact = {**pair, "quant": 7_001_182_208}
    assert "fits is 323 tokens" in _weight_refusal(monkeypatch, 512, **exact)
    assert _weight_refusal(monkeypatch, 323, **exact) is None


def test_weight_refusal_says_when_the_models_alone_are_too_large(monkeypatch):
    """Bug: a shorter window is advised for a pair that no window can fit."""
    message = _weight_refusal(monkeypatch, 512, reference=20 * 10**9, quant=7 * 10**9)
    assert message.endswith(
        "exceed the device working set (26.8 GB); the two models alone are too large: use smaller "
        "models or a larger machine."
    )


def test_weight_refusal_says_when_the_memory_left_is_too_small(monkeypatch):
    """Bug: the text calls the models too large although they fit. On this machine
    26,800,603,136 - 2,147,483,648 = 24,653,119,488 bytes take the models; the pair leaves
    1,000,000 of them and the shortest window, two tokens, needs one position of 5,130,240."""
    message = _weight_refusal(monkeypatch, 512, reference=16 * 10**9, quant=8_652_119_488)
    assert message == (
        "reference (16.0 GB) + quant (8.7 GB) + per-chunk logits working set (2.6 GB) + headroom "
        "exceed the device working set (26.8 GB); the memory left beside the two models is too "
        "small for even the shortest window: use smaller models or a larger machine."
    )


@pytest.mark.parametrize(
    ("left", "reason"),
    [
        (-1, "the two models alone are too large: use"),
        (0, "the memory left beside the two models is too small for even the shortest window: use"),
        (5_130_239, "the memory left beside the two models is too small for even the shortest"),
        (5_130_240, "the longest window that fits is 2 tokens"),
    ],
)
def test_weight_refusal_gives_the_reason_that_holds(monkeypatch, left, reason):
    """Bug: the line between the reasons is off by one byte, or drawn at the shortest window's
    5,130,240 bytes instead of at the models' own size."""
    message = _weight_refusal(monkeypatch, 512, reference=16 * 10**9, quant=8_653_119_488 - left)
    assert f"(26.8 GB); {reason}" in message


def test_preflight_blames_no_model_size_without_a_vocabulary():
    """Bug: models that fit are called too large when no vocabulary says which window fits."""
    with pytest.raises(InsufficientMemoryError) as refusal:
        _preflight_memory(
            quant_bytes=8_652_119_488, reference_bytes=16 * 10**9, logits_bytes=1_000_001
        )
    assert str(refusal.value).endswith("(26.8 GB); use smaller models or a larger machine.")


def _declared(declared, *lengths):
    """A corpus of chunks of those lengths whose provenance declares ``declared``."""
    chunks = tuple(mx.arange(length) % 3 for length in lengths)
    prov = CorpusProvenance(
        "x", "test", "org/m", declared, declared, "none", "keep", "raw", sum(lengths)
    )
    return Corpus(chunks=chunks, provenance=prov)


def test_weight_probe_refuses_a_chunk_longer_than_declared(monkeypatch):
    """Bug: the memory check counts the declared 4 tokens and the run scores chunks of 6."""
    calls: list[str] = []
    _patch_loads(monkeypatch, 0, 1, calls=calls)
    with pytest.raises(CorpusError) as refusal:
        measure_weight_fidelity("quant", "ref", corpus=_declared(4, 4, 6, 5))
    assert str(refusal.value) == (
        "the longest corpus chunk to score has 6 tokens, but corpus.provenance.chunk_length "
        "declares 4. The memory check counts the declared length: declare 6, or pass shorter "
        "chunks."
    )
    assert calls == []  # no caps, no load, so no model that could run a forward


def test_weight_probe_checks_the_declared_length_before_the_memory(monkeypatch):
    """Bug: the refusal comes after the memory check. Two models of 20 GB are over it as well."""
    calls: list[str] = []
    _patch_loads(monkeypatch, 0, 1, calls=calls, sizes=20 * 10**9)
    with pytest.raises(CorpusError, match=r"has 5 tokens, but .* declares 4\."):
        measure_weight_fidelity("quant", "ref", corpus=_declared(4, 5))
    assert calls == []


def test_weight_probe_checks_the_declared_length_before_any_fetch(monkeypatch):
    """Bug: both configs are fetched before the corpus is refused."""
    from mlx_quant_fidelity.probes import weights as w

    def _fetch(*_args, **_kwargs):
        raise RuntimeError("past the corpus checks")

    monkeypatch.setattr(w, "preload_check", _fetch)
    with pytest.raises(CorpusError, match=r"has 5 tokens, but .* declares 4\."):
        measure_weight_fidelity("quant", "ref", corpus=_declared(4, 4, 5), max_chunks=2)
    with pytest.raises(RuntimeError, match="past the corpus checks"):
        measure_weight_fidelity("quant", "ref", corpus=_declared(4, 4, 5), max_chunks=1)


@pytest.mark.parametrize(
    ("declared", "advice"),
    [
        (None, "declare the length of the longest chunk to score"),
        (decimal.Decimal("NaN"), "declare a whole number"),
    ],
)
def test_weight_probe_refuses_an_unusable_length_before_any_fetch(monkeypatch, declared, advice):
    """Bug: a missing length is found only after both configs are fetched, as a TypeError, and a
    NaN raises InvalidOperation."""
    from mlx_quant_fidelity.probes import weights as w

    def _fetch(*_args, **_kwargs):
        raise RuntimeError("past the corpus checks")

    monkeypatch.setattr(w, "preload_check", _fetch)
    with pytest.raises(CorpusError, match=advice):
        measure_weight_fidelity("quant", "ref", corpus=_declared(declared, 5))


def test_weight_preflight_counts_a_numpy_length_without_overflow(monkeypatch):
    """Bug: 10 * 4095 * 128,256 * 4 = 21,008,332,800 bytes wrap round to a negative int32, and
    the pair is let past. Without them 8 GB of models fit."""
    message = _weight_refusal(monkeypatch, np.int32(4096), reference=6 * 10**9, quant=2 * 10**9)
    assert message is not None
    assert "per-chunk logits working set (21.0 GB)" in message


@pytest.mark.parametrize(
    ("corpus", "max_chunks", "scored"),
    [
        pytest.param(_declared(4, 4, 4), None, 2, id="exactly-the-declared-length"),
        pytest.param(_declared(4, 4, 3), None, 2, id="shorter-last-chunk"),
        pytest.param(_declared(4, 4, 5), 1, 1, id="longer-chunk-left-out"),
    ],
)
def test_weight_probe_accepts_chunks_up_to_the_declared_length(
    monkeypatch, corpus, max_chunks, scored
):
    """Bug: the comparison is off by one, asks for equal lengths, or reads chunks that
    max_chunks leaves out."""
    calls: list[str] = []
    _patch_loads(monkeypatch, 0, 1, calls=calls)
    report = measure_weight_fidelity("quant", "ref", corpus=corpus, max_chunks=max_chunks)
    assert report.n_chunks == scored
