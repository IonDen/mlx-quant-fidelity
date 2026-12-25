"""Real-model confirmation for per-layer partial KV coverage (0053).

``@pytest.mark.slow``; run with ``--run-slow`` on the main thread (needs a model download).
Uses ``mlx-community/gemma-3-1b-it-4bit`` — a genuine sliding/full
hybrid (``gemma3_text``, ``sliding_window_pattern=6`` over 26 layers), so ``make_prompt_cache``
returns a mix of ``KVCache`` (quantizable) and ``RotatingKVCache`` (skipped). Confirms the probe
measures the quantizable layers, reports the partial coverage, and carries the hypothetical-partial
note — the end-to-end behaviour the offline fake-forward test cannot prove.

Recorded (main-thread run 2026-09-06, M1 Max 32 GB, mlx 0.31.2, mlx-lm 0.31.3, chunk_length=64,
3 chunks): quantized 4/26 layers (22 RotatingKVCache skipped), KL mean=0.0553, peak=1.37 GB.
"""

import pytest
from tests.probes.test_kv_oracles import _tiny_corpus

from mlx_quant_fidelity.probes.kv import score_kv_config
from mlx_quant_fidelity.probes.kv_methods import StockKVMethod

pytestmark = pytest.mark.slow

HYBRID_MODEL = "mlx-community/gemma-3-1b-it-4bit"
# Cached pin: offline, an unpinned `main` has no cached refs/main to resolve to.
HYBRID_REVISION = "2d44e83dc9e80843d22fb941d3d699a0b1351aa6"


@pytest.fixture(scope="module")
def loaded_hybrid():
    from mlx_lm import load

    return load(HYBRID_MODEL, revision=HYBRID_REVISION)


def test_partial_coverage_on_real_hybrid(loaded_hybrid):
    # Confirms 0053 on a real sliding/full hybrid: the full-attention layers quantize, the sliding
    # layers stay full-precision, and the probe returns a partial report with non-zero drift.
    # RED would be: the mixed [QuantizedKVCache, RotatingKVCache, ...] forward crashes, or the
    # report is not flagged partial, or drift is exactly zero (the quantized layers never engaged).
    model, tok = loaded_hybrid
    corpus = _tiny_corpus(tok, chunk_length=64, n_chunks=3)
    report = score_kv_config(
        model, corpus, model_id=HYBRID_MODEL, method=StockKVMethod(bits=4, group_size=64)
    )
    print(
        f"partial={report.kv_partial} "
        f"quantized={report.kv_layers_quantized}/{report.kv_layers_total} "
        f"skipped={report.kv_layers_skipped} kl_mean={report.kl.mean:.4f} "
        f"peak={report.peak_memory_bytes / 1e9:.2f}GB "
        f"measured_kv_bytes_per_token={report.measured_kv_bytes_per_token}"
    )
    assert report.kv_partial is True
    assert report.cache_supported is True
    # gemma3_text: 26 layers, 1 full-attention every 6th => 4 quantizable, 22 sliding skipped.
    assert report.kv_layers_total == 26
    assert report.kv_layers_quantized == 4
    assert report.kv_layers_skipped == {"RotatingKVCache": 22}
    # engaged well above float noise (recorded 0.0553; matches test_stress_quantization_engages's floor)
    assert report.kl.mean > 0.01
    assert any("hypothetical partial" in w for w in report.warnings)
    # By hand, from mlx-lm's gemma3_text defaults (1 KV head, head_dim 256, window 512 > 63 tokens
    # fed) and 2-byte activations:
    #   sliding layer: 256 * 2 B * 2 sides = 1024 B, times 22 = 22528
    #   4-bit layer: (256 / 2 B codes + 4 groups * (2 + 2) B scale and bias) * 2 sides = 288 B,
    #   times 4 = 1152
    assert report.measured_kv_bytes_per_token == 23680
    # the misattributed "measured vs analytic bytes/token" warning must not fire on a partial report
    assert not any("differs from the analytic" in w for w in report.warnings)
