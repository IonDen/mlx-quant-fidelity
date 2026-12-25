"""Allocator peak of the per-chunk scoring step, against what the memory pre-flight counts.

Every figure is in units of one ``[positions, vocab]`` fp32 array and includes the logits
themselves. The arrays are random and small; no model weights are involved.
"""

from __future__ import annotations

import gc
from typing import TYPE_CHECKING

import mlx.core as mx
import pytest

from mlx_quant_fidelity.probes import _paired
from mlx_quant_fidelity.probes import kv as kvmod
from mlx_quant_fidelity.probes._paired import _reduce_pair
from mlx_quant_fidelity.probes.weights import _score_weight_chunk

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

POSITIONS, VOCAB = 511, 15_000
ARRAY_BYTES = 30_660_000  # 511 * 15_000 * 4: one [positions, vocab] fp32 array, about 31 MB
CHUNKS = 3  # scored one after another, as the scoring loops do
REPEATS = 5


@pytest.fixture(autouse=True)
def _no_retained_buffers() -> Iterator[None]:
    """No cached buffers: a reused buffer may be larger than the request it serves."""
    previous = mx.set_cache_limit(0)
    try:
        yield
    finally:
        mx.set_cache_limit(previous)
        mx.clear_cache()


def _peak_arrays(prepare: Callable[[], Callable[[], tuple[mx.array, ...]]]) -> float:
    """Highest peak of a few runs, above what was live before ``prepare`` made its inputs.

    One run is ``CHUNKS`` steps in a row with nothing here that waits for the GPU between them, so
    a step that returns too early shows up in the peak of the next one. A single run can read low:
    the GPU sometimes frees a buffer before the next one is requested.
    """
    gc.collect()
    mx.synchronize()
    before = mx.get_active_memory()
    step = prepare()
    peaks = []
    for _ in range(REPEATS):
        mx.synchronize()
        mx.reset_peak_memory()
        for _ in range(CHUNKS):
            mx.eval(*step())
            mx.clear_cache()
        mx.synchronize()
        peaks.append(mx.get_peak_memory() - before)
    return max(peaks) / ARRAY_BYTES


def _token_ids() -> mx.array:
    return mx.arange(POSITIONS + 1) % VOCAB


class _HeadCache:
    """A stand-in cache that only selects which output head the stand-in model applies."""

    def __init__(self, head: mx.array) -> None:
        self.state = head


class _HeadMethod:
    """A stand-in KV method: its caches select ``head``."""

    def __init__(self, head: mx.array) -> None:
        self._head = head

    def make_cache(self, *, n_layers: int) -> list[_HeadCache]:
        return [_HeadCache(self._head)] * n_layers

    def convert_prefix(self, cache: list[object]) -> list[_HeadCache]:
        return self.make_cache(n_layers=len(cache))


def _lane(name: str) -> Callable[[], tuple[mx.array, ...]]:
    """One scoring lane over a stand-in model whose fp16 logits are lazy and held by nobody."""
    hidden = mx.random.normal((1, POSITIONS, 16), dtype=mx.float16, key=mx.random.key(0))
    ref, quant, control = (
        mx.random.normal((16, VOCAB), dtype=mx.float16, key=mx.random.key(seed))
        for seed in (1, 2, 3)
    )
    ids = _token_ids()
    mx.eval(hidden, ref, quant, control, ids)

    def model(inp: mx.array, cache: list[_HeadCache]) -> mx.array:
        return hidden[:, : inp.shape[1]] @ cache[0].state

    if name == "stress":
        return lambda: kvmod._score_chunk(model, ids, [_HeadCache(ref)], [_HeadCache(quant)])
    if name == "stress with control":
        return lambda: kvmod._score_chunk_stress_control(
            model, ids, [_HeadCache(ref)], [_HeadCache(quant)], _HeadMethod(control), 1
        )
    if name == "deployment with control":
        return lambda: kvmod._score_chunk_deployment(
            model,
            ids,
            [_HeadCache(ref)],
            [_HeadCache(ref)],
            quantize_start=1,
            method=_HeadMethod(quant),
            control_method=_HeadMethod(control),
        )
    assert name == "weights"
    return lambda: _score_weight_chunk(lambda _: hidden @ ref, lambda _: hidden @ quant, ids)


@pytest.mark.parametrize(
    "name", ["stress", "stress with control", "deployment with control", "weights"]
)
def test_scoring_step_peak_stays_within_the_preflight_estimate(name):
    """Bug caught: an mlx release (or a scoring change) makes the step hold more logits-sized
    arrays than the pre-flight counts, so a window that is let through no longer fits. The second
    limit catches one more whole array, such as ``model(...)[0]`` in place of ``.squeeze(0)`` in
    both forwards: 9.3 arrays on mlx 0.32.5 instead of 8.3. Not caught: that change in a single
    forward or in the deployment lane (half an array), and on 0.31.2, which holds two fewer."""
    counted = kvmod._paired_logits_bytes(POSITIONS + 1, VOCAB) / ARRAY_BYTES
    peak = _peak_arrays(lambda: _lane(name))
    assert peak <= counted, f"{name}: peak {peak:.2f} arrays, pre-flight counts {counted:.2f}"
    assert peak <= 9.0, f"{name}: peak {peak:.2f} arrays, one more than the graph needs"


@pytest.mark.parametrize("name", ["stress with control", "deployment with control"])
def test_control_step_returns_with_its_buffers_released(name):
    """Bug caught: the wait after the control scores is gone, so the step returns while their
    logits-sized buffers are still counted and the next chunk adds to them. Read right after the
    return, before anything else here waits; the six per-position results are 0.0004 arrays."""
    step = _lane(name)
    gc.collect()
    mx.synchronize()
    before = mx.get_active_memory()
    left_over = []
    for _ in range(CHUNKS):
        results = step()
        left_over.append(round((mx.get_active_memory() - before) / ARRAY_BYTES, 3))
        assert len(results) == 6
        del results
        mx.synchronize()
    assert max(left_over) <= 0.01, f"{name}: {left_over} arrays still held after each step"


def test_reduce_pair_holds_one_result_graph_at_a_time():
    """Bug caught: the four results are evaluated together again, which keeps the log-softmax
    temporaries of all of them alive at once (11.3 arrays instead of 7.3 on mlx 0.32.5)."""

    def prepare() -> Callable[[], tuple[mx.array, ...]]:
        ref = mx.random.normal((POSITIONS, VOCAB), key=mx.random.key(1))
        quant = ref + mx.random.normal((POSITIONS, VOCAB), key=mx.random.key(2))
        targets = _token_ids()[1:]
        mx.eval(ref, quant, targets)
        return lambda: _reduce_pair(ref, quant, targets)

    peak = _peak_arrays(prepare)
    assert peak <= 7.5, f"peak {peak:.2f} arrays, the two inputs included"


def test_reduce_pair_starts_each_result_with_the_previous_buffers_released(monkeypatch):
    """Bug caught: a result is built while the buffers of the one before it are still counted, so
    on some runs they add to its own (up to 9.75 arrays in a --control run instead of 8.25).
    Read on entry to each metric and once after the return; only the four per-position results
    may be live on top of the inputs. Not caught: a missing wait after the flips, whose
    buffers are nearly always gone by then anyway."""
    ref = mx.random.normal((POSITIONS, VOCAB), key=mx.random.key(1))
    quant = ref + mx.random.normal((POSITIONS, VOCAB), key=mx.random.key(2))
    targets = _token_ids()[1:]
    mx.eval(ref, quant, targets)
    gc.collect()
    mx.synchronize()
    inputs = mx.get_active_memory()
    left_over: list[tuple[str, float]] = []

    def read(when: str) -> None:
        left_over.append((when, round((mx.get_active_memory() - inputs) / ARRAY_BYTES, 3)))

    def reading_on_entry(name: str) -> Callable[..., mx.array]:
        metric = getattr(_paired, name)

        def entered(*args: mx.array) -> mx.array:
            read(name)
            return metric(*args)

        return entered

    for name in ("kl_divergence", "top_token_flips", "token_nll"):
        monkeypatch.setattr(_paired, name, reading_on_entry(name))
    results = _reduce_pair(ref, quant, targets)
    read("return")
    assert len(results) == 4
    assert len(left_over) == 5, left_over
    assert max(arrays for _, arrays in left_over) <= 0.01, left_over
