"""Measure how many logits-sized arrays one scoring step holds, now and in version 0.12.2.

    uv run --no-sync python scripts/measure_scoring_peak.py

Nothing is downloaded: the models are random arrays and a one-layer random Llama. The run stays
under four minutes and 1.5 GB of MLX memory, and writes
``_artifacts/samples/scoring_peak/mlx-<version>.json``, named after the installed mlx.

One array is ``[window - 1, vocabulary]`` in float32. A peak is MLX's allocator peak less what was
live before the step (the model weights), with MLX's buffer cache off and the package's memory caps
on. It is not the size of the process. Peaks depend on GPU timing, so each lane runs many times.
"""

import argparse
import copy
import datetime
import gc
import importlib.metadata
import json
import platform
import statistics
import subprocess
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models import llama
from mlx_lm.models.cache import make_prompt_cache

import mlx_quant_fidelity
from mlx_quant_fidelity._memory_caps import device_string, install_memory_caps
from mlx_quant_fidelity.metrics.flip import top_token_flips
from mlx_quant_fidelity.metrics.kl import kl_divergence
from mlx_quant_fidelity.metrics.perplexity import token_nll
from mlx_quant_fidelity.probes import kv, weights
from mlx_quant_fidelity.probes.kv_methods import StockKVMethod

ROOT = Path(__file__).resolve().parents[1]
SEED = 7
MAX_MLX_BYTES = 1_500_000_000
MAX_ARRAY_BYTES = MAX_MLX_BYTES // 40  # room for 40 arrays; the earlier step can need over 20
Forward = Callable[[mx.array], mx.array]
Step = Callable[[], tuple[mx.array | None, ...]]


def random_arrays(positions: int, vocab: int) -> tuple[Any, ...]:
    """Float16 logits from one random product, computed inside the step and held by nobody."""
    hidden = mx.random.normal((1, positions, 16), dtype=mx.float16)
    ref = mx.random.normal((16, vocab), dtype=mx.float16)
    quant, control = (ref + mx.random.normal(ref.shape, dtype=mx.float16) * s for s in (0.1, 0.05))
    mx.eval(hidden, ref, quant, control)

    def head(state: mx.array) -> SimpleNamespace:  # cache and KV method: selects the output head
        cache = SimpleNamespace(state=state)
        cache.make_cache = lambda n_layers: [cache] * n_layers
        cache.convert_prefix = lambda full: [cache] * len(full)
        return cache

    def model(inp: mx.array, cache: list[Any]) -> mx.array:
        return hidden[:, : inp.shape[1]] @ cache[0].state

    full, method = head(ref), head(quant)
    pair = partial(model, cache=[full]), partial(model, cache=[method])
    return model, lambda: [full], method, head(control), *pair


def random_llama(positions: int, vocab: int) -> tuple[Any, ...]:
    """mlx-lm's Llama with one small random layer, its real KV caches and a 4-bit copy."""
    del positions  # the token ids carry the length
    config = {"model_type": "llama", "hidden_size": 128, "intermediate_size": 128}
    config |= {"num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2}
    config |= {"rms_norm_eps": 1e-5, "vocab_size": vocab, "tie_word_embeddings": False}
    model = llama.Model(llama.ModelArgs(**config))
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    quantized = copy.deepcopy(model)
    nn.quantize(quantized, group_size=64, bits=4)
    mx.eval(quantized.parameters())
    method = StockKVMethod(bits=4, group_size=64)
    full_cache = partial(make_prompt_cache, model)
    return model, full_cache, method, method.control_method(), model, quantized


def earlier_step(
    reference: Forward, quantized: Forward, ids: mx.array, start: int = 0, control: Any = None
) -> tuple[mx.array, ...]:
    """Run the scoring step of version 0.12.2, kept here to compare with the present one.

    ``[0]`` takes the batch axis off, and the four results are built first and evaluated together:
    by the caller, or here in deployment (``start`` above 0) and with a control forward.
    """
    ref = reference(ids[None, :-1])[0].astype(mx.float32)
    if start:
        mx.eval(ref)
    quant = quantized(ids[None, start:-1])[0].astype(mx.float32)
    scored, targets = ref[start:] if start else ref, ids[1 + start :]
    scores = (kl_divergence(scored, quant), top_token_flips(scored, quant))
    scores += (token_nll(scored, targets), token_nll(quant, targets))
    if start or control:
        mx.eval(*scores)
    if control:
        del quant
        third = control(ids[None, start:-1])[0].astype(mx.float32)
        control_scores = kl_divergence(scored, third), top_token_flips(scored, third)
        if not start:  # in deployment, 0.12.2 still held the control logits here
            del third
        mx.eval(*control_scores)
        scores += control_scores
    return scores


def lanes(stand_in: tuple[Any, ...], ids: mx.array) -> dict[str, tuple[Step, Step]]:
    """Each lane as (the earlier step, the package's own present one), on the same arrays."""
    model, full, method, control, reference, quantized = stand_in
    quant, third = (partial(m.make_cache, n_layers=1) for m in (method, control))

    def on(cache: list[Any]) -> Forward:
        return partial(model, cache=cache)

    def converted(cache: list[Any], control_cache: list[Any] | None = None) -> Forward:
        def forward(inp: mx.array) -> mx.array:
            model(ids[None, :1], cache=cache)  # the first token in full precision
            mx.eval([c.state for c in cache])
            if control_cache is not None:  # first, while the cache is still in full precision
                control_cache[:] = control.convert_prefix(cache)
            cache[:] = method.convert_prefix(cache)
            return model(inp, cache=cache)

        return forward

    return {
        "stress": (
            lambda: earlier_step(on(full()), on(quant()), ids),
            lambda: kv._score_chunk(model, ids, full(), quant()),
        ),
        "stress --control": (
            lambda: earlier_step(on(full()), on(quant()), ids, control=on(third())),
            lambda: kv._score_chunk_stress_control(model, ids, full(), quant(), control, 1),
        ),
        "deployment": (
            lambda: earlier_step(on(full()), converted(full()), ids, start=1),
            lambda: kv._score_chunk_deployment(
                model, ids, full(), full(), quantize_start=1, method=method
            ),
        ),
        "deployment --control": (
            lambda: earlier_step(on(full()), converted(full(), c := []), ids, 1, control=on(c)),
            lambda: kv._score_chunk_deployment(
                model, ids, full(), full(), quantize_start=1, method=method, control_method=control
            ),
        ),
        "weights": (
            lambda: earlier_step(reference, quantized, ids),
            lambda: weights._score_weight_chunk(reference, quantized, ids),
        ),
    }


def run_once(step: Step, chunks: int) -> tuple[int, list[bytes]]:
    """Peak bytes above what was live, and the last results, of ``chunks`` steps in a row."""
    mx.synchronize()
    mx.reset_peak_memory()
    live = mx.get_active_memory()
    for _ in range(chunks):  # as in the package's scoring loops, no wait between two chunks
        out = [a for a in step() if a is not None]
        mx.eval(*out)
        mx.clear_cache()
    mx.synchronize()
    peak = mx.get_peak_memory()
    if peak > MAX_MLX_BYTES:
        sys.exit(f"stopped: {peak} bytes of MLX memory, above {MAX_MLX_BYTES}")
    return peak - live, [np.array(a).tobytes() for a in out]


def measure(steps: tuple[Step, Step], chunks: int, repeats: int, unit: int) -> dict[str, Any]:
    """Lowest, median and highest peak of both steps, run in turn; stop if a result differs."""
    peaks: dict[str, list[float]] = {"earlier": [], "present": []}
    expected = None
    gc.collect()
    for _ in range(repeats):
        for which, step in zip(peaks, steps, strict=True):
            peak, results = run_once(step, chunks)
            peaks[which].append(peak / unit)
            expected = expected or results
            if results != expected:
                sys.exit(f"the {which} step gives other results, bit for bit")
    names = {"lowest": min, "median": statistics.median, "highest": max}
    return {w: {n: round(f(seen), 3) for n, f in names.items()} for w, seen in peaks.items()}


def git(*args: str) -> str:
    """Output of a read-only git command in this repository."""
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True)


def main() -> int:
    """Measure every lane, then write the record; nothing is written if a check fails."""
    parser = argparse.ArgumentParser(description="Memory peak of the scoring step.")
    parser.add_argument("--sizes", nargs="+", default=["64x32000", "511x15000"])
    parser.add_argument("--repeats", type=int, choices=range(20, 61), metavar="20..60", default=40)
    args = parser.parse_args()
    if not Path(mlx_quant_fidelity.__file__).is_relative_to(ROOT / "src"):
        sys.exit("the imported package is not this repository's: put its src on PYTHONPATH")
    sizes = {size: [int(n) for n in size.split("x")] for size in args.sizes}
    if max(4 * positions * vocab for positions, vocab in sizes.values()) > MAX_ARRAY_BYTES:
        parser.error(f"one array of a size would be above {MAX_ARRAY_BYTES} bytes")
    commit = git("rev-parse", "HEAD").strip()
    others = (".", ":(exclude)_artifacts/samples/scoring_peak")  # the records do not count
    status = git("status", "--porcelain", "-uall", "--", *others)
    changed = [line[3:] for line in status.splitlines()]
    if install_memory_caps() == (0, 0):
        sys.exit("stopped: the memory caps could not be installed")
    mx.set_cache_limit(0)
    rows: list[dict[str, Any]] = []
    for size, shape in sizes.items():
        for name, build in (("random arrays", random_arrays), ("random Llama", random_llama)):
            mx.random.seed(SEED)
            ids = mx.random.randint(0, shape[1], (shape[0] + 1,))
            for lane, steps in lanes(build(*shape), ids).items():
                for chunks in (1, 3):
                    peaks = measure(steps, chunks, args.repeats, 4 * shape[0] * shape[1])
                    row = {"stand_in": name, "lane": lane, "size": size, "chunks": chunks}
                    rows.append(row | peaks)
                    print(*rows[-1].values(), sep=" | ", flush=True)
    highest = {w: max(row[w]["highest"] for row in rows) for w in ("earlier", "present")}
    version = importlib.metadata.version("mlx")
    record = {
        "mlx": version,
        "mlx_lm": importlib.metadata.version("mlx-lm"),
        "machine": device_string(),
        "macos": platform.mac_ver()[0],
        "date": datetime.date.today().isoformat(),
        "source": {"commit": commit, "dirty": bool(changed), "dirty_files": changed},
        "seed": SEED,
        "sizes": args.sizes,
        "repeats": args.repeats,
        "mlx_buffer_cache_limit_bytes": 0,
        "unit": "one [window - 1, vocabulary] float32 array",
        "same_results_bit_for_bit": True,  # measure() stops the run otherwise
        "highest": highest,
        "rows": rows,
    }
    out = ROOT / "_artifacts" / "samples" / "scoring_peak" / f"mlx-{version}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(f"mlx {version}: highest peak in arrays {highest}, results the same bit for bit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
