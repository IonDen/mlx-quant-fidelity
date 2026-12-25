"""Teacher-forced, streaming KV-quant fidelity probe."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
import importlib.metadata
import operator
import types
from typing import TYPE_CHECKING, cast

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm.models.base import BaseModelArgs
from mlx_lm.models.cache import make_prompt_cache

from mlx_quant_fidelity._memory_caps import (
    caps_warning,
    compute_safe_caps_gb,
    device_string,
    install_memory_caps,
)
from mlx_quant_fidelity.corpora.provenance import scored_provenance
from mlx_quant_fidelity.costs import KVLayout, kv_gate_layout, kv_layout, v_dim_kwarg
from mlx_quant_fidelity.errors import (
    CacheNotQuantizableError,
    CompareConfigError,
    CorpusError,
    LogitsBudgetError,
    QuantFidelityError,
    QuantizeStartError,
)
from mlx_quant_fidelity.metrics import bucket_by_depth, kl_divergence, summarize, top_token_flips
from mlx_quant_fidelity.policy import verdict_for
from mlx_quant_fidelity.probes._paired import (
    ProgressFn,
    _Aggregate,
    _aggregate_chunks,
    _check_exact_zero,
    _reduce_pair,
    _require_finite,
    report_chunk_progress,
)
from mlx_quant_fidelity.probes._preload import load_checked, preload_check
from mlx_quant_fidelity.probes.kv_methods import (
    ControlLaneMethod,
    PartialCoverageMethod,
    StockKVMethod,
    TurboQuantKVMethod,
    TurboQuantVOnlyKVMethod,
    _gate_turboquant_layout,
    check_before_load,
)
from mlx_quant_fidelity.probes.kv_methods import (
    packed_width_mismatch as packed_width_mismatch,  # re-exported: historical import site
)
from mlx_quant_fidelity.report import FidelityReport

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from mlx_quant_fidelity.corpora.provenance import Corpus, CorpusProvenance
    from mlx_quant_fidelity.metrics import DepthBucketSummary, ScalarSummary
    from mlx_quant_fidelity.probes.kv_methods import KVCacheMethod, LayerCoverage


# Hard ceiling on chunk_length (kernel-panic safety surface — paired fp32 logits scale with
# window x vocab, see the memory gate in score_kv_config). 4096 is the longest window ever
# measured: ~13.5 GiB on Llama-3.2-1B-4bit (vocab ~128k), mlx 0.31.2, 32 GB M1 Max, 2026-08-09
# (docs/measurement-principles.md, scripts/spike_long_window_memory.py). It does not mean that
# 4096 runs: _preflight_logits_budget gates window x vocab against the installed wired cap, and
# its estimate now refuses that same run on that machine (longest window there: 2931 tokens).
MAX_CHUNK_LENGTH = 4096

# Fraction of the installed wired cap the per-chunk paired-logits estimate may occupy before the
# probe refuses to run. Leaves room for model weights, the KV cache, and the allocator's retained
# pool — the estimate covers only the transient logits/log-softmax working set.
LOGITS_BUDGET_FRACTION = 0.7

# Bytes-per-window multiplier: how many [positions, vocab] fp32 arrays the pre-flight counts for
# one chunk. PROVISIONAL until a real model is measured on mlx 0.32.1 or newer.
# - Small stand-ins less their weights, MLX's buffer cache off (scripts/measure_scoring_peak.py):
#   up to 8.5 on mlx 0.32.5 and 0.33.0, 6.5 on 0.31.2. With the real cache limit, active plus
#   cached memory at the end of a chunk stayed within these figures.
# - Llama-3.2-1B-4bit with the 0.12.2 step on 0.31.2 (docs/measurement-principles.md, 2026-08-09):
#   slope ~6.6 from window 2048 to 4096, KV cache growth included, weights not. On the stand-ins
#   that step typically peaks at about 7 to 9.5 with one chunk, and single runs can go far higher;
#   larger arrays can read lower, probably because mlx splits the graph over command buffers and
#   frees some earlier.
_LOGITS_ARRAYS_PER_WINDOW = 10

# Estimate above which the report carries a memory warning (the band below the hard gate).
_LOGITS_WARN_BYTES = 4 * 1024**3

# Method names carrying a MEASURED long-window receipt in docs/measurement-principles.md (the
# long-window memory spike, scripts/spike_long_window_memory.py, run per method lane). A method
# name outside this set has no measured evidence that windows above 512 stay within the memory
# ceiling, so it still gets the interim >512 warning below.
RECEIPTED_METHODS = frozenset({"stock", "turboquant", "turboquant-vonly", "affine"})


# Headroom kept free of the device working set on top of weights + transient estimate.
RESIDENT_HEADROOM_BYTES = 2 * 1024**3

# Largest window gated without a known vocabulary: above it an underivable vocab_size refuses.
UNKNOWN_VOCAB_MAX_WINDOW = 512


def _model_arg(args: object, name: str) -> object:
    """Read a geometry field from ``args``, falling back to ``args.text_config``.

    mlx-lm wrapper architectures keep their language-model geometry under ``text_config``
    (a dict or an object). Returns None for a missing field or a non-positive int (0 is how
    some configs say "derive it").
    """

    def _clean(value: object) -> object:
        if isinstance(value, int) and not isinstance(value, bool) and value <= 0:
            return None
        return value

    value = _clean(getattr(args, name, None))
    if value is not None:
        return value
    text_config = getattr(args, "text_config", None)
    if text_config is None:
        return None
    if isinstance(text_config, dict):
        return _clean(text_config.get(name))
    return _clean(getattr(text_config, name, None))


def model_resident_bytes(model: object) -> int:
    """Bytes held by the model's parameters (metadata only, no evaluation); 0 if unknown.

    Arrays shared under several keys (tied embeddings) are counted once.
    """
    params = getattr(model, "parameters", None)
    if not callable(params):
        return 0
    try:
        flat = cast("list[tuple[str, mx.array]]", tree_flatten(params()))
        # Tied weights appear under several keys but occupy one buffer: count each once.
        unique = {id(leaf): leaf for _, leaf in flat if hasattr(leaf, "nbytes")}
        return sum(int(leaf.nbytes) for leaf in unique.values())
    except Exception:
        return 0


def _max_working_set_bytes() -> int:
    """The device's recommended working-set size in bytes; 0 when not reported."""
    try:
        info = mx.device_info()
    except Exception:
        return 0
    return int(info.get("max_recommended_working_set_size", 0) or 0)


def _paired_logits_bytes(window: int, vocab: int) -> int:
    """Estimated transient bytes held by the paired fp32 logits for one chunk."""
    return _LOGITS_ARRAYS_PER_WINDOW * (window - 1) * int(vocab) * 4


def _longest_window(fits: Callable[[int], bool], shortest: int = 2) -> int:
    """The longest window up to ``MAX_CHUNK_LENGTH`` that ``fits``; 0 when none does.

    Tried one by one from the top, since the bytes need not grow evenly with the window.
    """
    return next((w for w in range(MAX_CHUNK_LENGTH, shortest - 1, -1) if fits(w)), 0)


def _preflight_logits_budget(
    window: int | None,
    vocab: int | None,
    *,
    method_ws_bytes: int = 0,
    control_bytes: int = 0,
    cache_bytes: int = 0,
    resident_bytes: int = 0,
    remedy: str | None = None,
    extra_at: Callable[..., tuple[int, int, int]] | None = None,
    shortest: int = 2,
) -> str | None:
    """Refuse windows whose paired-logits + method/control working-set estimate exceeds the cap.

    ``method_ws_bytes`` (the scored method's own :meth:`KVCacheMethod.working_set_bytes`) and
    ``control_bytes`` (the control cache's stored + working-set bytes, when ``--control`` is on)
    both ADD to the paired-logits estimate, for both the gate comparison and the warn band —
    they are real resident/transient memory the same run holds, not a separate budget.

    Returns a warning string (or None) for the band below the gate; raises
    ``LogitsBudgetError`` above it. The gate runs BEFORE any cache construction or forward
    pass — a warning emitted in the report arrives after the allocation it was meant to
    prevent, which is exactly the pageable-allocation paging-storm path the ceiling exists to
    avoid.

    ``resident_bytes`` (the model's parameter bytes) is checked first and on its own (weights
    alone must fit in the device working set less ``RESIDENT_HEADROOM_BYTES``, whatever the
    window or vocab), then together with the estimate and ``cache_bytes`` (the KV caches the run
    holds). ``cache_bytes`` counts ONLY in that working-set rule, in full: the 70%-of-wired budget
    limits the logits working set, not everything the run holds.

    A refusal that depends on the window names the longest one, from ``shortest`` up, that passes
    both rules. ``extra_at(window=w)`` gives the three byte figures at another window; without it
    they are taken as fixed. ``remedy`` is a note that replaces the ``--control`` hint.

    Skipped (warning path only) when the device reports no working-set size, since there is
    no cap to measure against.
    """
    max_ws = _max_working_set_bytes()
    if max_ws and resident_bytes > max_ws - RESIDENT_HEADROOM_BYTES:
        # Independent of window and vocab: the weights alone leave no room, so no --chunk-length
        # can help.
        raise LogitsBudgetError(
            f"model weights {resident_bytes / 1024**3:.1f} GiB alone exceed the "
            f"{(max_ws - RESIDENT_HEADROOM_BYTES) / 1024**3:.1f} GiB limit (device working set "
            f"{max_ws / 1024**3:.1f} GiB less {RESIDENT_HEADROOM_BYTES / 1024**3:.0f} GiB "
            "headroom): this model does not fit this device; see docs/measurement-principles.md."
        )
    if window is not None and window > UNKNOWN_VOCAB_MAX_WINDOW and not vocab:
        advice = f"; use --chunk-length {UNKNOWN_VOCAB_MAX_WINDOW} or smaller."
        if shortest > UNKNOWN_VOCAB_MAX_WINDOW:
            advice = (
                f", and this --quantize-start needs at least {shortest} tokens. No window it "
                "allows can be checked: a smaller --quantize-start is needed "
                f"({UNKNOWN_VOCAB_MAX_WINDOW - 2} or less)."
            )
        raise LogitsBudgetError(
            f"chunk_length={window}: vocab_size is not derivable for this architecture, so a "
            f"window above {UNKNOWN_VOCAB_MAX_WINDOW} cannot be gated{advice}"
        )
    if not vocab or not window:
        return (
            f"per-chunk paired fp32 logits budget is UNCHECKED (vocab_size={vocab!r}, "
            f"chunk_length={window!r}): one of them is not derivable, so the estimate could "
            "not be gated against the installed wired cap. Prefer a smaller --chunk-length "
            "on an unfamiliar architecture."
        )
    wired_gb, _ = compute_safe_caps_gb()
    gate = int(LOGITS_BUDGET_FRACTION * wired_gb * 1024**3)

    def verdict(w: int, method_ws: int, control: int, caches: int) -> tuple[int, str | None]:
        """The estimate at window ``w`` and the rule that refuses it, if any."""
        est = _paired_logits_bytes(w, vocab) + method_ws + control
        if max_ws and resident_bytes + est + caches > max_ws - RESIDENT_HEADROOM_BYTES:
            return est, "working set"
        return est, "budget" if wired_gb and est > gate else None

    def fits(w: int, *, keep_control: bool = True) -> bool:
        try:
            method_ws, control, caches = extra_at(window=w) if extra_at else fixed
        except Exception:
            return False  # a run at a window the method cannot size would fail too
        return verdict(w, method_ws, control if keep_control else 0, caches)[1] is None

    fixed = (method_ws_bytes, control_bytes, cache_bytes)
    est, refused_by = verdict(window, *fixed)
    if refused_by:
        longest = _longest_window(fits, shortest)
        advice = "No --chunk-length fits this run on this machine"
        if longest:
            advice = f"The longest --chunk-length that fits is {longest}"
        if remedy is not None:
            advice += f" ({remedy})"
        elif control_bytes > 0:
            bare = _longest_window(functools.partial(fits, keep_control=False), shortest)
            if bare > longest:
                hint = f", or {bare} if you" if longest else " unless you"
                advice += f"{hint} drop --control"
    if refused_by == "working set":
        raise LogitsBudgetError(
            f"chunk_length={window} at vocab_size={int(vocab)}: model weights "
            f"{resident_bytes / 1024**3:.1f} GiB + per-chunk working set "
            f"{(est + cache_bytes) / 1024**3:.1f} GiB exceed the {(max_ws - RESIDENT_HEADROOM_BYTES) / 1024**3:.1f}"
            f" GiB limit (device working set {max_ws / 1024**3:.1f} GiB less "
            f"{RESIDENT_HEADROOM_BYTES / 1024**3:.0f} GiB headroom). {advice}; "
            "see docs/measurement-principles.md."
        )
    if refused_by == "budget":
        raise LogitsBudgetError(
            f"chunk_length={window} at vocab_size={int(vocab)}: paired fp32 logits peak ≈ "
            f"{est / 1024**3:.1f} GiB per chunk, above the {gate / 1024**3:.1f} GiB "
            f"pre-flight budget ({LOGITS_BUDGET_FRACTION:.0%} of the {wired_gb} GiB "
            f"installed wired cap). {advice}; see docs/measurement-principles.md."
        )
    if est > _LOGITS_WARN_BYTES:
        return (
            f"chunk_length={window}: paired fp32 logits peak ≈ {est / 1024**3:.1f} GiB per "
            "chunk; see docs/measurement-principles.md (Drift by position depth) for "
            "measured ceilings."
        )
    return None


def _loaded_args(model: object) -> object | None:
    """The ``ModelArgs`` of a loaded mlx-lm model: ``model.args``, else ``model.config``.

    Most mlx-lm models keep their args as ``args``; a few (youtu_llm, plamo2 and baichuan_m1
    in mlx-lm 0.31.3) keep them as ``config``. A ``config`` that is not mlx-lm's
    ``BaseModelArgs`` is not read.
    """
    args: object = getattr(model, "args", None)
    if args is not None:
        return args
    config: object = getattr(model, "config", None)
    return config if isinstance(config, BaseModelArgs) else None


def _kv_head_dim(model: object) -> int | None:
    """Best-effort per-head KV dim for the group-size gate. None if not derivable.

    ``ModelArgs.head_dim`` is frequently None (llama populates the real value as an
    Attention-layer local, not on args), so the hidden//heads fallback is the primary
    path. ``hidden_size_per_head`` (plamo2) comes between the two. Field names are
    llama-family-specific; unusual archs return None.

    On a layout whose cached K width is known (see :func:`_kv_layout`) that width is returned.
    A layout the resolver cannot state keeps the figure above, so the memory gate keeps a number.
    """
    k_dim = _kv_layout(model).k_dim
    if k_dim is not None:
        return k_dim
    args = _loaded_args(model)
    head_dim = _model_arg(args, "head_dim")
    if isinstance(head_dim, int):
        return head_dim
    per_head = _model_arg(args, "hidden_size_per_head")  # plamo2's name for the cached width
    if isinstance(per_head, int):
        return per_head
    hidden = _model_arg(args, "hidden_size")
    heads = _model_arg(args, "num_attention_heads")
    if isinstance(hidden, int) and isinstance(heads, int):
        return hidden // heads
    return None


def _kv_layout(model: object) -> KVLayout:
    """The cached K and V widths of a loaded model, read through ``_model_arg``."""
    args = _loaded_args(model)
    return kv_layout(getattr(args, "model_type", None), lambda name: _model_arg(args, name))


def _kv_gate_layout(args: object) -> KVLayout:
    """The layout the memory gate sizes (see :func:`~mlx_quant_fidelity.costs.kv_gate_layout`)."""
    return kv_gate_layout(getattr(args, "model_type", None), lambda name: _model_arg(args, name))


def _kv_heads(args: object, layout: KVLayout) -> object:
    """The heads the cache is split over: the layout's own count, else the config's KV heads."""
    return (
        layout.n_heads
        or _model_arg(args, "num_key_value_heads")
        or _model_arg(args, "num_attention_heads")
    )


def _preload_model_args(config: Mapping[str, object]) -> object | None:
    """The ``ModelArgs`` mlx-lm's ``load_model`` will build from ``config``; None if unsure.

    Same class lookup (``MODEL_REMAPPING`` included) and the same ``from_dict`` on the same
    dict, so a field ``from_dict`` drops or defaults is dropped or defaulted here too. A config
    naming its own ``model_file``, or any failure on the way (unknown model type, import error,
    a renamed mlx-lm helper, a ``from_dict`` error), gives None and leaves the call to the load.
    Importing an mlx-lm model module builds no model and allocates no weights.
    """
    if config.get("model_file") is not None:
        return None
    try:
        from mlx_lm import utils as mlx_lm_utils

        # Mirrors mlx_lm.utils.load_model (0.31.3): `get_model_classes(config=config)` (the
        # private `_get_classes` by default) picks the ModelArgs class, then
        # `model_args_class.from_dict(config)` builds the args. A deep copy keeps a lookup or
        # from_dict that edits a nested dict away from the caller's config.
        params = copy.deepcopy(dict(config))
        _model_cls, args_cls = mlx_lm_utils._get_classes(config=params)
        return args_cls.from_dict(params)  # type: ignore[no-any-return]
    except (Exception, SystemExit):  # never refuse on a guess: the post-load gate decides
        return None


def _gate_layout_before_load(method: KVCacheMethod, config: Mapping[str, object]) -> None:
    """Run the post-load TurboQuant layout gate on the args ``config`` will load as.

    Raises the same CacheNotQuantizableError, with the same message, that
    :func:`score_kv_config` raises after the load. Anything else lets the run go on to the load.
    Other methods are never refused here, so no model module is imported for them.
    """
    if not isinstance(method, TurboQuantKVMethod | TurboQuantVOnlyKVMethod):
        return
    args = _preload_model_args(config)
    if args is None:
        return
    model_type = str(getattr(args, "model_type", "unknown"))
    try:
        layout = _kv_layout(types.SimpleNamespace(args=args))
    except Exception:  # an args object the reader cannot handle: leave it to the load
        return
    _gate_turboquant_layout(method, layout, model_type=model_type)


def _score_chunk(
    model: object,
    ids: mx.array,
    ref_cache: list[object],
    quant_cache: list[object],
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """One teacher-forced chunk: forward twice on identical tokens, reduce to per-position scalars.

    Returns (kl[positions-1], flips[positions-1], ref_nll[positions-1], quant_nll[positions-1]).
    The returns are already evaluated; this function holds no logits beyond its own frame.
    """
    inp = ids[None, :-1]
    targets = ids[1:]
    ref_logits = model(inp, cache=ref_cache).squeeze(0).astype(mx.float32)  # type: ignore[operator]
    quant_logits = model(inp, cache=quant_cache).squeeze(0).astype(mx.float32)  # type: ignore[operator]
    return _reduce_pair(ref_logits, quant_logits, targets)


def _score_chunk_control(
    model: object,
    ids: mx.array,
    ref_logits: mx.array,
    control_cache: list[object],
) -> tuple[mx.array, mx.array]:
    """Third forward against already-computed reference logits; KL + flips only."""
    control_logits = model(ids[None, :-1], cache=control_cache).squeeze(0).astype(mx.float32)  # type: ignore[operator]
    return kl_divergence(ref_logits, control_logits), top_token_flips(ref_logits, control_logits)


def _require_teacher_forced_positions(chunks: Sequence[mx.array]) -> None:
    """Every scored chunk needs at least one teacher-forced position (2 tokens)."""
    if any(c.shape[0] < 2 for c in chunks):
        raise CorpusError(
            "every corpus chunk must have at least 2 tokens (one teacher-forced position)."
        )


def _declared_length(corpus: Corpus) -> int | None:
    """The tokens a chunk the corpus declares, as a plain ``int``; None when it is missing.

    A NumPy number would carry its own rounding and overflow into the memory estimate.
    """
    declared = getattr(corpus.provenance, "chunk_length", None)
    if declared is None:
        return None
    try:
        return operator.index(declared)
    except TypeError:
        raise CorpusError(
            f"corpus.provenance.chunk_length is {declared!r}, not an integer: declare a whole "
            "number of tokens."
        ) from None


def _known_length(corpus: Corpus) -> int:
    """The declared length for a run that must know it: a missing one is refused."""
    declared = _declared_length(corpus)
    if declared is None:
        raise CorpusError(
            "corpus.provenance.chunk_length is missing, and the memory check counts it: declare "
            f"the length of the longest chunk to score (at most {MAX_CHUNK_LENGTH} tokens)."
        )
    return declared


def _require_declared_length(corpus: Corpus, max_chunks: int | None) -> int | None:
    """The declared length; refuses a corpus with a longer chunk to score.

    The memory check counts the declared length. A missing one is not compared.
    """
    declared = _declared_length(corpus)
    found = max((c.shape[0] for c in corpus.chunks[:max_chunks]), default=0)
    if declared is not None and found > declared:
        advice = f"declare {found}, or pass shorter chunks."
        if found > MAX_CHUNK_LENGTH:
            advice = f"pass chunks of at most {MAX_CHUNK_LENGTH} tokens and declare their length."
        raise CorpusError(
            f"the longest corpus chunk to score has {found} tokens, but "
            f"corpus.provenance.chunk_length declares {declared}. The memory check counts the "
            f"declared length: {advice}"
        )
    return declared


def _resolve_method(
    method: KVCacheMethod | None, kv_bits: int, kv_group_size: int
) -> KVCacheMethod:
    """Explicit ``method`` wins; the 0.5.x ``kv_bits``/``kv_group_size`` sugar builds stock."""
    if method is None:
        return StockKVMethod(bits=kv_bits, group_size=kv_group_size)
    if kv_bits != 4 or kv_group_size != 64:
        raise CompareConfigError(
            "pass either method= or kv_bits/kv_group_size, not both "
            "(the sugar only builds the stock method)."
        )
    return method


def _measured_bytes_per_token(method: KVCacheMethod, cache: list[object]) -> int | None:
    """Stored bytes / stored positions of a filled cache list; None if the cache has no offset."""
    offset = getattr(cache[0], "offset", None) if cache else None
    if not isinstance(offset, int) or offset <= 0:
        return None
    return round(method.measured_bytes(cache) / offset)


def _score_chunk_deployment(
    model: object,
    ids: mx.array,
    ref_cache: list[object],
    quant_cache: list[object],
    *,
    quantize_start: int,
    method: KVCacheMethod,
    control_method: KVCacheMethod | None = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array | None, mx.array | None]:
    """Deployment split: compute the prefix in full precision, then convert the stored cache.

    Returns per-position (kl, flips, ref_nll, quant_nll) over ONLY the post-boundary
    [n:L-1) prediction positions, plus (control_kl, control_flips) over the same region when
    ``control_method`` is given (``(None, None)`` otherwise). `quant_cache` starts
    full-precision (make_prompt_cache) and is converted at the boundary via
    ``method.convert_prefix`` (mirrors mlx-lm's maybe_quantize_kv_cache). Segment 1 (the
    full-precision prefix [0:n)) exists only to fill the cache: it is evaluated for its cache
    state and its logits are never kept or reduced, so no lm_head output, fp32 cast or
    log-softmax is spent on positions the report excludes. The control lane likewise never
    scores the prefix; it exists to isolate quantizer error at the boundary, not to double
    as a stress-mode run over the whole chunk.
    """
    n = quantize_start
    targets = ids[1:]
    ref_logits = model(ids[None, :-1], cache=ref_cache).squeeze(0).astype(mx.float32)  # type: ignore[operator]
    mx.eval(ref_logits)
    # Segment 1: prefix [0:n) through the full-precision quant_cache (identical to ref there).
    # Only the cache state is needed; collapse the seg-1 graph before the boundary.
    model(ids[None, :n], cache=quant_cache)  # type: ignore[operator]
    mx.eval([c.state for c in quant_cache])  # type: ignore[attr-defined]
    # Boundary: control conversion FIRST, while quant_cache still holds fp state -- the
    # bundled conversion below mutates quant_cache in place and would leave nothing for the
    # control lane to replay from if it ran second.
    control_caches = control_method.convert_prefix(quant_cache) if control_method else None
    quant_cache[:] = method.convert_prefix(quant_cache)  # in place: the caller's list sees it
    # Segment 2: [n:L-1) through the now-quantized cache. NOTE ids[n:-1], not ids[n:].
    seg2 = model(ids[None, n:-1], cache=quant_cache).squeeze(0).astype(mx.float32)  # type: ignore[operator]
    kl, flip, ref_nll, quant_nll = _reduce_pair(ref_logits[n:], seg2, targets[n:])
    mx.eval(kl, flip, ref_nll, quant_nll)
    del seg2  # free the bundled seg-2 logits before the control forward (two-tensor peak, spec §5)
    control_kl: mx.array | None = None
    control_flip: mx.array | None = None
    if control_caches is not None:
        control_logits = model(ids[None, n:-1], cache=control_caches).squeeze(0).astype(mx.float32)  # type: ignore[operator]
        control_kl = kl_divergence(ref_logits[n:], control_logits)
        control_flip = top_token_flips(ref_logits[n:], control_logits)
        mx.eval(control_kl, control_flip)
        mx.synchronize()  # as in _reduce_pair: the next chunk starts with these buffers released
    return kl, flip, ref_nll, quant_nll, control_kl, control_flip


# mlx-lm KVCache growth step (mlx_lm/models/cache.py, ``KVCache.step``).
_KV_STEP = 256


def _gate_extra_bytes(
    method: KVCacheMethod,
    control_m: KVCacheMethod | None,
    *,
    window: object,
    args: object,
    head_dim: int | None,
    quantize_start: int = 0,
    v_dim: int | None = None,
) -> tuple[int, int, int]:
    """(method working-set, control-cache, KV-cache) bytes for the pre-load memory gate.

    The third figure is the KV caches the run really holds, counted only against the device
    working set (see :func:`_preflight_logits_budget`): the reference run's fp16 cache (mlx-lm's ``KVCache`` grows in ``step = 256`` blocks, see
    ``mlx_lm/models/cache.py``), the scored method's stored cache, and, in deployment mode
    (``quantize_start > 0``), one more fp16 cache for the full-precision prefix held before
    conversion. A method that cannot size its cache contributes 0 for the stored term.

    Geometry comes from the ModelArgs that :func:`_loaded_args` returns and is computed BEFORE
    any cache construction (the gate's whole point is running before cache/model allocations).
    Each figure degrades to 0 (the 0.6.0 estimate) when any one piece of geometry is unknown,
    rather than guessing.

    ``head_dim`` is the cached key width and ``v_dim`` the value width; ``v_dim=None`` means
    V = K, and only a known ``v_dim`` is passed on to the methods. The head count is read from
    ``args`` here (see :func:`_kv_heads`).
    """
    n_layers = _model_arg(args, "num_hidden_layers")
    n_kv = _kv_heads(args, _kv_gate_layout(args))
    if not (
        isinstance(window, int)
        and isinstance(n_layers, int)
        and isinstance(n_kv, int)
        and head_dim is not None
    ):
        return 0, 0, 0
    widths = v_dim_kwarg(v_dim, head_dim)
    geometry = {"n_layers": n_layers, "n_kv_heads": n_kv, "head_dim": head_dim, **widths}
    method_ws_bytes = method.working_set_bytes(window=window, dtype_bytes=2, **geometry)
    v_width = head_dim if v_dim is None else v_dim
    kv_fp = n_layers * n_kv * (head_dim + v_width) * 2 * (-(-window // _KV_STEP) * _KV_STEP)
    cache_bytes = kv_fp * (2 if quantize_start > 0 else 1)
    with contextlib.suppress(CacheNotQuantizableError):
        cache_bytes += method.bytes_per_token(**geometry) * window
    control_bytes = 0
    if control_m is not None:
        control_bytes = control_m.bytes_per_token(
            **geometry
        ) * window + control_m.working_set_bytes(window=window, dtype_bytes=2, **geometry)
    return method_ws_bytes, control_bytes, cache_bytes


# The exception types a forward raises when its attention cannot consume what the cache
# returns. Measured: AttributeError ("'tuple' object has no attribute 'swapaxes'",
# mlx_lm/models/deepseek_v3.py on QuantizedKVCache, 2026-10-24). TypeError (an op's binding
# refusing a packed tuple) and NotImplementedError (an unimplemented cache path) are the same
# family. RuntimeError stays in for the partial smoke's established contract, but a memory,
# GPU-execution or Metal setup failure (a kernel or library that cannot be built or loaded) is
# never a mismatch; the markers are matched case-insensitively. ValueError is left out: the one
# known ValueError mismatch (mlx-lm's packed-width bug) is translated by the method's guard, and
# any other ValueError propagates as itself.
_CACHE_MISMATCH_ERRORS = (AttributeError, TypeError, RuntimeError)
_NOT_A_MISMATCH_MARKERS = (
    "memory",
    "alloc",
    "command buffer",
    "metal::",
    "unable to build",
    "unable to load",
)


def _is_cache_mismatch(exc: Exception) -> bool:
    """True when ``exc`` from the smoke forward means "this cache cannot run this attention"."""
    if isinstance(exc, QuantFidelityError) or not isinstance(exc, _CACHE_MISMATCH_ERRORS):
        return False
    if isinstance(exc, RuntimeError):  # NotImplementedError included
        text = str(exc).lower()
        return not any(marker in text for marker in _NOT_A_MISMATCH_MARKERS)
    return True


def _run_smoke(model: object, cache: list[object]) -> None:
    """The scoring shape in miniature: a two-token prefill, then a one-token decode on ``cache``.

    L > 1 takes an attention's prefill path with a causal mask (mlx-lm builds no mask for one
    token) and L == 1 its decode path, here at a non-zero offset; deepseek_v3 branches on
    exactly that. One ``mx.eval`` per forward, so a failure surfaces at the step that caused it.
    """
    mx.eval(model(mx.array([[0, 0]]), cache=cache))  # type: ignore[operator]
    mx.eval(model(mx.array([[0]]), cache=cache))  # type: ignore[operator]


def _runs_on_full_precision(model: object) -> bool:
    """Whether the smoke runs on the model's own full-precision caches (a fresh set)."""
    try:
        _run_smoke(model, make_prompt_cache(model))
    except Exception:
        return False
    finally:
        mx.clear_cache()
    return True


def _smoke_forward(model: object, cache: list[object], message: str) -> None:
    """Run the smoke on ``cache``; a cache mismatch becomes CacheNotQuantizableError.

    A mismatch-shaped failure is confirmed first: the same smoke must run on the model's own
    full-precision cache, or the model (not the cache) is what fails and the original error
    propagates unchanged. Anything else (memory, Metal setup, a bad shard, a package error)
    propagates unchanged too.
    """
    try:
        _run_smoke(model, cache)
    except Exception as exc:
        if not _is_cache_mismatch(exc) or not _runs_on_full_precision(model):
            raise
        raise CacheNotQuantizableError(f"{message}: {type(exc).__name__}: {exc}") from exc


def _uniform_mismatch_message(method: KVCacheMethod, model_type: str) -> str:
    """The refusal text for a uniform cache the attention cannot run on.

    Only the stock cache (the one with a quantizer-only control lane) gets the hint to try a
    dequantize-on-fetch method; any other method is that kind of method already.
    """
    if isinstance(method, ControlLaneMethod):
        return (
            f"this model's attention (model_type {model_type!r}) does not run on the "
            f"{method.name!r} method's quantized KV cache; a dequantize-on-fetch method hands "
            "the attention plain arrays and may run it: try `affine:<k>:<v>`"
        )
    return (
        f"the attention did not run on this method's cache (method {method.name!r}, "
        f"model_type {model_type!r})"
    )


def _resolve_partial_coverage(
    model: object,
    method: KVCacheMethod,
    *,
    quantize_start: int,
    control_m: KVCacheMethod | None,
    probe_warnings: list[str],
    model_type: str = "unknown",
) -> tuple[int, LayerCoverage | None]:
    """Probe the cache once: layer count, capability gate, partial coverage, smoke forward.

    A hybrid model passes ``probe_capability`` as long as ONE layer is quantizable, so this
    records which layers to quantize (stock only; quantizer-only methods do not implement the
    capability). A partial model is refused in deployment mode and with a control lane; the
    coverage note is appended to ``probe_warnings``. Every run then gets ONE smoke (a two-token
    prefill, then a one-token decode) on the cache it will score (the mixed cache for a partial
    model, the method's uniform cache otherwise), so an attention that cannot consume that cache
    is refused with CacheNotQuantizableError before any chunk is scored. The smoke cache is
    dropped and MLX's buffer cache cleared on every path; on a refusal the error's traceback
    holds it until the caller handles the error.
    """
    # make_prompt_cache is looked up as this module's global at call time (here and in the
    # smoke's full-precision re-run), so a monkeypatched kv.make_prompt_cache keeps binding.
    probe_cache = make_prompt_cache(model)
    n_layers = len(probe_cache)
    method.probe_capability(probe_cache)
    partial_coverage: LayerCoverage | None = None
    if isinstance(method, PartialCoverageMethod):
        cov = method.layer_coverage(probe_cache)
        if cov.is_partial:
            partial_coverage = cov
    del probe_cache

    if partial_coverage is not None and isinstance(method, PartialCoverageMethod):
        if quantize_start > 0:
            raise CacheNotQuantizableError(
                "partial KV coverage (a hybrid model with layers that cannot be quantized, "
                "e.g. sliding-window) is measured only in stress mode; measure it with the "
                "`kv` command without --quantize-start."
            )
        if control_m is not None:
            raise CacheNotQuantizableError(
                "partial KV coverage (a hybrid model with sliding-window or state-space layers) "
                "is measured only by the `kv` command without a control lane; it is not available "
                "in `compare kv` or with `kv --control`."
            )
        probe_warnings.append(partial_coverage.note())
        # Fail fast on an architecture whose forward cannot consume a mixed quantized /
        # full-precision cache: probe_capability only proves each layer quantizes in isolation,
        # not that the model runs over the heterogeneous list. The smoke below (a two-token
        # prefill, then a one-token decode on the same cache) turns a mid-loop crash into a
        # clean, package-rooted error before any chunk is scored.
        smoke_message = (
            "this model's forward does not run on a mixed quantized/full-precision KV cache "
            f"(partial coverage, model_type {model_type!r})"
        )
    else:
        # The uniform cache can fail the same way: deepseek_v3 caches its latent and calls
        # .swapaxes on what QuantizedKVCache returns (a packed tuple), so mlx-lm's stock cache
        # dies on the first forward while a dequantize-on-fetch cache runs.
        smoke_message = _uniform_mismatch_message(method, model_type)
    # Under the method's guard, like every scored forward, so a crash the method already
    # translates (the stock packed-width belt) surfaces with its own message.
    smoke_cache: list[object] | None = None
    try:
        with method.guard():
            if partial_coverage is not None and isinstance(method, PartialCoverageMethod):
                smoke_cache = method.make_partial_cache(make_prompt_cache(model), partial_coverage)
            else:
                smoke_cache = method.make_cache(n_layers=n_layers)
            _smoke_forward(model, smoke_cache, smoke_message)
    finally:
        del smoke_cache
        mx.clear_cache()
    return n_layers, partial_coverage


def _score_chunk_stress_control(
    model: object,
    ids: mx.array,
    ref_cache: list[object],
    quant_cache: list[object],
    control_m: KVCacheMethod,
    n_layers: int,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Stress-mode chunk with a third, quantizer-only forward.

    Peak is two vocab-wide tensors at once (spec §5): ref forward -> bundled forward ->
    reduce+eval bundled -> release bundled logits -> control forward -> reduce+eval control ->
    release ref logits. Returns (kl, flips, ref_nll, quant_nll, control_kl, control_flips).
    """
    inp, targets = ids[None, :-1], ids[1:]
    ref_logits = model(inp, cache=ref_cache).squeeze(0).astype(mx.float32)  # type: ignore[operator]
    quant_logits = model(inp, cache=quant_cache).squeeze(0).astype(mx.float32)  # type: ignore[operator]
    kl, flip, ref_nll, quant_nll = _reduce_pair(ref_logits, quant_logits, targets)
    mx.eval(kl, flip, ref_nll, quant_nll)
    del quant_logits  # bundled logits out of scope before the third forward
    control_cache = control_m.make_cache(n_layers=n_layers)
    kl_c, flip_c = _score_chunk_control(model, ids, ref_logits, control_cache)
    mx.eval(kl_c, flip_c)
    mx.synchronize()  # as in _reduce_pair: the next chunk starts with these buffers released
    del control_cache, ref_logits
    return kl, flip, ref_nll, quant_nll, kl_c, flip_c


def _control_method_for(method: KVCacheMethod, control: bool) -> KVCacheMethod | None:
    """The quantizer-only control method when ``control`` is on; refuse a method without one.

    Model-free, so ``measure_kv_fidelity`` can call it before any load.
    """
    if not control:
        return None
    if not isinstance(method, ControlLaneMethod):
        raise CompareConfigError(
            f"--control only applies to a method with a bundled quantized-attention path "
            f"(stock); method {method.name!r} is already quantizer-only "
            "(dequantize-on-fetch, standard SDPA)."
        )
    return method.control_method()


def _assemble_kv_report(
    *,
    model_id: str,
    model_revision: str | None,
    method: KVCacheMethod,
    quantize_start: int,
    agg: _Aggregate,
    n_scored: int,
    provenance: CorpusProvenance,
    warnings: list[str],
    kl_by_depth: tuple[DepthBucketSummary, ...] | None,
    measured_bpt: int | None,
    control_summary: ScalarSummary | None,
    control_flip_rate: float | None,
    working_set_bytes_per_token: int | None,
    partial_coverage: LayerCoverage | None,
) -> FidelityReport:
    """Build the frozen report from the scored aggregates (pure; no MLX work)."""
    return FidelityReport(
        model_id=model_id,
        model_revision=model_revision,
        kv_bits=method.params.get("bits"),
        kv_group_size=method.params.get("group_size"),
        quantize_start=quantize_start,
        quantize_mode="stress" if quantize_start == 0 else "deployment",
        kl=agg.kl,
        flip_rate=agg.flip_rate,
        perplexity_ref=agg.perplexity_ref,
        perplexity_quant=agg.perplexity_quant,
        perplexity_delta=agg.perplexity_quant - agg.perplexity_ref,
        n_positions=agg.n_positions,
        n_chunks=n_scored,
        corpus=provenance,
        mlx_version=importlib.metadata.version("mlx"),
        mlx_lm_version=importlib.metadata.version("mlx-lm"),
        peak_memory_bytes=int(mx.get_peak_memory()),
        cache_supported=True,
        verdict=verdict_for(agg.kl.mean, agg.kl.p99, agg.flip_rate),
        warnings=tuple(warnings),
        device=device_string(),
        kl_by_depth=kl_by_depth,
        kv_method=method.name,
        kv_method_params=dict(method.params),
        kv_method_provenance=method.provenance(),
        measured_kv_bytes_per_token=measured_bpt,
        drift_footing="bundled" if isinstance(method, ControlLaneMethod) else "quantizer_only",
        control_kl=control_summary,
        control_flip_rate=control_flip_rate,
        working_set_bytes_per_token=working_set_bytes_per_token,
        kv_partial=partial_coverage is not None,
        kv_layers_total=partial_coverage.total if partial_coverage is not None else None,
        kv_layers_quantized=(
            len(partial_coverage.quantized_indices) if partial_coverage is not None else None
        ),
        kv_layers_skipped=(
            dict(partial_coverage.skipped_types) if partial_coverage is not None else None
        ),
    )


def score_kv_config(
    model: object,
    corpus: Corpus,
    *,
    model_id: str,
    model_revision: str | None = None,
    kv_bits: int = 4,
    kv_group_size: int = 64,
    method: KVCacheMethod | None = None,
    quantize_start: int = 0,
    max_chunks: int | None = None,
    control: bool = False,
    gate_remedy: str | None = None,
    progress: ProgressFn | None = None,
) -> FidelityReport:
    """Score one KV config on an ALREADY-LOADED model (no load, no caps install).

    Shared by ``measure_kv_fidelity`` (load -> delegate) and the KV ``compare`` adapter
    (load once -> loop configs). Applies ``max_chunks`` to the provided corpus,
    so a caller-supplied corpus is capped identically to the weight probe.

    ``progress`` receives ``chunk i/n`` lines about every tenth chunk (silent when ``None``).

    ``gate_remedy`` is a note a memory-gate refusal puts after the length it names, in place of
    the ``--control`` hint, for callers whose command lacks that flag.

    ``control=True`` runs a third, quantizer-only forward per chunk (via
    ``method.control_method()``) so the report can separate quantizer error from
    quantized-attention-kernel numerics; raises CompareConfigError if ``method`` has no
    ``control_method``. In stress mode (``quantize_start=0``) the control forward covers
    the whole chunk; with ``quantize_start > 0`` the control cache converts from the same
    full-precision prefix as the bundled path and scores only the post-boundary region.
    """
    method = _resolve_method(method, kv_bits, kv_group_size)
    control_m = _control_method_for(method, control)
    probe_warnings: list[str] = []
    args = _loaded_args(model)
    model_type = str(getattr(args, "model_type", "unknown"))
    head_dim = _kv_head_dim(model)
    # Pure pre-flight first (keeps the 0.5.x warnings order: head_dim, then budget). It allocates
    # nothing, so the kernel-panic budget gate below still precedes any cache construction.
    layout = _kv_layout(model)
    _gate_turboquant_layout(method, layout, model_type=model_type)
    # `check` gets the cached widths: K (head_dim, which is the key width on a modelled MLA
    # layout) and V when it is known. On a layout the resolver cannot state it gets no width, so
    # the methods say the width is unverified instead of gating hidden // heads.
    probe_warnings.extend(
        method.check(
            head_dim=head_dim if layout.modelled else None,
            model_type=model_type,
            **v_dim_kwarg(layout.v_dim, head_dim if layout.modelled else None),
        )
    )
    _require_teacher_forced_positions(
        corpus.chunks[:max_chunks] if max_chunks is not None else corpus.chunks
    )
    window = _require_declared_length(corpus, max_chunks)
    # Gate geometry comes from the ModelArgs that _loaded_args returns and is computed BEFORE any
    # cache construction (the gate's whole point is running before cache/model allocations — see
    # make_prompt_cache below, which this precedes). Each of method_ws_bytes/control_bytes
    # degrades to 0 (the 0.6.0 estimate) when any one piece of geometry is unknown, rather than
    # guessing.
    gate_vocab = _model_arg(args, "vocab_size")
    resident = model_resident_bytes(model)
    if resident == 0 and callable(getattr(model, "parameters", None)):
        probe_warnings.append(
            "model weight size unknown; the weights were not counted in the memory gate."
        )
    # The gate may know widths that `layout` leaves out (MiniCPM3); they are used for memory only.
    gate_layout = _kv_gate_layout(args)
    extra_at = functools.partial(
        _gate_extra_bytes,
        method,
        control_m,
        args=args,
        head_dim=head_dim if gate_layout.k_dim is None else gate_layout.k_dim,
        quantize_start=quantize_start,
        v_dim=gate_layout.v_dim,
    )
    method_ws_bytes, control_bytes, cache_bytes = extra_at(window=window)
    budget_warning = _preflight_logits_budget(
        window,
        gate_vocab if isinstance(gate_vocab, int) else None,
        method_ws_bytes=method_ws_bytes,
        control_bytes=control_bytes,
        cache_bytes=cache_bytes,
        resident_bytes=resident,
        remedy=gate_remedy,
        extra_at=extra_at,
        shortest=quantize_start + 2,  # one scored position past the prefix
    )
    if budget_warning is not None:
        probe_warnings.append(budget_warning)
    # The model is loaded lazily so the gate above sizes the weights before they are read.
    # Read them now, once, so a bad shard fails here with its own error rather than inside the
    # partial-coverage smoke forward or a scored chunk.
    parameters = getattr(model, "parameters", None)
    if callable(parameters):
        mx.eval(parameters())
    if method.name not in RECEIPTED_METHODS and isinstance(window, int) and window > 512:
        probe_warnings.append(
            f"chunk_length={window}: the memory ceiling was validated on the stock method; "
            f"method {method.name!r} retains additional full-precision working buffers, so "
            "validate peak memory before trusting large windows."
        )

    n_layers, partial_coverage = _resolve_partial_coverage(
        model,
        method,
        quantize_start=quantize_start,
        control_m=control_m,
        probe_warnings=probe_warnings,
        model_type=model_type,
    )

    mode = "stress" if quantize_start == 0 else "deployment"
    chunks = corpus.chunks[:max_chunks] if max_chunks is not None else corpus.chunks
    vocab_size = gate_vocab
    if isinstance(vocab_size, int) and vocab_size > 0 and chunks:
        max_id = int(mx.max(mx.stack([mx.max(ids) for ids in chunks])))
        if max_id >= vocab_size:
            raise CorpusError(
                f"corpus contains token id {max_id} but the model's vocab_size is {vocab_size}; "
                "a mismatched tokenizer or corpus would gather out of range and produce "
                "garbage perplexity silently."
            )
    kls: list[mx.array] = []
    flips: list[mx.array] = []
    ref_nlls: list[mx.array] = []
    quant_nlls: list[mx.array] = []
    control_kls: list[mx.array] = []
    control_flips: list[mx.array] = []
    n_scored = 0
    measured_bpt: int | None = None
    for chunk_index, ids in enumerate(chunks, start=1):
        report_chunk_progress(progress, chunk_index, len(chunks))
        if quantize_start > 0 and int(ids.size) < quantize_start + 2:
            continue  # too short to have a post-boundary position; skip
        ref_cache = make_prompt_cache(model)
        kl_c: mx.array | None = None
        flip_c: mx.array | None = None
        with method.guard():
            if quantize_start == 0:
                quant_cache: list[object]
                if partial_coverage is not None and isinstance(method, PartialCoverageMethod):
                    quant_cache = method.make_partial_cache(
                        make_prompt_cache(model), partial_coverage
                    )
                else:
                    quant_cache = method.make_cache(n_layers=n_layers)
                if control_m is None:
                    kl, flip, ref_nll, quant_nll = _score_chunk(model, ids, ref_cache, quant_cache)
                else:
                    kl, flip, ref_nll, quant_nll, kl_c, flip_c = _score_chunk_stress_control(
                        model, ids, ref_cache, quant_cache, control_m, n_layers
                    )
                    control_kls.append(kl_c)
                    control_flips.append(flip_c)
            else:
                quant_cache = make_prompt_cache(model)
                kl, flip, ref_nll, quant_nll, kl_c, flip_c = _score_chunk_deployment(
                    model,
                    ids,
                    ref_cache,
                    quant_cache,
                    quantize_start=quantize_start,
                    method=method,
                    control_method=control_m,
                )
                if kl_c is not None and flip_c is not None:
                    control_kls.append(kl_c)
                    control_flips.append(flip_c)
        mx.eval(kl, flip, ref_nll, quant_nll)
        if measured_bpt is None:
            measured_bpt = _measured_bytes_per_token(method, quant_cache)
        kls.append(kl)
        flips.append(flip)
        ref_nlls.append(ref_nll)
        quant_nlls.append(quant_nll)
        n_scored += 1
        del ref_cache, quant_cache
        mx.clear_cache()

    if quantize_start > 0 and n_scored == 0:
        raise QuantizeStartError(
            f"quantize_start={quantize_start} exceeds every scored chunk's length "
            "— no position was quantized; use a smaller boundary or longer chunks."
        )

    agg = _aggregate_chunks(kls, flips, ref_nlls, quant_nlls)
    _check_exact_zero(
        kl_mean=agg.kl.mean,
        flip_rate=agg.flip_rate,
        context=(
            f"quantization did not engage (quantize_start={quantize_start}; chunk may be "
            "shorter than the keep-first-N boundary, or the quantized cache was bypassed)"
        ),
    )

    control_summary = None
    control_flip_rate = None
    if control_m is not None:
        kl_all = np.concatenate([np.asarray(k, dtype=np.float64) for k in control_kls])
        flip_all = np.concatenate(
            [np.asarray(f.astype(mx.float32), dtype=np.float64) for f in control_flips]
        )
        _require_finite("control-lane KL", kl_all, allow_inf=True)
        control_summary = summarize(kl_all)
        control_flip_rate = float(flip_all.mean())
        _check_exact_zero(
            kl_mean=control_summary.mean,
            flip_rate=control_flip_rate,
            context="the control lane saw reference logits — its cache was bypassed "
            "(control did not engage)",
        )

    kl_by_depth = None
    if mode == "stress" and kls:
        # This np.asarray conversion of kls is built exactly once here and reused for both
        # the uniform-window check and bucket_by_depth below. _aggregate_chunks (called just
        # above) does its own equivalent conversion of the SAME kls internally, so the array
        # data is technically walked twice overall — but sharing the two would mean either
        # changing _aggregate_chunks's list[mx.array] signature (it's exercised directly,
        # with that exact signature, by tests/probes/test_kv_fakeforward.py) or passing it
        # pre-converted numpy arrays where mypy --strict expects mx.array (an ignore-driven
        # type lie). _aggregate_chunks is also shared verbatim with probes/weights.py, which
        # has no depth-bucket concept at all. Not worth that churn for one extra host-side
        # float64 cast over a per-chunk KLD list.
        arrays = [np.asarray(k, dtype=np.float64) for k in kls]
        if len({a.shape[0] for a in arrays}) == 1:  # uniform windows only
            kl_by_depth = bucket_by_depth(arrays)
        else:
            probe_warnings.append(
                "depth table omitted: scored chunks have unequal lengths "
                "(drift-by-depth requires a fixed-window corpus)."
            )

    n_kv = _kv_heads(args, layout)
    # Skip this sanity check for a partial report: the analytic figure assumes every layer is
    # quantized, while measured_bpt is the real mixed cache (a few packed layers + many
    # full-precision ones), so the two never match and the dtype attribution would be wrong.
    # partial_coverage.note() already explains the mixed footprint.
    # A layout the resolver cannot state has no analytic figure to compare with, and no working
    # set: the measured figure is the only stored one, and the note says so.
    widths = v_dim_kwarg(layout.v_dim, head_dim)
    if partial_coverage is None and measured_bpt is not None and not layout.modelled:
        probe_warnings.append(
            f"this model's cache layout ({model_type!r}) is not covered by the analytic cost, so "
            "no cost is computed; measured_kv_bytes_per_token is the stored figure."
        )
    if (
        layout.modelled
        and partial_coverage is None
        and measured_bpt is not None
        and head_dim is not None
        and isinstance(n_kv, int)
    ):
        analytic = method.bytes_per_token(
            n_layers=n_layers, n_kv_heads=n_kv, head_dim=head_dim, **widths
        )
        if analytic != measured_bpt:
            probe_warnings.append(
                f"measured KV bytes/token {measured_bpt} differs from the analytic {analytic} for "
                f"method {method.name!r} (ranking uses the analytic figure; a K or V width the "
                "model's config does not state, or a scale/bias dtype other than fp16/bf16, is the "
                "usual cause)."
            )
    working_set_bytes_per_token: int | None = None
    if (
        layout.modelled
        and isinstance(window, int)
        and window > 0
        and head_dim is not None
        and isinstance(n_kv, int)
    ):
        working_set_bytes_per_token = (
            method.working_set_bytes(
                window=window,
                n_layers=n_layers,
                n_kv_heads=n_kv,
                head_dim=head_dim,
                dtype_bytes=2,
                **widths,
            )
            // window
        )
    probe_warnings.extend(method.report_warnings())

    return _assemble_kv_report(
        model_id=model_id,
        model_revision=model_revision,
        method=method,
        quantize_start=quantize_start,
        agg=agg,
        n_scored=n_scored,
        provenance=scored_provenance(corpus, len(chunks)),
        warnings=probe_warnings,
        kl_by_depth=kl_by_depth,
        measured_bpt=measured_bpt,
        control_summary=control_summary,
        control_flip_rate=control_flip_rate,
        working_set_bytes_per_token=working_set_bytes_per_token,
        partial_coverage=partial_coverage,
    )


def measure_kv_fidelity(
    model_id: str,
    *,
    kv_bits: int = 4,
    kv_group_size: int = 64,
    method: KVCacheMethod | None = None,
    quantize_start: int = 0,
    corpus: Corpus | None = None,
    max_chunks: int | None = None,
    model_revision: str | None = None,
    chunk_length: int = 512,
    control: bool = False,
    allow_custom_code: bool = False,
    progress: ProgressFn | None = None,
) -> FidelityReport:
    """Measure how much KV-cache quantization costs, via teacher-forced paired scoring.

    Args:
        model_id: HuggingFace model ID (e.g. ``mlx-community/Llama-3.2-1B-Instruct-4bit``).
        kv_bits: KV-cache quantization bits (default 4).
        kv_group_size: KV-cache quantization group size (default 64).
        method: an explicit :class:`KVCacheMethod`; when given, ``kv_bits``/``kv_group_size``
            must stay at their defaults.
        quantize_start: 0 = stress mode (default); ``1 ≤ N ≤ chunk_length-2`` = deployment
            mode (first N positions computed with a full-precision cache, then the stored prefix
            converts too; metrics cover the post-boundary region).
        corpus: Pre-built corpus to score. If None, the WikiText-2 test split is fetched, which
            requires network access (it fetches the corpus from the Hub). ``chunk_length`` must be
            left at its default when a corpus is supplied — the corpus already fixes its window.
            ``corpus.provenance.chunk_length`` is still checked against ``MAX_CHUNK_LENGTH``
            (the safety ceiling applies to every window, not only the auto-loaded one).
        max_chunks: Score at most this many corpus chunks (applies to both the auto-loaded and
            a caller-provided corpus).
        model_revision: HuggingFace model revision (commit SHA or tag).
        chunk_length: Tokens per chunk for the auto-loaded corpus (default 512). Must be in
            ``[2, MAX_CHUNK_LENGTH]`` — the upper bound is a hard safety ceiling, not a mere
            recommendation. ``MAX_CHUNK_LENGTH`` alone is vocabulary-blind, so a second,
            vocabulary-aware pre-flight also refuses any window whose paired fp32 logits
            would exceed a fraction of the installed wired cap.
        control: Run a third, quantizer-only forward per chunk so the report can separate
            quantizer error from quantized-attention-kernel numerics. With
            ``quantize_start > 0`` the control lane converts from the same full-precision
            prefix and scores only the post-boundary region. See
            :func:`~mlx_quant_fidelity.probes.kv.score_kv_config`'s ``control`` docs.

        allow_custom_code: Let a repo whose config.json names a ``model_file`` run its own
            Python code on load (off by default; mlx-lm executes that file), and let a tokenizer
            that ships its own code load it.
        progress: Optional callback receiving `chunk i/n` lines about every tenth chunk.
            Silent when None (the default).

    Returns:
        A :class:`~mlx_quant_fidelity.report.FidelityReport` with all metrics and provenance.

    Raises:
        UntrustedModelCodeError: If the repo ships its own model code and
            ``allow_custom_code`` is False.
        QuantizeStartError: If quantize_start is out of range for the corpus window.
        CacheNotQuantizableError: If the model's KV cache does not support quantization.
        ExactZeroError: If KLD and flip rate are exactly 0 (quantization did not engage).
        CorpusError: If chunk_length is out of range, or is set together with a caller-provided
            corpus, or a caller-provided corpus's own chunk_length is missing, is not an integer,
            exceeds MAX_CHUNK_LENGTH or is shorter than a chunk to score, or
            the corpus/max_chunks combination yields no chunks.
        LogitsBudgetError: If the window x vocabulary paired-logits estimate (plus the scored
            method's and, when ``--control`` is on, the control cache's working-set bytes)
            exceeds the installed wired-memory budget. A CorpusError subclass.
    """
    from mlx_lm import load

    if corpus is not None and chunk_length != 512:
        raise CorpusError(
            "chunk_length applies to the auto-loaded corpus; the provided corpus already "
            "fixes its own window (pass corpus without chunk_length, or omit corpus and let "
            "chunk_length build one)."
        )
    if not (2 <= chunk_length <= MAX_CHUNK_LENGTH):
        raise CorpusError(
            f"chunk_length={chunk_length} must be between 2 and MAX_CHUNK_LENGTH="
            f"{MAX_CHUNK_LENGTH} (a hard safety ceiling — larger windows hold larger paired "
            "fp32 logits per chunk and risk a kernel panic — raising it requires re-validating "
            "peak memory; see docs/measurement-principles.md)."
        )
    window = _known_length(corpus) if corpus is not None else chunk_length
    if window > MAX_CHUNK_LENGTH:
        raise CorpusError(
            f"corpus.provenance.chunk_length={window} exceeds "
            f"MAX_CHUNK_LENGTH={MAX_CHUNK_LENGTH} (a hard safety ceiling — larger windows hold "
            "larger paired fp32 logits per chunk and risk a kernel panic — raising it requires "
            "re-validating peak memory; see docs/measurement-principles.md)."
        )
    if quantize_start != 0 and not (1 <= quantize_start <= window - 2):
        raise QuantizeStartError(
            f"quantize_start={quantize_start} must be in [1, {window - 2}] "
            f"(0 = stress mode; N computes the first N of {window} positions "
            "before conversion)."
        )
    if max_chunks is not None and max_chunks < 1:
        raise CorpusError(f"max_chunks must be >= 1 (got {max_chunks}).")
    if corpus is not None and len(corpus.chunks) == 0:
        raise CorpusError("the provided corpus has no chunks; at least one is required.")
    if corpus is not None:
        _require_teacher_forced_positions(corpus.chunks)
        _require_declared_length(corpus, max_chunks)
    # Model-free method checks (bit widths, installed runtime) need no network: refuse here,
    # before the pre-load config fetch and long before the model download.
    method = _resolve_method(method, kv_bits, kv_group_size)
    check_before_load(method)
    _control_method_for(method, control)
    checked = preload_check(model_id, model_revision, allow_custom_code=allow_custom_code)
    # A TurboQuant method the layout gate refuses for this config is refused now, before the
    # weights are fetched; the post-load gate in score_kv_config stays the authority.
    _gate_layout_before_load(method, checked.config)
    caps_note = caps_warning(install_memory_caps())  # install must precede model load
    # Load exactly the commit that was checked, not a re-resolved branch head.
    # lazy=True: mlx-lm's eager load evaluates every parameter before returning, which would
    # make the "weights alone exceed" refusal in score_kv_config fire after they are resident.
    # model_resident_bytes reads nbytes metadata; the first forward materialises the weights.
    _loaded = load_checked(  # pragma: no cover
        load,
        model_id,
        allow_custom_code=allow_custom_code,
        revision=checked.load_revision(model_revision),
        lazy=True,
    )
    model, tokenizer = _loaded[0], _loaded[1]  # pragma: no cover

    if corpus is None:  # pragma: no cover
        from mlx_quant_fidelity.corpora.wikitext import load_wikitext2

        corpus = load_wikitext2(
            tokenizer, chunk_length=chunk_length, max_chunks=max_chunks, tokenizer_id=model_id
        )
        if len(corpus.chunks) == 0:
            raise CorpusError("the evaluation corpus yielded no chunks; at least one is required.")

    report = score_kv_config(
        model,
        corpus,
        model_id=model_id,
        model_revision=model_revision,
        method=method,
        quantize_start=quantize_start,
        max_chunks=max_chunks,
        control=control,
        progress=progress,
    )
    if caps_note is not None:
        report = dataclasses.replace(report, warnings=(*report.warnings, caps_note))
    return report
