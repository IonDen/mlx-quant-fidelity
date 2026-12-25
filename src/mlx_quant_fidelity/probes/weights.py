"""Teacher-forced, streaming weight-quant fidelity probe (quantized repo vs reference repo)."""

from __future__ import annotations

import importlib.metadata
import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, cast

import mlx.core as mx
from mlx.utils import tree_flatten

from mlx_quant_fidelity._memory_caps import caps_warning, device_string, install_memory_caps
from mlx_quant_fidelity.corpora.provenance import scored_provenance
from mlx_quant_fidelity.errors import (
    CorpusError,
    ExactZeroError,  # noqa: F401 — re-exported for callers
    InsufficientMemoryError,
    ModelMismatchError,
)
from mlx_quant_fidelity.policy import WEIGHT_TIERS, verdict_for
from mlx_quant_fidelity.probes._paired import (
    ProgressFn,
    _aggregate_chunks,
    _check_exact_zero,
    _reduce_pair,
    report_chunk_progress,
)
from mlx_quant_fidelity.probes._preload import load_checked, preload_check
from mlx_quant_fidelity.probes.kv import (
    MAX_CHUNK_LENGTH,
    _known_length,
    _longest_window,
    _paired_logits_bytes,
    _require_declared_length,
)
from mlx_quant_fidelity.report import (
    METHOD_NOT_RECORDED_WARNING,  # re-exported: the standing caveat lives with the renderer
    WeightFidelityReport,
)

if TYPE_CHECKING:
    from mlx.nn.layers.base import Module

    from mlx_quant_fidelity.corpora.provenance import Corpus

TOKENIZER_ASSUMPTION_WARNING = (
    "Assumes both repos share a tokenizer; only vocab_size (and bos/eos ids) were checked — "
    "a divergent token map would be measured as quant drift."
)


@dataclass(frozen=True, slots=True)
class QuantMeta:
    """Declared quantization parameters read from a model config."""

    bits: int | None
    group_size: int | None
    mode: str | None
    per_layer: bool


def _int_or_none(v: object) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _str_or_none(v: object) -> str | None:
    return v if isinstance(v, str) else None


def _quant_meta_from_native(block: dict[str, object]) -> QuantMeta:
    reserved = {"group_size", "bits", "mode"}
    per_layer = any(isinstance(v, dict) for k, v in block.items() if k not in reserved)
    return QuantMeta(
        bits=_int_or_none(block.get("bits")),
        group_size=_int_or_none(block.get("group_size")),
        mode=_str_or_none(block.get("mode")) if "mode" in block else "affine",
        per_layer=per_layer,
    )


def extract_quant_meta(config: dict[str, object]) -> QuantMeta | None:
    """Read quantization metadata across the real mlx-lm/HF config shapes, or None if not quantized.

    Checks, in order: native ``config["quantization"]`` (the post-`load` canonical form),
    HF ``config["quantization_config"]`` (legacy ``quant_method`` like awq/gptq/mxfp4),
    and the same keys nested under ``config["text_config"]`` (multimodal repos).
    """
    quant = config.get("quantization")
    if isinstance(quant, dict):
        return _quant_meta_from_native(cast("dict[str, object]", quant))
    hf = config.get("quantization_config")
    if isinstance(hf, dict):
        hf_block = cast("dict[str, object]", hf)
        return QuantMeta(
            bits=_int_or_none(hf_block.get("bits")),
            group_size=_int_or_none(hf_block.get("group_size")),
            mode=_str_or_none(hf_block.get("quant_method")),
            per_layer=False,
        )
    text = config.get("text_config")
    if isinstance(text, dict):
        return extract_quant_meta(cast("dict[str, object]", text))
    return None


Geometry = tuple[tuple[int, int, int], ...]
"""Measured quantization geometry: sorted (bits, group_size, module_count) triples."""

LeafModules = list[tuple[str, Any]]
"""mlx-lm's leaf view of a model: ``(path, module)`` for every childless module."""


def _is_module(obj: object) -> bool:
    from mlx.nn.layers.base import Module as _Module

    return isinstance(obj, _Module)


def _leaf_modules(model: Module) -> LeafModules:
    """mlx-lm's leaf view (`get_total_parameters`): every childless module, with its path."""
    return cast(
        "LeafModules",
        tree_flatten(model.leaf_modules(), is_leaf=_is_module),  # type: ignore[no-untyped-call]
    )


def _quant_bits(module: object) -> int | None:
    """The module's quantizer width: its ``bits`` when that is a Python int, else None.

    mlx's quantized layers carry plain ints. An array-valued ``bits`` is model state (nn.Module
    stores arrays as parameters), and coercing it would host-sync once per module.
    """
    return _int_or_none(getattr(module, "bits", None))


def measured_geometry(model: Module, *, leaves: LeafModules | None = None) -> tuple[Geometry, int]:
    """Read the loaded model's quantization geometry from its modules, not its config.

    Returns ``(geometry, n_full_precision)``: sorted ``(bits, group_size, module_count)`` triples
    over leaf modules exposing an int ``bits`` (mlx's quantized layers all carry ``bits`` and
    ``group_size`` — the same duck-typing mlx-lm uses; a layer without an int ``group_size`` is
    counted under group 0), and the number of leaves that expose ``to_quantized`` but carry no
    ``bits``: quantizable modules the quantizer left at full precision. Norms and RoPE have no
    ``to_quantized`` and are never counted. ``leaves`` reuses an already-walked leaf view.
    """
    counts: dict[tuple[int, int], int] = {}
    n_full_precision = 0
    for _, module in _leaf_modules(model) if leaves is None else leaves:
        bits = _quant_bits(module)
        if bits is not None:
            key = (bits, _int_or_none(getattr(module, "group_size", None)) or 0)
            counts[key] = counts.get(key, 0) + 1
        elif hasattr(module, "to_quantized"):
            n_full_precision += 1
    geometry: Geometry = tuple((b, g, n) for (b, g), n in sorted(counts.items()))
    return geometry, n_full_precision


def bits_per_weight(model: Module, *, leaves: LeafModules | None = None) -> float:
    """Effective bits per weight over the whole model, as mlx-lm defines it.

    Numerator: bytes of every array in the module tree (``mlx_lm.utils.compute_bits_per_weight``
    at 0.31.3 reduces over the whole model, so arrays on non-leaf modules and ``_``-prefixed
    buffers count). Denominator: mlx-lm's ``get_total_parameters`` rule over leaf modules — a
    quantized module contributes ``weight.size * 32 // bits`` (+ its layer bias), any other
    module its ``parameters()`` sizes. Two quirks are inherited on purpose so the number matches
    what ``mlx_lm.convert`` prints: ``_``-prefixed arrays count as bytes but not params, and a
    quantized module is recognised by duck-typed int ``bits``. ``leaves`` reuses an
    already-walked leaf view.
    """
    flat = cast("list[tuple[str, object]]", tree_flatten(model))
    total_bytes = sum(a.nbytes for _, a in flat if isinstance(a, mx.array))
    params = 0
    for _, module in _leaf_modules(model) if leaves is None else leaves:
        bits = _quant_bits(module)
        if bits is not None:
            params += int(module.weight.size) * 32 // bits
            if hasattr(module, "bias"):
                params += int(module.bias.size)
        else:
            arrays = cast("list[tuple[str, mx.array]]", tree_flatten(module.parameters()))
            params += sum(v.size for _, v in arrays)
    if params == 0:
        raise ValueError("model has no parameters; cannot compute bits per weight")
    return total_bytes * 8 / params


def _top_or_text(config: dict[str, object], key: str) -> object:
    """Read a config key from the top level, falling back to a nested text_config."""
    if key in config:
        return config[key]
    text = config.get("text_config")
    return text.get(key) if isinstance(text, dict) else None


# quant_method values mlx-lm's load_model rewrites into a native block with default bits
# (mlx_lm/utils.py, 0.31.3); only these may lack 'bits' in the raw config.json.
_REWRITTEN_ON_LOAD = frozenset({"mxfp4", "compressed-tensors", "awq", "gptq"})


def _gate_configs(
    *,
    quant_config: dict[str, object],
    reference_config: dict[str, object],
    pre_load: bool = False,
) -> tuple[QuantMeta, int | None]:
    """Validate the quant/reference pair is comparable. Returns (quant_meta, reference_bits).

    ``pre_load=True`` checks the RAW config.json pair. A quant block without 'bits' passes only
    when its ``quant_method`` is one mlx-lm's ``load_model`` rewrites into a native block with
    default bits (mxfp4, compressed-tensors, awq, gptq); the reference's bit-width check waits
    for the post-load config.

    Raises ModelMismatchError if:
    - the quant repo isn't quantized or carries no 'bits' (bits=None produces a misleading report),
    - model_type is absent from either config or differs between them,
    - vocab_size is absent from either config or differs between them.
    """
    quant_meta = extract_quant_meta(quant_config)
    if quant_meta is None:
        raise ModelMismatchError("quant repo declares no quantization — nothing to measure.")
    rewritten = pre_load and quant_meta.mode in _REWRITTEN_ON_LOAD
    if quant_meta.bits is None and not rewritten:
        raise ModelMismatchError(
            "quant repo's quantization block carries no 'bits' — cannot determine bit-width."
        )
    qt, rt = _top_or_text(quant_config, "model_type"), _top_or_text(reference_config, "model_type")
    if qt is None or rt is None or qt != rt:
        raise ModelMismatchError(f"model_type mismatch: quant={qt!r} vs reference={rt!r}.")
    qv, rv = _top_or_text(quant_config, "vocab_size"), _top_or_text(reference_config, "vocab_size")
    if qv is None or rv is None or qv != rv:
        raise ModelMismatchError(f"vocab_size mismatch: quant={qv} vs reference={rv}.")
    reference_meta = extract_quant_meta(reference_config)
    if reference_meta is not None and reference_meta.bits is None and not pre_load:
        raise ModelMismatchError(
            "reference repo declares quantization but no readable 'bits'; cannot tell whether "
            "it is full precision."
        )
    reference_bits = reference_meta.bits if reference_meta is not None else None
    return quant_meta, reference_bits


def _tokenizer_warnings(ref_tok: object, quant_tok: object) -> list[str]:
    """The standing tokenizer-assumption warning, plus a bos/eos-mismatch warning when they differ."""
    mismatches = [
        f"tokenizer {attr} differs between the repos — the comparison may be invalid."
        for attr in ("bos_token_id", "eos_token_id")
        if getattr(ref_tok, attr, None) != getattr(quant_tok, attr, None)
    ]
    return [TOKENIZER_ASSUMPTION_WARNING, *mismatches]


_PREFLIGHT_HEADROOM_BYTES = 2 * 1024**3
_DEFAULT_WINDOW = 512  # the auto-loaded WikiText-2 window (matches the kv probe's default)


_SHARD_INDEX = "model.safetensors.index.json"


def _usable_shard_index(path: Path) -> dict[str, Any] | None:
    """The snapshot's shard index when it can say which shards the model has, else None.

    None for no index, unreadable or malformed JSON, no dict ``weight_map``, a shard name that is
    not a string, or an absolute or ``..`` name: the caller goes on as it would without an index.
    """
    index_path = path / _SHARD_INDEX
    if not index_path.is_file():
        return None
    try:
        index: object = json.loads(index_path.read_text())
    except (OSError, ValueError):  # JSONDecodeError and UnicodeDecodeError are ValueErrors
        return None
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict):
        return None
    names = list(weight_map.values())  # validated before hashing: a list or dict name is no key
    if not all(_is_relative_shard_name(name) for name in names):
        return None
    return cast("dict[str, Any]", index)


_NUMBERED_SHARD = re.compile(r"model-(\d+)-of-(\d+)\.safetensors")


def _numbered_shards_missing(files: list[Path]) -> bool:
    """True when files named ``model-00001-of-00003.safetensors`` do not cover their own set."""
    parts: dict[int, set[int]] = {}
    for file in files:
        if match := _NUMBERED_SHARD.fullmatch(file.name):
            parts.setdefault(int(match[2]), set()).add(int(match[1]))
    return any(len(numbers) < total for total, numbers in parts.items())


def _is_relative_shard_name(name: object) -> bool:
    """A non-empty string naming a path inside the snapshot (not absolute, no ``..``)."""
    if not isinstance(name, str) or not name:
        return False
    parts = PurePosixPath(name)
    return not parts.is_absolute() and ".." not in parts.parts


def _index_total_size(index: dict[str, Any]) -> int | None:
    """The index's ``metadata.total_size`` (tensor bytes) when it is a positive int, else None."""
    metadata = index.get("metadata")
    total = metadata.get("total_size") if isinstance(metadata, dict) else None
    return total if isinstance(total, int) and not isinstance(total, bool) and total > 0 else None


def _resolve_weight_bytes(repo: str, revision: str | None) -> int | None:
    """Sum the repo's `model*.safetensors` bytes (local dir or already-cached snapshot), or None.

    Best-effort: returns None for an uncached HF repo (local_files_only) or any error, so a
    measurement is never aborted by a missing byte count. Mirrors mlx-lm's `model*.safetensors`
    glob (utils.py) — not all `*.safetensors`. A snapshot whose shard index lists a shard that
    is not on disk is sized from the index's ``metadata.total_size``, or None without one. With no
    usable index, shards whose own names say that others are missing give None: an interrupted
    download must not pass for a smaller model.

    Newer huggingface_hub releases refuse a cached snapshot that lacks any file of the repo, a
    README included, with an error that carries ``snapshot_path``. mlx-lm fetches only the files
    it needs, so that snapshot is sized like any other: the rules above tell missing weights
    from a missing README.
    """
    try:
        path = Path(repo)
        if not (path.exists() and path.is_dir()):
            from huggingface_hub import snapshot_download

            try:
                path = Path(snapshot_download(repo, revision=revision, local_files_only=True))
            except Exception as exc:
                # Looked up by name: older huggingface_hub releases have no such error class.
                cached = getattr(exc, "snapshot_path", None)
                if cached is None:
                    return None
                path = Path(cached)
        files = list(path.glob("model*.safetensors"))
        index = _usable_shard_index(path)
        if index is None:
            if _numbered_shards_missing(files):
                return None
        elif not all((path / name).is_file() for name in set(index["weight_map"].values())):
            return _index_total_size(index)
        total = sum(f.stat().st_size for f in files)
        return total or None
    except Exception:
        return None


def _hub_weight_bytes(repo: str, revision: str | None) -> int | None:
    """Sum the Hub repo's root `model*.safetensors` sizes from metadata (no download), or None.

    For a repo that is not cached yet, so the memory pre-flight still has sizes before any
    load. Mirrors :func:`_resolve_weight_bytes`'s glob (root `model*.safetensors` only — a
    duplicate `consolidated.safetensors` is never loaded by mlx-lm). None on any error, and for a
    local directory (its sizes come from disk; the path is never sent to the Hub).
    """
    if Path(repo).is_dir():
        return None
    try:
        from fnmatch import fnmatchcase

        from huggingface_hub import HfApi

        info = HfApi().model_info(repo, revision=revision, files_metadata=True)
        total = sum(
            int(sib.size)
            for sib in (info.siblings or [])
            if sib.size is not None
            and "/" not in sib.rfilename
            and fnmatchcase(sib.rfilename, "model*.safetensors")
        )
        return total or None
    except Exception:
        return None


PREFLIGHT_SKIPPED_WARNING = (
    "memory pre-flight skipped: model sizes unknown before load (not cached locally and the "
    "Hub metadata was unavailable), so the pair's fit on this device was not checked up front."
)


def _preflight_memory(
    *,
    quant_bytes: int | None,
    reference_bytes: int | None,
    logits_bytes: int = 0,
    vocab: int = 0,
) -> str | None:
    """Raise InsufficientMemoryError if both models + logits working set + headroom exceed the device.

    Returns a warning string when either size is unknown (the check could not run, and the
    caller must surface that); None when the check ran and passed or the device reports no
    working set. The wired cap does NOT bound two live, un-evictable models, so this byte
    check is the real guard. ``vocab`` lets a refusal name the longest window that fits.
    """
    if quant_bytes is None or reference_bytes is None:
        return PREFLIGHT_SKIPPED_WARNING
    try:
        max_ws = int(mx.device_info().get("max_recommended_working_set_size", 0))
    except Exception:
        return None
    if max_ws <= 0:
        return None
    room = max_ws - _PREFLIGHT_HEADROOM_BYTES - quant_bytes - reference_bytes
    if logits_bytes > room:
        longest = _longest_window(lambda w: _paired_logits_bytes(w, vocab) <= room) if vocab else 0
        advice = "use"
        if room < 0:
            advice = "the two models alone are too large: use"
        elif vocab and not longest:
            advice = (
                "the memory left beside the two models is too small for even the shortest window: "
                "use"
            )
        elif longest:
            advice = (
                f"the longest window that fits is {longest} tokens (from Python, pass a corpus "
                "built with that chunk_length); or use"
            )
        raise InsufficientMemoryError(
            f"reference ({reference_bytes / 1e9:.1f} GB) + quant ({quant_bytes / 1e9:.1f} GB) + "
            f"per-chunk logits working set ({logits_bytes / 1e9:.1f} GB) + headroom exceed the "
            f"device working set ({max_ws / 1e9:.1f} GB); "
            f"{advice} smaller models or a larger machine."
        )
    return None


def _score_weight_chunk(
    ref_model: object, quant_model: object, ids: mx.array
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """One teacher-forced chunk: forward BOTH models on identical tokens (no cache), reduce.

    Returns (kl, flips, ref_nll, quant_nll). The `squeeze(0)` strips the batch-of-1 axis: an mlx-lm
    model returns a single [1, L-1, vocab] array (NOT a tuple, and NOT eval_ppl's batched shape).
    """
    inp = ids[None, :-1]
    targets = ids[1:]
    ref_logits = ref_model(inp).squeeze(0).astype(mx.float32)  # type: ignore[operator]
    quant_logits = quant_model(inp).squeeze(0).astype(mx.float32)  # type: ignore[operator]
    return _reduce_pair(ref_logits, quant_logits, targets)


def measure_weight_fidelity(
    quant_model_id: str,
    reference_model_id: str,
    *,
    corpus: Corpus | None = None,
    max_chunks: int | None = None,
    quant_revision: str | None = None,
    reference_revision: str | None = None,
    allow_custom_code: bool = False,
    progress: ProgressFn | None = None,
) -> WeightFidelityReport:
    """Measure how much weight quantization costs: a quantized repo vs a reference repo.

    Both models are scored teacher-forced on identical corpus tokens (no KV cache). The drift
    bundles quantized-matmul kernel numerics (the deployed model's real cost), with no
    quantized-attention confound. Raises ModelMismatchError (incomparable pair),
    InsufficientMemoryError (pair too large for the device), ExactZeroError (identical repos),
    CorpusError (such as a chunk to score that is longer than the corpus declares, or a declared
    length that is missing or not an integer).

    Args:
        quant_model_id: Local path or HF repo id of the quantized model (no inline ``@revision``
            here — pass ``quant_revision``; the CLI splits ``repo@revision`` for you).
        reference_model_id: Local path or HF repo id of the full-precision (or lower-quant)
            reference (no inline ``@revision`` here — pass ``reference_revision``; the CLI splits
            ``repo@revision`` for you).
        corpus: Pre-built corpus to score; if None, WikiText-2 is loaded automatically.
        max_chunks: Score at most this many corpus chunks (applies to both the auto-loaded
            and a caller-provided corpus).
        quant_revision: Optional git revision for the quantized repo.
        reference_revision: Optional git revision for the reference repo.
        allow_custom_code: Let a repo whose config.json names a ``model_file`` run its own
            Python code on load (off by default; mlx-lm executes that file), and let a tokenizer
            that ships its own code load it. Checked for both.
        progress: Optional callback receiving ``chunk i/n`` lines about every tenth chunk.
            Silent when ``None`` (the default).
    """
    from mlx_lm import load

    if max_chunks is not None and max_chunks < 1:
        raise CorpusError(f"max_chunks must be >= 1 (got {max_chunks}).")
    if corpus is not None and len(corpus.chunks) == 0:
        raise CorpusError("the provided corpus has no chunks; at least one is required.")
    if corpus is not None and any(c.shape[0] < 2 for c in corpus.chunks):
        raise CorpusError(
            "every corpus chunk must have at least 2 tokens (one teacher-forced position)."
        )
    window = _DEFAULT_WINDOW
    if corpus is not None:
        window = _known_length(corpus)
        _require_declared_length(corpus, max_chunks)
    reference_checked = preload_check(
        reference_model_id, reference_revision, allow_custom_code=allow_custom_code
    )
    quant_checked = preload_check(
        quant_model_id, quant_revision, allow_custom_code=allow_custom_code
    )
    reference_config = reference_checked.config
    quant_config_pre = quant_checked.config
    # Comparability gate on the raw configs BEFORE any load: model_type, vocab_size and that a
    # quantization block exists. The bit-width checks are post-load only (load_model rewrites
    # legacy quantization_config blocks); the post-load gate below is the authoritative re-check.
    _gate_configs(quant_config=quant_config_pre, reference_config=reference_config, pre_load=True)

    if window > MAX_CHUNK_LENGTH:
        raise CorpusError(
            f"corpus.provenance.chunk_length={window} exceeds MAX_CHUNK_LENGTH="
            f"{MAX_CHUNK_LENGTH} (a hard safety ceiling — larger windows hold larger paired "
            "fp32 logits per chunk and risk a kernel panic; see docs/measurement-principles.md)."
        )

    reference_bytes = _resolve_weight_bytes(reference_model_id, reference_revision) or (
        _hub_weight_bytes(reference_model_id, reference_revision)
    )
    quant_bytes = _resolve_weight_bytes(quant_model_id, quant_revision) or (
        _hub_weight_bytes(quant_model_id, quant_revision)
    )
    vocab = _top_or_text(reference_config, "vocab_size")
    logits_bytes = _paired_logits_bytes(window, vocab) if isinstance(vocab, int) else 0
    pre_warning = _preflight_memory(
        quant_bytes=quant_bytes,
        reference_bytes=reference_bytes,
        logits_bytes=logits_bytes,
        vocab=vocab if isinstance(vocab, int) else 0,
    )
    caps_note = caps_warning(install_memory_caps())  # install before any model load

    ref_model, tokenizer, reference_config = load_checked(
        load,
        reference_model_id,
        allow_custom_code=allow_custom_code,
        revision=reference_checked.load_revision(reference_revision),
        return_config=True,
    )
    quant_model, quant_tok, quant_config = load_checked(
        load,
        quant_model_id,
        allow_custom_code=allow_custom_code,
        revision=quant_checked.load_revision(quant_revision),
        return_config=True,
    )
    quant_meta, reference_bits = _gate_configs(
        quant_config=quant_config, reference_config=reference_config
    )
    quant_leaves = _leaf_modules(cast("Module", quant_model))
    geometry, n_full_precision = measured_geometry(cast("Module", quant_model), leaves=quant_leaves)
    bpw = bits_per_weight(cast("Module", quant_model), leaves=quant_leaves)
    precision = "mixed" if len({b for b, _, _ in geometry}) > 1 else "uniform"
    warnings = [*_tokenizer_warnings(tokenizer, quant_tok), METHOD_NOT_RECORDED_WARNING]
    if reference_bits is not None:
        warnings.append(
            f"reference is itself {reference_bits}-bit, not full precision; drift is relative to it."
        )
    if pre_warning is not None:
        warnings.append(pre_warning)
    if not isinstance(vocab, int):
        warnings.append(
            "vocab_size is not derivable from config.json; the per-chunk logits were not "
            "counted in the memory pre-flight."
        )
    if caps_note is not None:
        warnings.append(caps_note)
    # re-resolve now that snapshots are cached, for the report (pre-flight may have seen None)
    quant_bytes = quant_bytes or _resolve_weight_bytes(quant_model_id, quant_revision)
    reference_bytes = reference_bytes or _resolve_weight_bytes(
        reference_model_id, reference_revision
    )

    if corpus is None:  # pragma: no cover - real-corpus/network path, covered by --run-slow
        from mlx_quant_fidelity.corpora.wikitext import load_wikitext2

        corpus = load_wikitext2(tokenizer, max_chunks=max_chunks, tokenizer_id=reference_model_id)
        if len(corpus.chunks) == 0:
            raise CorpusError("the evaluation corpus yielded no chunks; at least one is required.")

    # Cap the scored chunks — applies to both an auto-loaded and a caller-provided corpus.
    chunks = corpus.chunks[:max_chunks] if max_chunks is not None else corpus.chunks
    kls: list[mx.array] = []
    flips: list[mx.array] = []
    ref_nlls: list[mx.array] = []
    quant_nlls: list[mx.array] = []
    for chunk_index, ids in enumerate(chunks, start=1):
        report_chunk_progress(progress, chunk_index, len(chunks))
        kl, flip, ref_nll, quant_nll = _score_weight_chunk(ref_model, quant_model, ids)
        mx.eval(kl, flip, ref_nll, quant_nll)
        kls.append(kl)
        flips.append(flip)
        ref_nlls.append(ref_nll)
        quant_nlls.append(quant_nll)
        mx.clear_cache()

    agg = _aggregate_chunks(kls, flips, ref_nlls, quant_nlls)
    _check_exact_zero(
        kl_mean=agg.kl.mean,
        flip_rate=agg.flip_rate,
        context=(
            "identical distributions — the two repos are numerically identical "
            "(reference == quant, or the same artifact twice); nothing to measure"
        ),
    )
    return WeightFidelityReport(
        quant_model_id=quant_model_id,
        quant_revision=quant_revision,
        reference_model_id=reference_model_id,
        reference_revision=reference_revision,
        quant_bits=quant_meta.bits,
        quant_group_size=quant_meta.group_size,
        quant_mode=quant_meta.mode,
        per_layer=quant_meta.per_layer,
        reference_bits=reference_bits,
        kl=agg.kl,
        flip_rate=agg.flip_rate,
        perplexity_ref=agg.perplexity_ref,
        perplexity_quant=agg.perplexity_quant,
        perplexity_delta=agg.perplexity_quant - agg.perplexity_ref,
        n_positions=agg.n_positions,
        n_chunks=len(chunks),
        corpus=scored_provenance(corpus, len(chunks)),
        mlx_version=importlib.metadata.version("mlx"),
        mlx_lm_version=importlib.metadata.version("mlx-lm"),
        peak_memory_bytes=int(mx.get_peak_memory()),
        quant_model_bytes=quant_bytes,
        reference_model_bytes=reference_bytes,
        verdict=verdict_for(agg.kl.mean, agg.kl.p99, agg.flip_rate, thresholds=WEIGHT_TIERS),
        warnings=tuple(warnings),
        device=device_string(),
        quant_geometry=geometry,
        quant_n_full_precision=n_full_precision,
        quant_bits_per_weight=bpw,
        quant_precision=precision,
    )
