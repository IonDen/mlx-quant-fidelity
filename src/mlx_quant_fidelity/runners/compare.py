"""Compare orchestration: aggregate per-target results into a memory-normalized ranking."""

import dataclasses as _dc
import importlib.metadata
import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

import mlx.core as mx

from mlx_quant_fidelity._memory_caps import caps_warning, install_memory_caps
from mlx_quant_fidelity.costs import KVLayout, kv_bytes_per_token, kv_layout, v_dim_kwarg
from mlx_quant_fidelity.errors import (
    CacheNotQuantizableError,
    CompareConfigError,
    LogitsBudgetError,
    QuantFidelityError,
    QuantizeStartError,
    ReportSchemaError,
)
from mlx_quant_fidelity.policy import VALID_VERDICTS, qualifies, verdict_for
from mlx_quant_fidelity.probes._paired import ProgressFn
from mlx_quant_fidelity.probes._preload import load_checked, preload_check
from mlx_quant_fidelity.probes.kv import (
    MAX_CHUNK_LENGTH,
    _gate_layout_before_load,
    _kv_head_dim,
    _kv_heads,
    _kv_layout,
    _loaded_args,
    score_kv_config,
)
from mlx_quant_fidelity.probes.kv_methods import (
    _STOCK_BITS,
    ControlLaneMethod,
    KVCacheMethod,
    StockKVMethod,
    check_before_load,
    packed_width_mismatch,
)
from mlx_quant_fidelity.ranking import RankPoint, budget_pick, dominated_by, pareto_frontier
from mlx_quant_fidelity.report import (
    ComparisonReport,
    ComparisonTargetResult,
    FidelityReport,
    WeightFidelityReport,
    fidelity_report_from_dict,
    weight_report_from_dict,
)
from mlx_quant_fidelity.runners._identity import (
    KV_PARTIAL_SCHEMA_VERSION,
    RANKED_FOOTING,
    WEIGHT_PARTIAL_SCHEMA_VERSION,
    kv_run_identity,
    weight_run_identity,
    write_json_atomic,
)

if TYPE_CHECKING:
    from mlx_quant_fidelity.corpora.provenance import CorpusProvenance

_asdict = _dc.asdict

# Schema constants and identity builders live in runners/_identity.py (pure, shared with the
# worker); re-exported here because tests and callers read them from this module.
_KV_PARTIAL_SCHEMA_VERSION = KV_PARTIAL_SCHEMA_VERSION
_WEIGHT_PARTIAL_SCHEMA_VERSION = WEIGHT_PARTIAL_SCHEMA_VERSION
_RANKED_FOOTING = RANKED_FOOTING


def _identity_provenance(method: KVCacheMethod) -> dict[str, str]:
    """Provenance for the resume identity; a method whose package is absent still gets an identity."""
    try:
        return dict(method.provenance())
    except QuantFidelityError:
        return {"unavailable": "true"}


def _ranked_kl_and_verdict(report: FidelityReport) -> tuple[float, str]:
    """The quantizer-only (ranked) KL mean + verdict `compare kv` ranks a report on.

    A report carrying a control lane (currently only stock, which ran the dequantize-on-fetch
    control alongside its bundled quantized-attention path) ranks on the CONTROL numbers — the
    quantizer-only measurement — not its own bundled `kl`/`verdict`. A report with no control
    lane is already quantizer-only by construction (nothing to bundle in the first place), so
    its own `kl`/`verdict` are the ranked values.
    """
    if report.control_kl is not None:
        flip = report.control_flip_rate if report.control_flip_rate is not None else 0.0
        return report.control_kl.mean, verdict_for(
            report.control_kl.mean, report.control_kl.p99, flip
        )
    return report.kl.mean, report.verdict


def _budget_label(max_kld: float | None, min_tier: str | None) -> str | None:
    parts = []
    if max_kld is not None:
        parts.append(f"--max-kld {max_kld}")
    if min_tier is not None:
        parts.append(f"--min-tier {min_tier}")
    return " ".join(parts) if parts else None


def assemble_comparison_report(
    results: "list[ComparisonTargetResult]",
    *,
    mode: str,
    reference: str | None,
    model: str | None,
    corpus: "CorpusProvenance | None",
    quantize_start: int | None,
    quantize_mode: str | None,
    max_kld: float | None,
    min_tier: str | None,
    mlx_version: str,
    mlx_lm_version: str,
) -> ComparisonReport:
    """Build a ComparisonReport: compute the Pareto frontier, dominated map, and budget pick.

    Only rankable results (status 'ok' with a `point`) enter the Pareto math; unrankable and
    failed results travel through unchanged, excluded from the frontier (spec audit #3/#5).
    """
    points: list[RankPoint] = [r.point for r in results if r.point is not None]
    frontier = pareto_frontier(points)
    dominated = dominated_by(points)
    qualifying = {
        r.label
        for r in results
        if r.report is not None
        and r.point is not None
        and qualifies(
            kl_mean=r.ranked_kl if r.ranked_kl is not None else r.report.kl.mean,
            verdict=r.ranked_verdict if r.ranked_verdict is not None else r.report.verdict,
            max_kld=max_kld,
            min_tier=min_tier,
        )
    }
    budget = _budget_label(max_kld, min_tier)
    pick = budget_pick(points, qualifying=qualifying) if budget is not None else None
    if mode == "kv":
        for r in results:
            if r.status == "ok" and r.report is not None:
                probe_mode = r.report.quantize_mode  # type: ignore[union-attr]
                assert probe_mode == quantize_mode, (
                    f"probe mode {probe_mode!r} disagrees with requested {quantize_mode!r}"
                )
    return ComparisonReport(
        mode=mode,
        reference=reference,
        model=model,
        corpus=corpus,
        quantize_start=quantize_start,
        quantize_mode=quantize_mode,
        budget=budget,
        results=tuple(results),
        frontier=tuple(frontier),
        dominated=tuple(sorted(dominated.items())),
        budget_pick=pick,
        mlx_version=mlx_version,
        mlx_lm_version=mlx_lm_version,
    )


def _label_for_repo(repo: str) -> str:
    """The full repo id is the label — unique per distinct repo, unambiguous in the report."""
    return repo


def _partial_filename(repo: str) -> str:
    """Filesystem-safe partial JSON filename: '/' → '_', stays within artifacts_dir."""
    return repo.replace("/", "_") + ".json"


def split_target(target: str) -> tuple[str, str | None]:
    """Split `repo[@revision]`. An existing local path is never split (paths may contain `@`).

    Splits at the first `@`; the revision must be non-empty and free of whitespace and NUL
    (`/` is allowed — `refs/pr/3` is a valid Hub revision). Raises CompareConfigError otherwise.

    A target the filesystem refuses to stat at all (a first component over 255 bytes raises
    ENAMETOOLONG rather than returning False) is not a local path — treat it as a repo id and
    let the repo-id rules refuse it, rather than letting a raw OSError escape as an internal
    error.
    """
    if "@" not in target:
        return target, None
    try:
        is_local_path = Path(target).exists()
    except OSError:
        is_local_path = False
    if is_local_path:
        return target, None
    repo, _, revision = target.partition("@")
    if not repo or not revision or "\x00" in revision or any(c.isspace() for c in revision):
        raise CompareConfigError(
            f"malformed target {target!r}: expected repo[@revision] with a non-empty, "
            "whitespace-free revision"
        )
    return repo, revision


def _validate_compare_weights_args(
    quant_model_ids: list[str], max_chunks: int | None = None
) -> None:
    """Validate weight-compare arguments. Raise CompareConfigError on bad input."""
    if max_chunks is not None and max_chunks < 1:
        raise CompareConfigError(f"max_chunks must be >= 1 (got {max_chunks}).")
    if len(quant_model_ids) < 2:
        raise CompareConfigError(
            "compare needs at least 2 quant targets; use the `weights` probe for one."
        )
    labels = [_label_for_repo(r) for r in quant_model_ids]
    if len(set(labels)) != len(labels):
        duplicates = [lbl for lbl in labels if labels.count(lbl) > 1]
        raise CompareConfigError(
            f"duplicate quant_model_ids produce the same label: {set(duplicates)} (two revisions "
            "of the same repo cannot be compared in one run — the label and the partial filename "
            "are the repo id)"
        )
    for repo in quant_model_ids:
        if "\x00" in repo:
            raise CompareConfigError(f"repo id contains a NUL byte: {repo!r}")
        if len(_partial_filename(repo).encode()) > 255:
            raise CompareConfigError(
                f"repo id {repo!r} produces a partial filename exceeding 255 bytes"
            )
    filenames = [_partial_filename(r) for r in quant_model_ids]
    seen: dict[str, str] = {}
    for repo, fname in zip(quant_model_ids, filenames, strict=True):
        if fname in seen:
            raise CompareConfigError(
                f"partial-filename collision: {repo!r} and {seen[fname]!r} both map to {fname!r}"
            )
        seen[fname] = repo


# Largest accepted worker timeout: macOS subprocess.run(timeout=...) overflows above ~2,147,483 s.
MAX_WORKER_TIMEOUT_S = 2_000_000.0


def _run_weight_target(
    quant: str,
    reference: str,
    partial_path: Path,
    max_chunks: int | None,
    *,
    quant_revision: str | None = None,
    reference_revision: str | None = None,
    allow_custom_code: bool = False,
    timeout_s: float | None = None,
) -> dict[str, object]:
    """Spawn the weight worker for one target and return its parsed JSON envelope.

    If the worker exits non-zero or writes no parseable envelope, returns a failed envelope
    so the orchestrator can isolate the failure rather than aborting the whole compare run.
    ``quant_revision``/``reference_revision`` are appended to the worker cmd only when set,
    mirroring ``max_chunks``.
    """
    cmd = [
        sys.executable,
        # -P: do not prepend the cwd to sys.path, so a `*.py` in the cwd (a downloaded model
        # folder, say) cannot shadow a stdlib module inside the worker.
        "-P",
        "-m",
        "mlx_quant_fidelity.runners._worker",
        # `--flag=value` binds a value that starts with '-' to its flag instead of letting the
        # worker's argparse read it as an option.
        f"--quant={quant}",
        f"--reference={reference}",
        f"--out={partial_path}",
    ]
    if max_chunks is not None:
        cmd += ["--max-chunks", str(max_chunks)]
    if quant_revision is not None:
        cmd += [f"--quant-revision={quant_revision}"]
    if reference_revision is not None:
        cmd += [f"--reference-revision={reference_revision}"]
    if allow_custom_code:
        cmd += ["--allow-custom-code"]
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=timeout_s)
        stderr_hint = result.stderr.strip()
    except subprocess.TimeoutExpired:
        return {
            "status": "failed",
            "error_type": "WorkerTimeout",
            "message": (
                f"worker exceeded {timeout_s or 0:.0f}s; raise --worker-timeout (0 disables) "
                "for long full-corpus runs"
            ),
        }
    except subprocess.CalledProcessError as exc:
        stderr_hint = (exc.stderr or "").strip()
        return {
            "status": "failed",
            "error_type": "WorkerError",
            "message": stderr_hint or f"worker exited with code {exc.returncode}",
        }
    raw = ""
    try:
        raw = partial_path.read_text()
        return json.loads(raw)  # type: ignore[no-any-return]
    except (json.JSONDecodeError, OSError):
        return {
            "status": "failed",
            "error_type": "WorkerError",
            "message": stderr_hint
            or (
                f"worker wrote unreadable partial: {raw[:200]!r}"
                if raw
                else "worker wrote no partial"
            ),
        }


_R = TypeVar("_R", FidelityReport, WeightFidelityReport)


def _validated_report(
    label: str,
    env: dict[str, object],
    from_dict: Callable[[dict[str, object]], _R],
) -> tuple[_R, None] | tuple[None, ComparisonTargetResult]:
    """Shared front half of both envelope converters.

    Returns ``(report, None)`` when the envelope carries a valid report body, else
    ``(None, row)`` with the failed row to emit (a stored failure, or a CorruptPartial).
    ``env`` is unvalidated ``json.loads`` output at the caller; the annotation is a lie mypy
    believes but the runtime value may not honor, so a non-dict top level is defended against.
    """
    if not isinstance(env, dict):
        return None, ComparisonTargetResult.failed(
            label, "CorruptPartial", f"partial for {label!r} is not a JSON object"
        )
    if env.get("status") == "failed":
        # absent keys yield None, not the string "None"
        return None, ComparisonTargetResult.failed(
            label,
            env.get("error_type") or None,  # type: ignore[arg-type]
            env.get("message") or None,  # type: ignore[arg-type]
        )
    report_body = env.get("report")
    if not isinstance(report_body, dict):
        return None, ComparisonTargetResult.failed(
            label, "CorruptPartial", f"partial for {label!r} has no report body"
        )
    try:
        report = from_dict(report_body)
    except ReportSchemaError as exc:
        return None, ComparisonTargetResult.failed(label, "CorruptPartial", str(exc))
    if report.verdict not in VALID_VERDICTS:
        return None, ComparisonTargetResult.failed(
            label,
            "CorruptPartial",
            f"partial for {label!r} has an invalid verdict {report.verdict!r}",
        )
    return report, None


def _envelope_to_result(label: str, env: dict[str, object]) -> ComparisonTargetResult:
    report, row = _validated_report(label, env, weight_report_from_dict)
    if report is None:
        assert row is not None
        return row
    cost = report.quant_model_bytes
    if cost is None:
        return ComparisonTargetResult(label, "ok", report, None, "cost unavailable", None, None)
    return ComparisonTargetResult(
        label, "ok", report, RankPoint(label, report.kl.mean, cost), None, None, None
    )


def compare_weight_fidelity(
    quant_model_ids: list[str],
    reference_model_id: str,
    *,
    max_chunks: int | None = None,
    max_kld: float | None = None,
    min_tier: str | None = None,
    artifacts_dir: Path | None = None,
    quant_revision: str | None = None,
    reference_revision: str | None = None,
    allow_custom_code: bool = False,
    worker_timeout_s: float | None = 21600.0,
    progress: ProgressFn | None = None,
) -> ComparisonReport:
    """Rank N weight-quant repos vs one reference on quality-per-byte.

    Subprocess-per-target (each loads reference + quant); resumes by skipping targets whose
    partial JSON already exists. Mismatched/unrankable targets are isolated, not aborted.

    Args:
        quant_model_ids: HuggingFace repo ids (or local paths) of the quantized targets; each
            may be `repo@revision`. An inline revision wins over `quant_revision`.
        reference_model_id: Repo id (or local path) of the shared full-precision reference; may
            be `repo@revision` — an inline revision wins over `reference_revision`.
        max_chunks: Score at most this many corpus chunks per target.
        max_kld: Optional KLD budget for the recommended pick.
        min_tier: Optional minimum tier for the recommended pick.
        artifacts_dir: Directory for partial JSON files (default: _artifacts/compare/weight).
        quant_revision: Optional git revision applied to every quant target's fetch, unless
            overridden by an inline `@revision` on that target.
        reference_revision: Optional git revision for the one shared reference repo, unless
            overridden by an inline `@revision` on `reference_model_id`.
        allow_custom_code: Let a repo whose config.json names a `model_file` run its own
            Python code on load (off by default; mlx-lm executes that file).
        worker_timeout_s: Wall-clock limit per target's worker subprocess (default 6 hours);
            a target that exceeds it becomes a failed row. ``None`` disables the limit.
        progress: Optional callback receiving ``[i/n] <label>`` as each target starts
            (silent when ``None``, the default).

    Raises:
        CompareConfigError: If fewer than 2 targets, duplicate ids, malformed repo ids, or
            filename collisions. Subclasses ValueError for backward compatibility.
        ModelNotAccessibleError: If the shared reference's config.json cannot be read (checked
            once before any worker starts, even when every target would resume).
        UntrustedModelCodeError: If the reference names its own model code and
            ``allow_custom_code`` is False.
    """
    if worker_timeout_s is not None and worker_timeout_s > MAX_WORKER_TIMEOUT_S:
        raise CompareConfigError(
            f"worker_timeout_s={worker_timeout_s:g} exceeds {MAX_WORKER_TIMEOUT_S:,.0f} s "
            "(subprocess timeouts overflow above that on macOS); use None to disable the limit."
        )
    targets = [split_target(t) for t in quant_model_ids]
    _validate_compare_weights_args([repo for repo, _ in targets], max_chunks)
    reference_model_id, reference_inline = split_target(reference_model_id)
    if reference_inline is not None:
        reference_revision = reference_inline
    # The shared reference is read once, up front (config fetch only, no MLX): an unreadable or
    # custom-code reference is one user error (exit 2), not N identical failed rows. Targets
    # stay isolated per row.
    preload_check(reference_model_id, reference_revision, allow_custom_code=allow_custom_code)
    out_dir = artifacts_dir or Path("_artifacts/compare/weight")
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[ComparisonTargetResult] = []
    corpus = None
    for target_index, (repo, inline_revision) in enumerate(targets, start=1):
        target_revision = inline_revision if inline_revision is not None else quant_revision
        label = _label_for_repo(repo)
        partial = out_dir / _partial_filename(repo)
        # fix 1: treat a corrupt/truncated partial as absent — fall through and re-run
        env: dict[str, object] | None = None
        if partial.exists():
            try:
                env = json.loads(partial.read_text())
            except (json.JSONDecodeError, OSError):
                env = None
            if not isinstance(env, dict):
                env = None  # valid JSON but not an object — treat as absent, recompute
        # A failed partial is never resumed, even with a matching identity: the failure may be
        # transient (a network error), so the target is retried on every run.
        if env is not None and env.get("status") != "ok":
            env = None
        # Full run-identity guard: recompute if the partial is absent, has a non-ok status,
        # or its stored run_identity doesn't match the current call's full identity.
        if env is not None:
            expected_identity = weight_run_identity(
                quant=repo,
                reference=reference_model_id,
                max_chunks=max_chunks,
                quant_revision=target_revision,
                reference_revision=reference_revision,
                allow_custom_code=allow_custom_code,
            )
            if env.get("run_identity") != expected_identity:
                env = None
        if progress is not None:
            progress(
                f"[{target_index}/{len(targets)}] {label}" + ("" if env is None else " (cached)")
            )
        if env is None:
            extra: dict[str, Any] = {}
            if allow_custom_code:
                extra["allow_custom_code"] = True
            if worker_timeout_s is not None:
                extra["timeout_s"] = worker_timeout_s
            env = _run_weight_target(
                repo,
                reference=reference_model_id,
                partial_path=partial,
                max_chunks=max_chunks,
                quant_revision=target_revision,
                reference_revision=reference_revision,
                **extra,
            )
        result = _envelope_to_result(label, env)
        # fix 4: corpus from the FIRST successful result (don't overwrite once set)
        if corpus is None and result.report is not None:
            corpus = result.report.corpus
        results.append(result)
    return assemble_comparison_report(
        results,
        mode="weight",
        reference=reference_model_id,
        model=None,
        corpus=corpus,
        quantize_start=None,
        quantize_mode=None,
        max_kld=max_kld,
        min_tier=min_tier,
        mlx_version=importlib.metadata.version("mlx"),
        mlx_lm_version=importlib.metadata.version("mlx-lm"),
    )


# ── KV compare: one model load, loop configs in-process ───────────────────────


def _kv_config_label(bits: int, group_size: int) -> str:
    """Stock label for the (tuple-typed) sweep helpers — the sweep is stock-only by design."""
    return StockKVMethod(bits=bits, group_size=group_size).label


def _as_method(config: tuple[int, int] | KVCacheMethod) -> KVCacheMethod:
    """Element-wise normalization: a (bits, group_size) tuple is the stock method."""
    if isinstance(config, tuple):
        bits, gs = config
        return StockKVMethod(bits=bits, group_size=gs)
    return config


_SWEEP_BITS: tuple[int, ...] = _STOCK_BITS
_SWEEP_GROUP_SIZES: tuple[int, ...] = (32, 64, 128)


def generate_sweep_configs(
    head_dim: int, *, v_dim: int | None = None
) -> tuple[list[tuple[int, int]], list[tuple[str, str]]]:
    """Auto-generate the (bits, group_size) grid for ``compare kv --sweep``.

    Group sizes are drawn from ``(32, 64, 128)``, filtered to those dividing ``head_dim``;
    bits are ``(2, 3, 4, 6, 8)``. A combination where :func:`packed_width_mismatch` is True
    (the upstream mlx-lm ``QuantizedKVCache`` pre-allocation bug — see ``probes/kv.py``) is
    routed to ``skipped`` with a reason instead of the grid, so a sweep never emits a failed
    row for a known-broken width.

    ``head_dim`` is the key width and ``v_dim`` the value width; when they differ, a group size
    must divide both and a bit width must pack cleanly at both. ``v_dim=None`` means V = K.

    Raises:
        CompareConfigError: If no group size in ``(32, 64, 128)`` divides ``head_dim`` (and
            ``v_dim``, when given).
    """
    if v_dim is None or v_dim == head_dim:
        widths = [(head_dim, "head_dim")]
    else:
        widths = [(head_dim, "key width"), (v_dim, "value width")]
    group_sizes = [gs for gs in _SWEEP_GROUP_SIZES if all(w % gs == 0 for w, _ in widths)]
    if not group_sizes:
        described = " and ".join(f"{name}={w}" for w, name in widths)
        raise CompareConfigError(
            f"{described} is not divisible by any of {list(_SWEEP_GROUP_SIZES)}; "
            "pass --configs explicitly with a group size that divides the model's KV head_dim."
        )
    grid: list[tuple[int, int]] = []
    skipped: list[tuple[str, str]] = []
    for bits in _SWEEP_BITS:
        broken = next(((w, name) for w, name in widths if packed_width_mismatch(w, bits)), None)
        for gs in group_sizes:
            label = _kv_config_label(bits, gs)
            if broken is not None:
                width, width_name = broken
                skipped.append(
                    (
                        label,
                        f"bits={bits} at {width_name}={width} hits an upstream mlx-lm "
                        "QuantizedKVCache packed-width bug (pre-allocation width disagrees "
                        "with mx.quantize's packed width); excluded from the sweep.",
                    )
                )
                continue
            grid.append((bits, gs))
    return grid, skipped


def _config_field_reader(config: dict[str, object]) -> Callable[[str], int | None]:
    """A positive-int field reader over a raw ``config.json`` dict, ``text_config`` as fallback.

    Each field is read top-level first, ``text_config`` only when the top level lacks a positive
    integer for it, so a top-level value wins over a nested one. Non-positive counts as missing.
    """
    nested = config.get("text_config")
    nested_cfg = nested if isinstance(nested, dict) else {}

    def _int_or_none(v: object) -> int | None:
        return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else None

    def _get(key: str) -> int | None:
        top = _int_or_none(config.get(key))
        return top if top is not None else _int_or_none(nested_cfg.get(key))

    return _get


def _config_kv_layout(config: dict[str, object]) -> KVLayout:
    """The cached K and V widths a ``config.json`` states, keyed on its top-level model_type."""
    return kv_layout(config.get("model_type"), _config_field_reader(config))


def config_kv_layout_modelled(config: dict[str, object]) -> bool:
    """False when ``config.json`` carries MLA fields whose cached widths this tool cannot state."""
    return _config_kv_layout(config).modelled


def kv_geometry_from_config(
    config: dict[str, object],
) -> tuple[int | None, int | None, int | None]:
    """Derive ``(n_layers, n_kv_heads, head_dim)`` from a raw HuggingFace ``config.json`` dict.

    Honors ``text_config`` nesting (multimodal configs carry the language-model geometry
    there). Each field is read top-level first, ``text_config`` only when the top level lacks a
    positive integer for it, so a top-level value wins over a nested one. ``head_dim`` falls back to ``hidden_size // num_attention_heads`` when absent;
    ``num_key_value_heads`` falls back to ``num_attention_heads`` (dense attention), and an
    expanded MLA cache is counted at ``num_attention_heads`` whenever that is known. A field
    that can't be resolved to an int comes back ``None`` rather than raising — the caller
    decides what's fatal.

    ``head_dim`` is the cached key width: on an expanded MLA cache (see
    :func:`~mlx_quant_fidelity.costs.kv_layout`) it is ``qk_nope_head_dim + qk_rope_head_dim``,
    and on a layout whose widths the config cannot state it is ``None``. The value width comes
    from :func:`kv_v_dim_from_config`.
    """
    _get = _config_field_reader(config)
    n_layers = _get("num_hidden_layers")
    n_heads = _get("num_attention_heads")
    layout = _config_kv_layout(config)
    n_kv_heads = layout.n_heads
    if n_kv_heads is None:
        n_kv_heads = _get("num_key_value_heads")
    if n_kv_heads is None:
        n_kv_heads = n_heads
    if not layout.modelled:
        return n_layers, n_kv_heads, None
    if layout.k_dim is not None:
        return n_layers, n_kv_heads, layout.k_dim
    head_dim = _get("head_dim")
    if head_dim is None:
        hidden_size = _get("hidden_size")
        if hidden_size is not None and n_heads:
            head_dim = hidden_size // n_heads
    return n_layers, n_kv_heads, head_dim


def kv_v_dim_from_config(config: dict[str, object]) -> int | None:
    """The cached value width a ``config.json`` states, or ``None`` when V = K or it is unknown.

    Pass it as ``v_dim`` next to :func:`kv_geometry_from_config`'s ``head_dim``.
    """
    return _config_kv_layout(config).v_dim


def filter_configs_by_kv_budget(
    configs: list[tuple[int, int]],
    *,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    max_kv_bytes_per_token: int,
    v_dim: int | None = None,
) -> tuple[list[tuple[int, int]], list[tuple[str, str]]]:
    """Partition ``configs`` into ``(kept, skipped)`` by a KV-byte-per-token budget.

    Costed via :func:`~mlx_quant_fidelity.costs.kv_bytes_per_token` — the same denominator
    ``compare kv`` ranks on. ``head_dim`` is the key width and ``v_dim`` the value width;
    ``v_dim=None`` means V = K.
    """
    kept: list[tuple[int, int]] = []
    skipped: list[tuple[str, str]] = []
    for bits, gs in configs:
        cost = kv_bytes_per_token(
            n_layers=n_layers,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            bits=bits,
            group_size=gs,
            v_dim=v_dim,
        )
        label = _kv_config_label(bits, gs)
        if cost > max_kv_bytes_per_token:
            skipped.append(
                (
                    label,
                    f"{cost} B/token exceeds the --max-kv-bytes-per-token budget of "
                    f"{max_kv_bytes_per_token}",
                )
            )
        else:
            kept.append((bits, gs))
    return kept, skipped


def _validate_compare_kv_args(
    configs: list[KVCacheMethod],
    *,
    quantize_start: int,
    max_chunks: int | None,
    chunk_length: int,
) -> None:
    """Validate KV-compare arguments. Raise CompareConfigError on bad input.

    Also accepts (bits, group_size) tuples (the pre-0.6.0 call shape) even though the
    declared type is `KVCacheMethod` — each entry is normalized via `_as_method` before the
    label/filename checks, so a direct tuple-only call still validates correctly.
    """
    methods = [_as_method(c) for c in configs]
    if len(methods) < 2:
        raise CompareConfigError("compare needs at least 2 KV configs; use the `kv` probe for one.")
    if not (2 <= chunk_length <= MAX_CHUNK_LENGTH):
        raise CompareConfigError(
            f"chunk_length={chunk_length} must be between 2 and MAX_CHUNK_LENGTH="
            f"{MAX_CHUNK_LENGTH} (a hard safety ceiling on the per-chunk paired fp32 logits)."
        )
    if quantize_start != 0 and not (1 <= quantize_start <= chunk_length - 2):
        raise QuantizeStartError(
            f"quantize_start={quantize_start} must be 0 (stress) or in "
            f"[1, {chunk_length - 2}] (deployment)."
        )
    if max_chunks is not None and max_chunks < 1:
        raise CompareConfigError(f"max_chunks must be >= 1 (got {max_chunks}).")
    labels = [m.label for m in methods]
    if len(set(labels)) != len(labels):
        duplicates = {lbl for lbl in labels if labels.count(lbl) > 1}
        raise CompareConfigError(f"duplicate configs produce the same label: {duplicates}")
    seen: dict[str, str] = {}
    for m in methods:
        fname = _kv_partial_filename(m)
        if "\x00" in fname or "/" in fname or "\\" in fname or ".." in fname:
            raise CompareConfigError(f"config label {m.label!r} contains a path separator or NUL")
        if len(fname.encode()) > 255:
            raise CompareConfigError(f"config label {m.label!r} produces a filename over 255 bytes")
        if fname in seen:
            raise CompareConfigError(
                f"partial-filename collision: {m.label!r} and {seen[fname]!r} both map to {fname!r}"
            )
        seen[fname] = m.label


def _kv_partial_filename(method: KVCacheMethod) -> str:
    """Filesystem-safe partial JSON filename: the label with ':' -> '_' (e.g. '4_64.json')."""
    return f"{method.label.replace(':', '_')}.json"


def _load_model(  # pragma: no cover
    model_id: str, revision: str | None, *, allow_custom_code: bool = False
) -> tuple[object, object]:
    """Load model weights from a HuggingFace repo. Returns (model, tokenizer).

    Both objects come from the same revision-pinned load call so the corpus tokenizer
    is guaranteed to match the loaded model weights. A tokenizer that ships its own code is
    refused (UntrustedModelCodeError) unless ``allow_custom_code``.
    """
    from mlx_lm import load

    # lazy=True so the resident-size gate sees the weights before they are materialised.
    loaded = load_checked(
        load, model_id, allow_custom_code=allow_custom_code, revision=revision, lazy=True
    )
    return loaded[0], loaded[1]


def _load_corpus_for_kv(
    tokenizer: object, model_id: str, max_chunks: int | None, *, chunk_length: int
) -> object:  # pragma: no cover
    """Build the WikiText-2 corpus for a KV-compare run.

    Takes the tokenizer directly from the caller (already loaded at the correct revision)
    rather than re-fetching it, so a revision-pinned run always uses the matching tokenizer.
    """
    from mlx_quant_fidelity.corpora.wikitext import load_wikitext2

    return load_wikitext2(
        tokenizer,  # type: ignore[arg-type]
        chunk_length=chunk_length,
        max_chunks=max_chunks,
        tokenizer_id=model_id,
    )


_KV_COMPARE_GATE_REMEDY = (
    "every stock row is ranked on its quantizer-only control lane, "
    "which needs its own cache at this window"
)


def _kv_dims(model: object) -> tuple[int | None, int | None, int | None]:
    """Return (n_layers, n_kv_heads, head_dim) from a loaded model; any may be None."""
    from mlx_lm.models.cache import make_prompt_cache

    args = _loaded_args(model)
    n_layers = len(make_prompt_cache(model))
    _kv = _kv_heads(args, _kv_layout(model))
    n_kv_heads = _kv if isinstance(_kv, int) else None
    head_dim = _kv_head_dim(model)
    return n_layers, n_kv_heads, head_dim


def _kv_envelope_to_result(label: str, env: dict[str, object]) -> ComparisonTargetResult:
    """Convert a stored KV partial envelope to a ComparisonTargetResult."""
    report, row = _validated_report(label, env, fidelity_report_from_dict)
    if report is None:
        assert row is not None
        return row
    ranked_kl_raw = env.get("ranked_kl")
    ranked_kl = (
        float(ranked_kl_raw)
        if isinstance(ranked_kl_raw, (int, float)) and not isinstance(ranked_kl_raw, bool)
        else None
    )
    ranked_verdict_raw = env.get("ranked_verdict")
    ranked_verdict = ranked_verdict_raw if isinstance(ranked_verdict_raw, str) else None
    # Validated exactly like `report.verdict` in _validated_report: a garbage ranked_verdict
    # must isolate this row, not flow into assemble_comparison_report's qualifies()/tier_rank()
    # and crash the whole run under --min-tier. No silent fallback to the native verdict either
    # -- that would mask the corruption instead of surfacing it.
    if ranked_verdict is not None and ranked_verdict not in VALID_VERDICTS:
        return ComparisonTargetResult.failed(
            label,
            "CorruptPartial",
            f"partial for {label!r} has an invalid ranked_verdict {ranked_verdict!r}",
        )
    ranked_footing_raw = env.get("ranked_footing")
    ranked_footing = ranked_footing_raw if isinstance(ranked_footing_raw, str) else None
    quality = ranked_kl if ranked_kl is not None else report.kl.mean

    cost = env.get("cost")
    if cost is None:
        return ComparisonTargetResult(
            label,
            "ok",
            report,
            None,
            "cost unavailable",
            None,
            None,
            ranked_kl,
            ranked_verdict,
            ranked_footing,
        )
    if isinstance(cost, bool) or not isinstance(cost, (int, float)):
        return ComparisonTargetResult.failed(
            label, "CorruptPartial", f"partial for {label!r} has an invalid cost {cost!r}"
        )
    return ComparisonTargetResult(
        label,
        "ok",
        report,
        RankPoint(label, quality, int(cost)),
        None,
        None,
        None,
        ranked_kl,
        ranked_verdict,
        ranked_footing,
    )


def compare_kv_fidelity(
    model_id: str,
    configs: Sequence[tuple[int, int] | KVCacheMethod],
    *,
    quantize_start: int = 0,
    max_chunks: int | None = None,
    max_kld: float | None = None,
    min_tier: str | None = None,
    artifacts_dir: Path | None = None,
    model_revision: str | None = None,
    chunk_length: int = 512,
    skipped_configs: list[tuple[str, str]] | None = None,
    allow_custom_code: bool = False,
    progress: ProgressFn | None = None,
) -> ComparisonReport:
    """Rank N KV-cache methods/configs on one model, quality-per-KV-byte-per-token.

    Loads the model ONCE and loops configs via score_kv_config (one model resident — that's
    the whole point vs weight compare which spawns per target). Writes a partial JSON per
    config and resumes by skipping configs whose valid partial already exists. Partials
    resume only when the measuring package versions (mlx, mlx-lm, and the method's own
    package/commit) match.

    Unsupported configs (CacheNotQuantizableError or any QuantFidelityError) are isolated
    as 'failed' results and excluded from the frontier; the run continues. A config the
    pre-flight memory gate refuses mid-loop (LogitsBudgetError) is isolated as a 'skipped'
    result instead — it gets no partial file, since nothing was measured.

    Ranking is always on quantizer-only drift: a method with a control lane (currently only
    stock, which also runs the dequantize-then-standard-SDPA control alongside its bundled
    quantized-attention path) ranks on the control lane's KL, not its own bundled `kl`; a
    method with no control lane is already quantizer-only, so it ranks on its own `kl`. Each
    report's `kl`/`verdict` field always stays the method's *native* (possibly bundled) number.

    Args:
        model_id: HuggingFace model ID.
        configs: tuples (stock) or `KVCacheMethod` instances, mixed freely; the cost axis is
            each method's analytic `bytes_per_token`. Must contain at least 2 distinct entries.
        quantize_start: 0 = stress mode (default); ``1 ≤ N ≤ chunk_length - 2`` = deployment
            mode (first N positions computed with a full-precision cache, then the stored prefix
            converts too; metrics cover the post-boundary region).
        max_chunks: Score at most this many corpus chunks (>= 1 if provided).
        max_kld: Optional KLD budget for the recommended pick.
        min_tier: Optional minimum tier for the recommended pick.
        artifacts_dir: Directory for partial JSON files (default: _artifacts/compare/kv).
        model_revision: HuggingFace model revision.
        chunk_length: Tokens per chunk for the auto-loaded corpus (default 512). Must be in
            ``[2, MAX_CHUNK_LENGTH]``; see :func:`~mlx_quant_fidelity.probes.kv.measure_kv_fidelity`.
        allow_custom_code: Let a repo whose config.json names a `model_file` run its own
            Python code on load (off by default; mlx-lm executes that file).
        progress: Optional callback receiving ``[i/n] <label>`` as each config that needs
            measuring starts (silent when ``None``, the default).
        skipped_configs: ``(label, reason)`` pairs (e.g. from :func:`generate_sweep_configs` or
            :func:`filter_configs_by_kv_budget`) that were excluded before scoring — from a
            known-broken packed width or a KV-byte budget. Each becomes a ``"skipped"``
            :class:`~mlx_quant_fidelity.report.ComparisonTargetResult`, excluded from the
            frontier and listed under "Excluded (not ranked)" in the markdown render.

    Returns:
        A ComparisonReport with Pareto frontier, dominated map, and optional budget pick.

    Raises:
        QuantizeStartError: If quantize_start is out of range (not 0 and not in
            [1, chunk_length - 2]).
        CompareConfigError: If fewer than 2 configs, max_chunks < 1, duplicate configs, or
            chunk_length is out of range. Subclasses ValueError for backward compatibility.
    """
    methods = [_as_method(c) for c in configs]
    # ── Validation guards (score_kv_config has none; must live here) ──────────
    _validate_compare_kv_args(
        methods, quantize_start=quantize_start, max_chunks=max_chunks, chunk_length=chunk_length
    )

    out_dir = artifacts_dir or Path("_artifacts/compare/kv")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Determine which configs need scoring (resume: skip valid partials) ────
    def _read_partial(method: KVCacheMethod) -> dict[str, object] | None:
        """Return parsed envelope if the partial matches the current run's full identity.

        Returns None (recompute) when the partial is absent, corrupt/truncated, has a
        non-ok status, or its stored run_identity doesn't exactly match the expected
        identity for this method + current call arguments.
        """
        partial = out_dir / _kv_partial_filename(method)
        if not partial.exists():
            return None
        try:
            raw: dict[str, object] = json.loads(partial.read_text())
        except (json.JSONDecodeError, OSError):
            return None  # corrupt/truncated — treat as absent, recompute
        if not isinstance(raw, dict):
            return None  # type: ignore[unreachable]  # valid JSON but not an object — recompute
        if raw.get("status") != "ok":
            return None
        expected_identity = kv_run_identity(
            model_id=model_id,
            model_revision=model_revision,
            method_name=method.name,
            params=dict(method.params),
            method_provenance=_identity_provenance(method),
            quantize_start=quantize_start,
            max_chunks=max_chunks,
            chunk_length=chunk_length,
        )
        if raw.get("run_identity") != expected_identity:
            return None
        return raw

    pending = [m for m in methods if _read_partial(m) is None]

    # Model-free checks (parameters, installed runtime) before anything is fetched or loaded: a
    # method that fails them becomes a failed row and never reaches the model.
    runnable: list[KVCacheMethod] = []
    for m in pending:
        try:
            check_before_load(m)
        except QuantFidelityError as exc:
            write_json_atomic(
                out_dir / _kv_partial_filename(m),
                {"status": "failed", "error_type": type(exc).__name__, "message": str(exc)},
            )
        else:
            runnable.append(m)
    pending = runnable

    n_layers: int | None = None
    n_kv_heads: int | None = None
    head_dim: int | None = None
    # (label, reason) pairs for configs the pre-flight memory gate refused mid-loop — no
    # partial is written for these (unlike a generic failure), so the collect loop below must
    # skip their labels entirely rather than trying to read a partial that was never written.
    gate_skipped: list[tuple[str, str]] = []

    if pending:
        checked = preload_check(model_id, model_revision, allow_custom_code=allow_custom_code)
        # A TurboQuant method the layout gate refuses for this config gets the failed row the
        # post-load gate would write, now; when every method is refused the model is not loaded.
        fit: list[KVCacheMethod] = []
        for m in pending:
            try:
                _gate_layout_before_load(m, checked.config)
            except CacheNotQuantizableError as exc:
                write_json_atomic(
                    out_dir / _kv_partial_filename(m),
                    {"status": "failed", "error_type": type(exc).__name__, "message": str(exc)},
                )
            else:
                fit.append(m)
        pending = fit

    if pending:
        caps_note = caps_warning(install_memory_caps())
        # Load exactly the commit that was checked, not a re-resolved branch head.
        model, tokenizer = _load_model(
            model_id, checked.load_revision(model_revision), allow_custom_code=allow_custom_code
        )
        n_layers, n_kv_heads, head_dim = _kv_dims(model)
        # A layout the resolver cannot state gets no cost ("cost unavailable"), never one at
        # hidden // heads; a known value width is passed to the method on its own.
        layout = _kv_layout(model)
        corpus = _load_corpus_for_kv(tokenizer, model_id, max_chunks, chunk_length=chunk_length)
        for method_index, method in enumerate(pending, start=1):
            if progress is not None:
                progress(f"[{method_index}/{len(pending)}] {method.label}")
            mx.reset_peak_memory()
            partial = out_dir / _kv_partial_filename(method)
            # Only a method with a control lane (currently stock) has a bundled path to
            # separate from a quantizer-only one.
            run_control = isinstance(method, ControlLaneMethod)
            try:
                fid_report = score_kv_config(
                    model,
                    corpus,  # type: ignore[arg-type]  # monkeypatched to object in tests
                    model_id=model_id,
                    model_revision=model_revision,
                    method=method,
                    quantize_start=quantize_start,
                    max_chunks=max_chunks,
                    control=run_control,
                    gate_remedy=_KV_COMPARE_GATE_REMEDY,
                )
                if caps_note is not None:
                    fid_report = _dc.replace(fid_report, warnings=(*fid_report.warnings, caps_note))
                cost: int | None
                if (
                    layout.modelled
                    and n_layers is not None
                    and n_kv_heads is not None
                    and head_dim is not None
                ):
                    try:
                        cost = method.bytes_per_token(
                            n_layers=n_layers,
                            n_kv_heads=n_kv_heads,
                            head_dim=head_dim,
                            **v_dim_kwarg(layout.v_dim, head_dim),
                        )
                    except CacheNotQuantizableError:
                        cost = None  # a method that cannot cost this geometry is "cost unavailable"
                else:
                    cost = None
                ranked_kl, ranked_verdict = _ranked_kl_and_verdict(fid_report)
                run_identity = kv_run_identity(
                    model_id=model_id,
                    model_revision=model_revision,
                    method_name=method.name,
                    params=dict(method.params),
                    method_provenance=_identity_provenance(method),
                    quantize_start=quantize_start,
                    max_chunks=max_chunks,
                    chunk_length=chunk_length,
                )
                envelope: dict[str, object] = {
                    "status": "ok",
                    "report": _asdict(fid_report),
                    "cost": cost,
                    "ranked_kl": ranked_kl,
                    "ranked_verdict": ranked_verdict,
                    "ranked_footing": _RANKED_FOOTING,
                    "run_identity": run_identity,
                }
            except LogitsBudgetError as exc:
                # Refused before any cache/forward allocation (see probes/kv.py's pre-flight
                # gate) — there is no result to persist, so this config is "skipped", not
                # "failed", and gets no partial file at all.
                gate_skipped.append((method.label, str(exc)))
                mx.clear_cache()
                continue
            except Exception as exc:  # any other config failure is data, not abort
                envelope = {
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                }
            write_json_atomic(partial, envelope)
            mx.clear_cache()

    gate_skipped_labels = {label for label, _ in gate_skipped}

    # ── Collect results (resumed or just-written) ──────────────────────────────
    results: list[ComparisonTargetResult] = []
    corpus_prov: CorpusProvenance | None = None
    for method in methods:
        label = method.label
        if label in gate_skipped_labels:
            # No partial was written for a gate-skipped config; it's added as a "skipped"
            # result below, alongside caller-supplied skipped_configs.
            continue
        try:
            env: dict[str, object] = json.loads(
                (out_dir / _kv_partial_filename(method)).read_text()
            )
            result = _kv_envelope_to_result(label, env)
        except (json.JSONDecodeError, OSError, ValueError):
            result = ComparisonTargetResult.failed(
                label,
                "CorruptPartial",
                f"partial for config {label!r} was corrupt or unreadable at collect time",
            )
        if corpus_prov is None and result.report is not None:
            corpus_prov = result.report.corpus
        results.append(result)

    for skip_label, skip_reason in [*gate_skipped, *(skipped_configs or [])]:
        results.append(ComparisonTargetResult.skipped(skip_label, skip_reason))

    return assemble_comparison_report(
        results,
        mode="kv",
        reference=None,
        model=model_id,
        corpus=corpus_prov,
        quantize_start=quantize_start,
        quantize_mode="stress" if quantize_start == 0 else "deployment",
        max_kld=max_kld,
        min_tier=min_tier,
        mlx_version=importlib.metadata.version("mlx"),
        mlx_lm_version=importlib.metadata.version("mlx-lm"),
    )
