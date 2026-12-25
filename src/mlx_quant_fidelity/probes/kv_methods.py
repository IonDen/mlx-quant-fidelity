"""KV-cache method seam: the probe measures any per-layer cache through this Protocol.

Stock mlx-lm ``QuantizedKVCache`` is the reference implementation; third-party caches
(TurboQuant-MLX first) plug in beside it. Everything method-specific lives here so
``probes/kv.py`` stays method-agnostic (enforced by a ruff TID251 rule).
"""

import importlib.metadata
import importlib.util
import json
import types
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import mlx.core as mx
from mlx.utils import tree_map

from mlx_quant_fidelity.costs import KVLayout, kv_bytes_per_token
from mlx_quant_fidelity.errors import (
    CacheNotQuantizableError,
    CompareConfigError,
    MethodUnavailableError,
)

TURBOQUANT_PINNED_COMMIT = "6e928d715595dee9f6b6cc3968baa44e1f408d28"
TURBOQUANT_DEFAULT_SEED = 42
TURBOQUANT_INSTALL_HINT = (
    'pip install "turboquant-mlx @ git+https://github.com/arozanov/turboquant-mlx'
    f'@{TURBOQUANT_PINNED_COMMIT}"'
)

_STOCK_BITS: tuple[int, ...] = (2, 3, 4, 6, 8)
SUPPORTED_GROUP_SIZES: tuple[int, ...] = (32, 64, 128)
_TURBOQUANT_SOURCE_URL = "https://github.com/arozanov/turboquant-mlx"


def packed_width_mismatch(head_dim: int, bits: int) -> bool:
    """True when mlx-lm's QuantizedKVCache pre-allocation disagrees with mx.quantize.

    The cache pre-allocates packed buffers of width ``head_dim // (32 // bits)``
    (el_per_int truncation, mlx-lm models/cache.py) while ``mx.quantize`` packs to
    ``head_dim * bits // 32``; a first append with mismatched widths dies in
    broadcast_shapes. Affects bits=6 at e.g. head_dim=128 (mlx-lm 0.31.3 and 0.32.2).
    """
    return head_dim // (32 // bits) != head_dim * bits // 32


def _gated_widths(head_dim: int | None, v_dim: int | None) -> list[tuple[int | None, str]]:
    """The ``(width, name)`` pairs a gate tests: one ``head_dim`` when V = K, else K then V.

    An explicit ``v_dim`` equal to ``head_dim`` is the K == V case, so its refusal text stays the
    one a caller without ``v_dim`` gets.
    """
    if v_dim is None or v_dim == head_dim:
        return [(head_dim, "head_dim")]
    return [(head_dim, "key width"), (v_dim, "value width")]


class KVCacheMethod(Protocol):
    """One way of quantizing the per-layer KV cache, as the probe consumes it.

    Pure members (``name``, ``label``, ``params``, ``check``, ``bytes_per_token``,
    ``working_set_bytes``, ``provenance``, ``report_warnings``) run without a model. Impure
    members build or inspect real cache objects. Implementations must not force evaluation in
    ``make_cache``, ``measured_bytes``, ``bytes_per_token`` or ``guard`` (they run inside
    the probe's chunk loop); ``convert_prefix`` must return caches whose ``state`` has
    been evaluated.
    """

    @property
    def name(self) -> str:
        """Method id: ``'stock'`` | ``'turboquant'`` | ``'turboquant-vonly'`` | ``'affine'``."""
        ...

    @property
    def label(self) -> str:
        """Report / partial label, e.g. ``'4:64'`` or ``'turboquant:4'``."""
        ...

    @property
    def params(self) -> dict[str, int]:
        """JSON-stable (int-valued) parameters; part of the compare partial identity."""
        ...

    def validate_before_load(self) -> None:
        """Model-free parameter validation, run before any network access or model load.

        A no-op for a method with nothing to reject without a model (see
        :func:`check_before_load`, which tolerates methods that omit it).
        """
        ...

    def ensure_available(self) -> None:
        """Prove the method's runtime is installed and shaped as expected, before any load.

        Raises MethodUnavailableError; a no-op for methods that need no third-party package.
        """
        ...

    def check(
        self, *, head_dim: int | None, model_type: str, v_dim: int | None = None
    ) -> list[str]:
        """Pure pre-flight: raise CacheNotQuantizableError if impossible; return warnings.

        ``head_dim`` is the key width and ``v_dim`` the value width; ``v_dim=None`` means V = K.
        """
        ...

    def probe_capability(self, empty_cache: list[object]) -> None:
        """Prove the method can run on this model's (empty) per-layer cache list; raise if not."""
        ...

    def make_cache(self, *, n_layers: int) -> list[object]:
        """Fresh quantized per-layer caches for stress mode."""
        ...

    def convert_prefix(self, fp_cache: list[object]) -> list[object]:
        """Deployment boundary: return caches holding the quantized prefix of ``fp_cache``."""
        ...

    def guard(self) -> AbstractContextManager[None]:
        """Context manager wrapping cache construction + forward (re-raises known crashes)."""
        ...

    def bytes_per_token(
        self, *, n_layers: int, n_kv_heads: int, head_dim: int, v_dim: int | None = None
    ) -> int:
        """Analytic KV bytes per token — the ranking cost.

        ``head_dim`` is the key width and ``v_dim`` the value width; ``v_dim=None`` means V = K.
        """
        ...

    def working_set_bytes(
        self,
        *,
        window: int,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        dtype_bytes: int,
        v_dim: int | None = None,
    ) -> int:
        """Resident+transient bytes the method's fetch path needs beyond stored cache state and logits.

        ``head_dim`` is the key width and ``v_dim`` the value width; ``v_dim=None`` means V = K.
        """
        ...

    def measured_bytes(self, cache: list[object]) -> int:
        """Bytes of the stored tokens in a filled cache list, without unused buffer space (never ``.nbytes``)."""
        ...

    def provenance(self) -> dict[str, str]:
        """Package / version / commit / seed facts for the report."""
        ...

    def report_warnings(self) -> list[str]:
        """Method-specific notes the report must carry (numerics path, pin mismatch)."""
        ...


@runtime_checkable
class ControlLaneMethod(Protocol):
    """Optional capability: the method has a bundled path with a quantizer-only control lane.

    Stock mlx-lm rides quantized attention (bundled numerics); its ``control_method()`` returns
    the dequantize-on-fetch equivalent. ``probes/kv.py`` and ``runners/compare.py`` branch on
    ``isinstance(method, ControlLaneMethod)`` rather than on the method's name.
    """

    def control_method(self) -> KVCacheMethod:
        """The quantizer-only control method at equal bits."""
        ...


def check_before_load(method: KVCacheMethod) -> None:
    """Run a method's model-free validation and availability checks (before preload / load).

    ``validate_before_load`` and ``ensure_available`` are optional on third-party methods; a
    method that omits either is treated as having nothing to check.
    """
    for hook in ("validate_before_load", "ensure_available"):
        fn = getattr(method, hook, None)
        if fn is not None:
            fn()


def _require_plain_kv_cache(cache: list[object], who: str) -> None:
    """Refuse any layer that is not a plain mlx-lm ``KVCache`` (``who`` names the method)."""
    from mlx_lm.models.cache import KVCache

    for layer in cache:
        if type(layer) is not KVCache:
            raise CacheNotQuantizableError(
                f"cache layer {type(layer).__name__} is not a plain KVCache; {who} only "
                "replaces plain per-layer caches (sliding-window / MLA / mixed models are "
                "not supported)."
            )


def _stored_keys_values(layer: object) -> tuple[object, object] | None:
    """Keys and values of an mlx-lm cache, cut to the tokens it really holds.

    mlx-lm allocates its buffers in steps of 256 tokens, and whether ``state`` includes the unused
    tail depends on the mlx-lm release, so this reads ``keys``, ``values`` and ``offset`` instead.
    Each side is one array, or a (codes, scales, biases) triple for a quantized cache. An empty
    cache gives ``((), ())``.

    Returns ``None`` for a class that defines its own ``state``: its layout is not known here.
    """
    from mlx_lm.models.cache import ChunkedKVCache, KVCache, QuantizedKVCache

    state = getattr(type(layer), "state", None)
    if not any(state is cls.state for cls in (KVCache, QuantizedKVCache, ChunkedKVCache)):
        return None
    if layer.keys is None:  # type: ignore[attr-defined]
        return (), ()
    # A chunked cache drops tokens from the front and keeps counting them in `offset`.
    stored = layer.offset - getattr(layer, "start_position", 0)  # type: ignore[attr-defined]
    keys, values = tree_map(
        lambda a: a[..., :stored, :],
        (layer.keys, layer.values),  # type: ignore[attr-defined]
    )
    return keys, values


def _replay_prefix(
    fp_cache: list[object], factory: Callable[[], object], *, trim: bool
) -> list[object]:
    """Replay each layer's stored full-precision prefix through a fresh cache from ``factory``.

    Only the stored tokens are replayed, never the unused tail of the layer's buffer. ``trim``
    drops the dequantized working buffers a port retains after ``update_and_fetch``. One batched
    eval for all layers, so the returned caches hold evaluated state (the seam's
    ``convert_prefix`` contract).
    """
    out: list[object] = []
    for layer in fp_cache:
        stored = _stored_keys_values(layer)
        if stored is None:
            raise CacheNotQuantizableError(
                f"cannot read the stored prefix of cache layer {type(layer).__name__}: "
                "it is not a plain mlx-lm KVCache."
            )
        k, v = stored
        new = factory()
        new.update_and_fetch(k, v)  # type: ignore[attr-defined]
        if trim:
            new.trim(0)  # type: ignore[attr-defined]
        out.append(new)
    mx.eval([c.state for c in out])  # type: ignore[attr-defined]
    return out


def _iter_arrays(obj: object) -> Iterator[mx.array]:
    """Yield every mx.array inside a (possibly nested) state structure; skip everything else."""
    if isinstance(obj, mx.array):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_arrays(item)
    elif isinstance(obj, dict):
        for item in obj.values():
            yield from _iter_arrays(item)


def stored_state_bytes(cache: list[object]) -> int:
    """Sum the bytes of the tokens each layer really holds.

    mlx-lm's ``KVCache``, ``QuantizedKVCache``, ``ChunkedKVCache`` and ``RotatingKVCache`` are
    counted from their keys and values, cut to the stored tokens; a ``CacheList`` is counted
    through its inner caches. Any other cache is counted exactly as its ``state`` returns it, so
    that ``state`` must hold stored tokens only.

    Never use a cache's own ``.nbytes``: mlx-lm's ``QuantizedKVCache.nbytes`` sums the
    step-256 padded buffers, TurboQuant's trims to ``offset`` — the two can disagree widely at
    windows that are not a multiple of 256. An array's ``nbytes`` is shape metadata, so this
    forces no evaluation.
    """
    from mlx_lm.models.cache import CacheList, RotatingKVCache

    total = 0
    for layer in cache:
        state = getattr(type(layer), "state", None)
        if state is CacheList.state:
            total += stored_state_bytes(list(layer.caches))  # type: ignore[attr-defined]
            continue
        if state is RotatingKVCache.state:
            # Counted here only: a rotated window is out of token order, so it must not be replayed.
            if layer.keys is not None:  # type: ignore[attr-defined]
                held = min(layer.offset, layer.keys.shape[2])  # type: ignore[attr-defined]
                for side in (layer.keys, layer.values):  # type: ignore[attr-defined]
                    total += int(side[..., :held, :].nbytes)
            continue
        stored = _stored_keys_values(layer)
        arrays = layer.state if stored is None else stored  # type: ignore[attr-defined]
        total += sum(int(a.nbytes) for a in _iter_arrays(arrays))
    return total


@contextmanager
def _packed_width_belt(kv_bits: int) -> Iterator[None]:
    """Re-raise mlx-lm's packed-width broadcast_shapes crash as a package-rooted error.

    Belt to the pre-flight ``packed_width_mismatch`` gate, for architectures whose head_dim
    is not derivable. Unrelated ValueErrors propagate untouched.
    """
    try:
        yield
    except ValueError as exc:
        if "broadcast_shapes" in str(exc):
            raise CacheNotQuantizableError(
                f"kv_bits={kv_bits} crashed appending to a fresh QuantizedKVCache "
                f"(mlx-lm packed-width truncation bug): {exc}"
            ) from exc
        raise


@dataclass(frozen=True, slots=True, kw_only=True)
class LayerCoverage:
    """Which per-layer caches a method can quantize, and why the rest were skipped.

    Built by :meth:`StockKVMethod.layer_coverage`; drives the partial-coverage report
    fields and the honesty note. ``skip_reasons`` keeps the full per-layer message
    for the zero-quantizable refusal; ``skipped_types`` is the type -> count tally the
    report renders.
    """

    total: int
    quantized_indices: tuple[int, ...]
    skipped_types: dict[str, int]
    skip_reasons: tuple[tuple[str, str], ...]

    @property
    def is_partial(self) -> bool:
        """True when some — but not all — layers are quantizable."""
        return 0 < len(self.quantized_indices) < self.total

    def note(self) -> str:
        """The report caveat for a partial measurement.

        States the coverage fraction, names the skipped layer types, and what the mix means in
        mlx-lm. A layer whose ``to_quantized`` raises (sliding-window) makes mlx-lm's own
        conversion gate crash, so that mix is unreachable there: a hypothetical partial, not a
        shipping configuration. A layer with no ``to_quantized`` at all (state-space, chunked)
        is what that gate skips silently, so the mix is exactly what mlx-lm produces once
        conversion starts. One raising layer is enough to make the whole run unreachable, so
        it wins over any skip-only layer.
        """
        skipped = ", ".join(f"{count} {name}" for name, count in sorted(self.skipped_types.items()))
        head = (
            f"Partial coverage: {len(self.quantized_indices)} of {self.total} KV layers "
            f"quantized; {skipped} left full-precision (no quantized cache path in mlx-lm). "
            "The metric reflects only the quantized layers; "
        )
        if self.has_raising_layer:
            return head + (
                "mlx-lm's own conversion gate raises on the skipped layers instead of skipping "
                "them, so it never generates with this mixed cache: a hypothetical partial "
                "measurement, not a shipping configuration."
            )
        return head + (
            "mlx-lm's own conversion gate skips these layers the same way, so this mixed cache "
            "is what mlx-lm's own generate path produces once conversion starts, measured on "
            "the layers it reaches."
        )

    @property
    def has_raising_layer(self) -> bool:
        """True when at least one skipped layer declares ``to_quantized`` but raises on it."""
        return any(
            " declares to_quantized but it is NYI" in reason for _n, reason in self.skip_reasons
        )


@runtime_checkable
class PartialCoverageMethod(Protocol):
    """Optional capability: measure a hybrid model on its quantizable layers only.

    Stock mlx-lm supports it; quantizer-only third-party methods do not. ``probes/kv.py``
    branches on ``isinstance(method, PartialCoverageMethod)`` so the seam stays agnostic to
    the concrete method class.
    """

    def layer_coverage(self, empty_cache: list[object]) -> LayerCoverage:
        """Partition per-layer caches into quantizable vs skipped."""
        ...

    def make_partial_cache(self, fp_cache: list[object], coverage: LayerCoverage) -> list[object]:
        """A stress cache that quantizes only the supported layers."""
        ...


@dataclass(frozen=True, slots=True)
class StockKVMethod:
    """mlx-lm's ``QuantizedKVCache`` at (bits, group_size) — the reference implementation."""

    bits: int
    group_size: int

    def __post_init__(self) -> None:
        """Reject a group size ``mx.quantize`` does not support."""
        if self.group_size not in SUPPORTED_GROUP_SIZES:
            raise CompareConfigError(
                f"unsupported group_size={self.group_size}; MLX KV quantization supports "
                f"{'/'.join(str(g) for g in SUPPORTED_GROUP_SIZES)}."
            )

    def validate_before_load(self) -> None:
        """Refuse a bit width MLX cannot quantize to, before any model is fetched."""
        if self.bits not in _STOCK_BITS:
            raise CacheNotQuantizableError(
                f"unsupported kv_bits={self.bits}; MLX supports 2/3/4/6/8."
            )

    def ensure_available(self) -> None:
        """Nothing to install: mlx-lm is a hard dependency."""

    @property
    def name(self) -> str:
        """``'stock'``."""
        return "stock"

    @property
    def label(self) -> str:
        """``'bits:group_size'`` — unchanged from 0.5.x."""
        return f"{self.bits}:{self.group_size}"

    @property
    def params(self) -> dict[str, int]:
        """``{"bits", "group_size"}``."""
        return {"bits": self.bits, "group_size": self.group_size}

    def check(
        self, *, head_dim: int | None, model_type: str, v_dim: int | None = None
    ) -> list[str]:
        """Head-dim divisibility / bits / packed-width gates, in 0.5.x order.

        Each gate tests the key width (``head_dim``) and the value width (``v_dim``) when they
        differ; ``v_dim=None`` means V = K.
        """
        warnings: list[str] = []
        widths = [(w, name) for w, name in _gated_widths(head_dim, v_dim) if w is not None]
        if head_dim is None:
            warnings.append(
                f"head_dim/kv_group_size compatibility unverified for {model_type!r}; "
                "relying on MLX to surface a mismatch at first use."
            )
        for width, width_name in widths:
            if width % self.group_size != 0:
                raise CacheNotQuantizableError(
                    f"kv_group_size={self.group_size} does not divide the model's KV "
                    f"{width_name}={width}; choose a group size that divides {width} "
                    "(e.g. 32 or 64)."
                )
        self.validate_before_load()
        for width, width_name in widths:
            if packed_width_mismatch(width, self.bits):
                usable = [
                    b
                    for b in _STOCK_BITS
                    if not any(packed_width_mismatch(w, b) for w, _ in widths)
                ]
                remedy = (
                    f"use bits {'/'.join(str(b) for b in usable)} or a group-compatible head_dim."
                    if usable
                    else "no supported bit width packs cleanly at this head_dim."
                )
                raise CacheNotQuantizableError(
                    f"kv_bits={self.bits} cannot append to a fresh QuantizedKVCache at "
                    f"{width_name}={width} on this mlx-lm version (packed-width truncation bug); "
                    f"{remedy}"
                )
        return warnings

    def layer_coverage(self, empty_cache: list[object]) -> LayerCoverage:
        """Partition the (empty) per-layer caches into quantizable vs skipped.

        A layer is quantizable iff it has a ``to_quantized`` that does not raise at this
        ``(group_size, bits)``. Records the per-layer skip reason (for the zero-quantizable
        refusal message) and a type -> count tally (for the report / note).
        """
        quantized: list[int] = []
        skip_reasons: list[tuple[str, str]] = []
        for i, layer in enumerate(empty_cache):
            name = type(layer).__name__
            to_q = getattr(layer, "to_quantized", None)
            if to_q is None:
                skip_reasons.append(
                    (
                        name,
                        f"cache layer {name} has no to_quantized; this layer type's KV "
                        "cannot be quantized (e.g. state-space / chunked caches).",
                    )
                )
                continue
            try:
                to_q(group_size=self.group_size, bits=self.bits)
            except NotImplementedError as exc:
                skip_reasons.append(
                    (name, f"cache layer {name} declares to_quantized but it is NYI: {exc}")
                )
                continue
            except (ValueError, RuntimeError) as exc:
                skip_reasons.append(
                    (
                        name,
                        f"cache layer {name} cannot quantize at "
                        f"group_size={self.group_size}, bits={self.bits}: {exc}",
                    )
                )
                continue
            quantized.append(i)
        skipped_types: dict[str, int] = {}
        for name, _reason in skip_reasons:
            skipped_types[name] = skipped_types.get(name, 0) + 1
        return LayerCoverage(
            total=len(empty_cache),
            quantized_indices=tuple(quantized),
            skipped_types=skipped_types,
            skip_reasons=tuple(skip_reasons),
        )

    def probe_capability(self, empty_cache: list[object]) -> None:
        """Refuse only when NO layer is quantizable; a partial cache is allowed.

        Per-layer partial coverage means a hybrid model (full-attention + sliding-window /
        SSM layers) is still measured on the layers that can be quantized, so the whole
        model is refused only when nothing can be.
        """
        cov = self.layer_coverage(empty_cache)
        if not cov.quantized_indices:
            reasons = "; ".join(reason for _name, reason in cov.skip_reasons)
            raise CacheNotQuantizableError(
                f"no KV layer can be quantized (0 of {cov.total}): {reasons}"
            )

    def make_cache(self, *, n_layers: int) -> list[object]:
        """``QuantizedKVCache(group_size, bits)`` per layer."""
        from mlx_lm.models.cache import QuantizedKVCache

        return [
            QuantizedKVCache(group_size=self.group_size, bits=self.bits) for _ in range(n_layers)
        ]

    def make_partial_cache(self, fp_cache: list[object], coverage: LayerCoverage) -> list[object]:
        """Selective stress cache for a partial (hybrid) model.

        Quantize the supported layers from token 0, pass the rest through full-precision so
        the mixed forward still runs. ``fp_cache`` is a fresh ``make_prompt_cache(model)``
        (empty); ``coverage`` names the quantizable indices (same model => same per-index
        layer types). No ``mx.eval`` is needed — the caches are empty at token 0 (unlike
        ``convert_prefix``, which releases a filled prefix).
        """
        quant = set(coverage.quantized_indices)
        return [
            layer.to_quantized(group_size=self.group_size, bits=self.bits)  # type: ignore[attr-defined]
            if i in quant
            else layer
            for i, layer in enumerate(fp_cache)
        ]

    def convert_prefix(self, fp_cache: list[object]) -> list[object]:
        """``to_quantized`` on each stored full-precision layer (mirrors mlx-lm's boundary).

        Evaluates every converted layer's state immediately: the values are unchanged, only
        the materialization point moves earlier, releasing the full-precision prefix before
        segment 2 (the seam's contract requires ``convert_prefix`` to return already-evaluated
        state; see :class:`KVCacheMethod`).
        """
        out = [
            c.to_quantized(group_size=self.group_size, bits=self.bits)  # type: ignore[attr-defined]
            for c in fp_cache
        ]
        mx.eval([c.state for c in out])
        return out

    def guard(self) -> AbstractContextManager[None]:
        """The packed-width belt."""
        return _packed_width_belt(self.bits)

    def bytes_per_token(
        self, *, n_layers: int, n_kv_heads: int, head_dim: int, v_dim: int | None = None
    ) -> int:
        """Delegates to :func:`~mlx_quant_fidelity.costs.kv_bytes_per_token`.

        K is ``head_dim`` wide and V is ``v_dim`` wide; ``v_dim=None`` means V = K.
        """
        return kv_bytes_per_token(
            n_layers=n_layers,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            bits=self.bits,
            group_size=self.group_size,
            v_dim=v_dim,
        )

    def working_set_bytes(
        self,
        *,
        window: int,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        dtype_bytes: int,
        v_dim: int | None = None,
    ) -> int:
        """Zero: mlx-lm's quantized attention reads the packed cache directly, no extra buffer.

        Zero whatever the K and V widths, so ``v_dim`` is accepted and ignored.
        """
        return 0

    def measured_bytes(self, cache: list[object]) -> int:
        """Trimmed stored bytes (see :func:`stored_state_bytes`)."""
        return stored_state_bytes(cache)

    def provenance(self) -> dict[str, str]:
        """``{"package": "mlx-lm", "version": <installed>}``."""
        return {"package": "mlx-lm", "version": importlib.metadata.version("mlx-lm")}

    def report_warnings(self) -> list[str]:
        """Stock carries no method note (its attention-path note is already in the docs)."""
        return []

    def control_method(self) -> "AffineKVMethod":
        """The quantizer-only control: same bits both sides, dequantize-on-fetch, standard SDPA."""
        return AffineKVMethod(k_bits=self.bits, v_bits=self.bits, group_size=self.group_size)


class _AffineCache:
    """Per-layer affine-quantized K/V storage that dequantizes on fetch.

    The engine behind both the ``affine`` method and stock's quantizer-only control lane:
    ``mx.quantize`` on append (per side, own bit-width, shared group size), ``mx.dequantize``
    on fetch, so the model runs standard SDPA on full-width tensors. Deliberately exposes NO
    ``bits`` attribute — mlx-lm's SDPA routing checks ``hasattr(cache, "bits")`` and must
    keep taking the standard path.
    """

    def __init__(self, *, k_bits: int, v_bits: int, group_size: int) -> None:
        """Store the per-side bit widths and shared group size; start empty."""
        self.k_bits = k_bits
        self.v_bits = v_bits
        self.group_size = group_size
        self.offset = 0
        self._k: tuple[mx.array, mx.array, mx.array] | None = None
        self._v: tuple[mx.array, mx.array, mx.array] | None = None

    def _append(
        self,
        stored: tuple[mx.array, mx.array, mx.array] | None,
        new: mx.array,
        *,
        bits: int,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Quantize ``new`` and concatenate it onto ``stored`` along the token axis."""
        q = mx.quantize(new, group_size=self.group_size, bits=bits)
        if stored is None:
            return q
        return tuple(  # type: ignore[return-value]
            mx.concatenate([s, n], axis=-2) for s, n in zip(stored, q, strict=True)
        )

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        """Quantize-append the new segment per side; return the full dequantized history."""
        self._k = self._append(self._k, keys, bits=self.k_bits)
        self._v = self._append(self._v, values, bits=self.v_bits)
        self.offset += int(keys.shape[-2])
        k_out = mx.dequantize(*self._k, group_size=self.group_size, bits=self.k_bits)
        v_out = mx.dequantize(*self._v, group_size=self.group_size, bits=self.v_bits)
        return k_out, v_out

    @property
    def state(self) -> tuple[mx.array, ...]:
        """The six stored arrays (k triple + v triple); exact token count, no step padding."""
        if self._k is None or self._v is None:
            return ()
        return (*self._k, *self._v)

    def is_trimmable(self) -> bool:
        """Always trimmable (mirrors KVCache)."""
        return True

    def trim(self, n: int) -> int:
        """Drop the last ``n`` stored tokens; return how many were actually dropped."""
        n = min(n, self.offset)
        if n > 0 and self._k is not None and self._v is not None:
            keep = self.offset - n
            self._k = tuple(a[..., :keep, :] for a in self._k)  # type: ignore[assignment]
            self._v = tuple(a[..., :keep, :] for a in self._v)  # type: ignore[assignment]
            self.offset = keep
        return n


_TURBOQUANT_BITS: tuple[int, ...] = (2, 3, 4)
_VALS_PER_WORD: dict[int, int] = {1: 32, 2: 16, 3: 10, 4: 8}  # vendored from turboquant_mlx.packing
_TURBOQUANT_MAX_HEAD_DIM = 256
_TURBOQUANT_REQUIRED = ("update_and_fetch", "state", "trim", "offset")


def _packed_dim(head_dim: int, bits: int) -> int:
    return -(-head_dim // _VALS_PER_WORD[bits])


_TURBOQUANT_STEP = 256


def _step_padded_window(window: int) -> int:
    """Round ``window`` up to the port's step-256 working-buffer granularity.

    The port pre-allocates its retained dequantization buffers (and its prefill transients)
    to the next multiple of 256 tokens, never the exact window — this is what makes a
    window=300 run cost the same working set as window=512.
    """
    return -(-window // _TURBOQUANT_STEP) * _TURBOQUANT_STEP


def _gate_turboquant_head_dim(
    head_dim: int | None, *, model_type: str | None = None, width_name: str = "head_dim"
) -> None:
    """Raise unless head_dim is known, a power of two, and <= 256.

    The port's fused Metal kernels have no dimension assert: a non-power-of-two head_dim returns
    plausible but wrong values and > 256 overruns the threadgroup arrays. Nothing downstream can
    catch either, so this pure gate is the only line of defence. ``model_type`` names the model in
    the message when the caller has one (``check``); ``turboquant_bytes_per_token`` is called with
    only a geometry, so it passes None and the clause naming the model is omitted rather than
    printing a placeholder like ``model '?'``. ``width_name`` names the width in the message
    when it is not the model's plain ``head_dim`` (see :func:`_gate_turboquant_layout`).
    """
    if (
        head_dim is None
        or head_dim <= 0
        or head_dim & (head_dim - 1)
        or head_dim > _TURBOQUANT_MAX_HEAD_DIM
    ):
        model_clause = f" model {model_type!r} has" if model_type is not None else " got"
        raise CacheNotQuantizableError(
            f"TurboQuant-MLX kernels require a known power-of-two head_dim <= "
            f"{_TURBOQUANT_MAX_HEAD_DIM};{model_clause} {width_name}={head_dim}. This is a "
            "limitation of the port's kernels, not of the model."
        )


def _gate_turboquant_layout(method: KVCacheMethod, layout: KVLayout, *, model_type: str) -> None:
    """Gate the widths a TurboQuant method's kernels would really get; no-op for other methods.

    ``hidden // heads`` is not the cached width on an MLA model. Uniform TurboQuant runs K and V
    through the kernels and V-only runs just V, while K stays in plain fp16. A layout whose
    widths cannot be stated is refused here, since ``check`` then gets no width to gate.
    """
    if not isinstance(method, TurboQuantKVMethod | TurboQuantVOnlyKVMethod):
        return
    if not layout.modelled:
        raise CacheNotQuantizableError(
            f"TurboQuant-MLX kernels require a known power-of-two head_dim <= "
            f"{_TURBOQUANT_MAX_HEAD_DIM}; model {model_type!r} has a KV cache whose widths cannot "
            "be read from its config. This is a limitation of the port's kernels, not of the "
            "model."
        )
    if layout.k_dim is not None and isinstance(method, TurboQuantKVMethod):
        _gate_turboquant_head_dim(layout.k_dim, model_type=model_type, width_name="key width")
    if layout.v_dim is not None:
        _gate_turboquant_head_dim(layout.v_dim, model_type=model_type, width_name="value width")


def turboquant_bytes_per_token(
    *, n_layers: int, n_kv_heads: int, head_dim: int, bits: int, v_dim: int | None = None
) -> int:
    """Stored bytes per token for TurboQuant's uniform-bit cache.

    Per (token, head): ``packed_dim(head_dim, bits)`` uint32 words of codes plus one fp32 norm;
    K and V; every layer. Reproduces 9216 / 8192 / 5120 B/token at 4/3/2 bits on Llama-3.2-1B
    (16 layers x 8 heads x 64 dims), including the 3-bit round-up from ``VALS_PER_WORD[3] == 10``.

    K is packed at ``head_dim`` and V at ``v_dim``, and both widths pass the kernel gate;
    ``v_dim=None`` means V = K.
    """
    for width, width_name in _gated_widths(head_dim, v_dim):
        _gate_turboquant_head_dim(width, width_name=width_name)
    v_width = head_dim if v_dim is None else v_dim
    per_token_head = (_packed_dim(head_dim, bits) * 4 + 4) + (_packed_dim(v_width, bits) * 4 + 4)
    return per_token_head * n_kv_heads * n_layers


def _turboquant_dist_version() -> str:
    try:
        return importlib.metadata.version("turboquant-mlx")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _turboquant_direct_url() -> str | None:
    try:
        return importlib.metadata.distribution("turboquant-mlx").read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        return None


def _turboquant_distribution_files() -> frozenset[Path]:
    """The resolved paths of every file the ``turboquant-mlx`` distribution lists (its RECORD).

    Empty when the distribution is absent or lists no files, so nothing can match it.
    """
    try:
        dist = importlib.metadata.distribution("turboquant-mlx")
    except importlib.metadata.PackageNotFoundError:
        return frozenset()
    return frozenset(Path(str(dist.locate_file(f))).resolve() for f in dist.files or ())


def _turboquant_module_origin() -> Path | None:
    """Where ``import turboquant_mlx`` would load from, found without importing it.

    ``find_spec`` on a top-level name consults the finders only; it runs no package code.
    """
    try:
        spec = importlib.util.find_spec("turboquant_mlx")
    except (ImportError, ValueError):
        return None
    if spec is None or spec.origin is None:
        return None
    return Path(spec.origin).resolve()


def _turboquant_installed() -> bool:
    """Whether any ``turboquant-mlx`` distribution is installed (right or wrong one)."""
    try:
        importlib.metadata.distribution("turboquant-mlx")
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def _canonical_source_url(url: object) -> str:
    return str(url).strip().rstrip("/").removesuffix(".git").lower()


def _import_turboquant() -> types.ModuleType:
    """Import ``turboquant_mlx`` after two checks that run no package code.

    The PyPI name is an unrelated squatter whose import would run its code, so BEFORE importing:
    the install record (``direct_url.json``) must be a VCS install from arozanov/turboquant-mlx,
    and the module ``import turboquant_mlx`` would load must be one of that distribution's own
    files (not another package or a local ``turboquant_mlx/`` directory earlier on
    ``sys.path``). This guards against the squatter and accidental shadowing; it does not
    verify the source code. Any commit of that repository is accepted here; a commit other
    than the pinned one is measured with a report note (see ``_pin_mismatch_note``).
    """
    raw = _turboquant_direct_url()
    info: object = None
    if raw:
        try:
            info = json.loads(raw)
        except json.JSONDecodeError:
            info = None
    vcs = info.get("vcs_info") if isinstance(info, dict) else None
    url = info.get("url") if isinstance(info, dict) else None
    if not (isinstance(vcs, dict) and _canonical_source_url(url) == _TURBOQUANT_SOURCE_URL):
        if not _turboquant_installed():
            raise MethodUnavailableError(
                f"turboquant_mlx is not installed. Install the pinned port: {TURBOQUANT_INSTALL_HINT}"
            )
        raise MethodUnavailableError(
            "turboquant-mlx is not installed from the arozanov/turboquant-mlx git repository "
            "(the PyPI package of that name is an unrelated squatter, so it was not "
            "imported). Only an https git install of github.com/arozanov/turboquant-mlx is "
            "accepted (a commit other than the pinned one is measured with a report note); "
            "editable, ssh and fork installs are refused on purpose. Install the pinned "
            f"port: {TURBOQUANT_INSTALL_HINT}"
        )
    origin = _turboquant_module_origin()
    if origin is None:
        raise MethodUnavailableError(
            f"turboquant_mlx is not installed. Install the pinned port: {TURBOQUANT_INSTALL_HINT}"
        )
    if origin not in _turboquant_distribution_files():
        raise MethodUnavailableError(
            f"turboquant_mlx resolves to {origin}, which is not a file of the installed "
            "turboquant-mlx distribution (another package or a local turboquant_mlx/ directory "
            "shadows it), so it was not imported. Remove the shadowing module or run from "
            f"another directory; the pinned port installs with: {TURBOQUANT_INSTALL_HINT}"
        )
    try:
        import turboquant_mlx
    except ImportError as exc:
        raise MethodUnavailableError(
            f"turboquant_mlx is not installed. Install the pinned port: {TURBOQUANT_INSTALL_HINT}"
        ) from exc
    return turboquant_mlx  # type: ignore[no-any-return]


def _pin_mismatch_note(prefix: str) -> str | None:
    """The report warning when the installed port commit is not the pinned one; else None."""
    commit = _installed_commit()
    if commit == TURBOQUANT_PINNED_COMMIT:
        return None
    return (
        f"{prefix}: installed commit {commit} is not the pinned {TURBOQUANT_PINNED_COMMIT}; "
        "numbers may not reproduce the committed sample."
    )


def _installed_commit() -> str:
    raw = _turboquant_direct_url()
    if not raw:
        return "unknown"
    try:
        info = json.loads(raw)
    except json.JSONDecodeError:
        return "unknown"
    vcs = info.get("vcs_info") if isinstance(info, dict) else None
    commit = vcs.get("commit_id") if isinstance(vcs, dict) else None
    return commit if isinstance(commit, str) and commit else "unknown"


@dataclass(frozen=True, slots=True)
class TurboQuantKVMethod:
    """arozanov/turboquant-mlx's uniform-bit ``TurboQuantKVCache`` (dequantize-on-fetch path).

    Install: ``TURBOQUANT_INSTALL_HINT``. Never ``pip install turboquant-mlx`` by name — the PyPI
    package of that name is an unrelated squatter.
    """

    bits: int
    seed: int = TURBOQUANT_DEFAULT_SEED

    def __post_init__(self) -> None:
        """Reject bit widths the port does not implement, and a non-positive rotation seed."""
        if self.bits not in _TURBOQUANT_BITS:
            raise CompareConfigError(f"turboquant supports bits 2/3/4, got bits={self.bits}")
        if self.seed < 1:
            raise CompareConfigError(f"turboquant seed must be >= 1, got seed={self.seed}")

    def validate_before_load(self) -> None:
        """Every parameter is already validated at construction."""

    def ensure_available(self) -> None:
        """Import the port and verify its API shape (no kernels run); raise MethodUnavailableError."""
        self._cache_cls()

    @property
    def name(self) -> str:
        """``'turboquant'``."""
        return "turboquant"

    @property
    def label(self) -> str:
        """``'turboquant:bits'``, plus ``':seed'`` only when the seed is not the port's default."""
        base = f"turboquant:{self.bits}"
        return base if self.seed == TURBOQUANT_DEFAULT_SEED else f"{base}:{self.seed}"

    @property
    def params(self) -> dict[str, int]:
        """``{"bits", "seed"}``."""
        return {"bits": self.bits, "seed": self.seed}

    def check(
        self, *, head_dim: int | None, model_type: str, v_dim: int | None = None
    ) -> list[str]:
        """The head_dim gate (see :func:`_gate_turboquant_head_dim`); no warnings.

        K (``head_dim``) and V (``v_dim``) both run through the kernels, so both widths are
        gated when they differ; ``v_dim=None`` means V = K.
        """
        for width, width_name in _gated_widths(head_dim, v_dim):
            _gate_turboquant_head_dim(width, model_type=model_type, width_name=width_name)
        return []

    def _cache_cls(self) -> type:
        """Import the port and verify its API shape; raise MethodUnavailableError with the pin."""
        turboquant_mlx = _import_turboquant()
        try:
            from turboquant_mlx.cache import TurboQuantKVCache
        except ImportError as exc:
            raise MethodUnavailableError(
                "the installed `turboquant_mlx` has no `cache` module — this is the PyPI "
                "`turboquant-mlx` squatter, not the arozanov port. Uninstall it and run: "
                f"{TURBOQUANT_INSTALL_HINT}"
            ) from exc
        if not hasattr(turboquant_mlx, "__version__"):
            raise MethodUnavailableError(
                f"turboquant_mlx has no __version__; expected the port at {TURBOQUANT_PINNED_COMMIT}."
            )
        inst = TurboQuantKVCache()
        missing = [a for a in _TURBOQUANT_REQUIRED if not hasattr(inst, a)]
        if missing:
            raise MethodUnavailableError(
                f"TurboQuantKVCache is missing {missing}; expected the port at "
                f"{TURBOQUANT_PINNED_COMMIT} ({TURBOQUANT_INSTALL_HINT})."
            )
        if hasattr(inst, "bits"):
            raise MethodUnavailableError(
                "TurboQuantKVCache exposes `bits`, which would route it through mlx-lm's quantized "
                "attention instead of standard SDPA; the measured path would no longer be the "
                f"quantizer alone. Expected the port at {TURBOQUANT_PINNED_COMMIT}."
            )
        return TurboQuantKVCache  # type: ignore[no-any-return]

    def _new(self, cls: type) -> object:
        return cls(
            bits=self.bits, seed=self.seed, fused=False, v_only=False, sparse_v_threshold=None
        )

    def probe_capability(self, empty_cache: list[object]) -> None:
        """Every layer must be a plain mlx-lm ``KVCache``; then run and EVALUATE the contract.

        The contract feeds 8 tokens through a throwaway cache and forces the graph, so a Metal
        compile/dispatch failure surfaces here as MethodUnavailableError instead of mid-run
        (where ``guard()`` is a no-op for this method). Costs one JIT per process (~50 ms),
        then well under a millisecond per call. Also proves the trim contract on both halves
        (the basis of the 2.3x memory note): the port must actually populate the dequantized
        working buffers after ``update_and_fetch``, and ``trim(0)`` must then release them. A
        port whose trim leaves them resident would silently make ``convert_prefix`` retain
        full-precision working copies of the prefix past the boundary; a port that never
        populates them in the first place would make that same memory note groundless.
        """
        _require_plain_kv_cache(empty_cache, "TurboQuant-MLX")
        cls = self._cache_cls()
        probe = self._new(cls)
        try:
            probe.update_and_fetch(mx.zeros((1, 1, 8, 64)), mx.zeros((1, 1, 8, 64)))  # type: ignore[attr-defined]
            mx.eval(probe.state)  # type: ignore[attr-defined]
        except Exception as exc:
            raise MethodUnavailableError(
                f"TurboQuantKVCache failed to execute its kernels: {exc}; expected the port at "
                f"{TURBOQUANT_PINNED_COMMIT}."
            ) from exc
        expected = self.bytes_per_token(n_layers=1, n_kv_heads=1, head_dim=64) * 8
        got_offset = getattr(probe, "offset", None)
        got_bytes = stored_state_bytes([probe])
        if got_offset != 8 or got_bytes != expected:
            raise MethodUnavailableError(
                f"TurboQuantKVCache behaviour differs from the pinned port (offset {got_offset} != 8 "
                f"or stored bytes {got_bytes} != {expected}); expected {TURBOQUANT_PINNED_COMMIT}."
            )
        for attr in ("_k_deq_buf", "_v_deq_buf"):
            if getattr(probe, attr, None) is None:
                raise MethodUnavailableError(
                    f"TurboQuantKVCache has no populated {attr} after update_and_fetch; "
                    f"expected the port at {TURBOQUANT_PINNED_COMMIT}."
                )
        probe.trim(0)  # type: ignore[attr-defined]
        if (
            getattr(probe, "_k_deq_buf", None) is not None
            or getattr(probe, "_v_deq_buf", None) is not None
        ):
            raise MethodUnavailableError(
                "TurboQuantKVCache.trim(0) did not release the dequantized working buffers; "
                f"expected the port at {TURBOQUANT_PINNED_COMMIT}."
            )

    def make_cache(self, *, n_layers: int) -> list[object]:
        """Fresh uniform-bit caches with every knob pinned (fused/v_only off, no sparse V)."""
        cls = self._cache_cls()
        return [self._new(cls) for _ in range(n_layers)]

    def convert_prefix(self, fp_cache: list[object]) -> list[object]:
        """Replay each layer's stored full-precision prefix through a fresh cache, then trim.

        Only the stored tokens are replayed, never the unused tail of the buffer. ``trim(0)`` drops
        the dequantized working buffers the port retains after ``update_and_fetch`` (otherwise a
        step-padded fp16 copy of the prefix stays resident per layer and short segments take a
        different, fp16-output kernel). One batched eval for all layers, as kv.py does.
        """
        cls = self._cache_cls()
        return _replay_prefix(fp_cache, lambda: self._new(cls), trim=True)

    def guard(self) -> AbstractContextManager[None]:
        """No known crash to translate."""
        return nullcontext()

    def bytes_per_token(
        self, *, n_layers: int, n_kv_heads: int, head_dim: int, v_dim: int | None = None
    ) -> int:
        """Analytic stored bytes (see :func:`turboquant_bytes_per_token`); gates geometry too.

        K is ``head_dim`` wide and V is ``v_dim`` wide; ``v_dim=None`` means V = K.
        """
        return turboquant_bytes_per_token(
            n_layers=n_layers,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            bits=self.bits,
            v_dim=v_dim,
        )

    def working_set_bytes(
        self,
        *,
        window: int,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        dtype_bytes: int,
        v_dim: int | None = None,
    ) -> int:
        """Prefill's ``all_k``+``all_v`` transients plus the two retained step-padded dequant buffers.

        Four buffers, each shaped ``(n_layers, n_kv_heads, step-256-padded window, head_dim)`` at
        ``dtype_bytes``: the prefill forward's full-window dequantized K and V (transient, freed
        after the forward), plus the ``_k_deq_buf``/``_v_deq_buf`` working copies the port retains
        after ``update_and_fetch`` (see :meth:`probe_capability`'s trim-release contract).

        The two K buffers are ``head_dim`` wide and the two V buffers ``v_dim`` wide;
        ``v_dim=None`` means V = K.
        """
        padded_window = _step_padded_window(window)
        v_width = head_dim if v_dim is None else v_dim
        return 2 * n_layers * n_kv_heads * padded_window * (head_dim + v_width) * dtype_bytes

    def measured_bytes(self, cache: list[object]) -> int:
        """Trimmed stored bytes (see :func:`stored_state_bytes`)."""
        return stored_state_bytes(cache)

    def provenance(self) -> dict[str, str]:
        """Package / module versions, installed vs pinned commit, seeds and pinned knobs."""
        turboquant_mlx = _import_turboquant()

        return {
            "package": "turboquant-mlx",
            "dist_version": _turboquant_dist_version(),
            "module_version": str(getattr(turboquant_mlx, "__version__", "unknown")),
            "commit": _installed_commit(),
            "pinned_commit": TURBOQUANT_PINNED_COMMIT,
            "k_seed": str(self.seed),
            "v_seed": str(self.seed + 1),
            "fused": "false",
            "v_only": "false",
            "sparse_v_threshold": "none",
        }

    def report_warnings(self) -> list[str]:
        """The numerics/scope/memory note, plus a pin-mismatch warning when the commit differs."""
        notes = [
            "turboquant: the quantized run dequantizes on fetch and rides standard SDPA in prefill "
            "(the port's fused kernel is decode-only and not exercised), so drift measures the "
            "quantizer round-trip only, while stock bundles quantizer + quantized-attention "
            "numerics; uniform-bit cache at the port's default seed — its V-only configuration is "
            "measured separately (`turboquant-vonly`); its layer-adaptive configuration is not — "
            "and its `make_adaptive_cache` silently ignores the documented `k_bits`/`v_bits` "
            "parameters at the pinned commit; resident memory in this path is the stored bytes "
            "plus two full-precision working copies — roughly 2.3x an fp16 cache on Llama-3.2-1B "
            "geometry, derived from the port's retained dequantization buffers — so peak memory "
            "does not show the compression."
        ]
        mismatch = _pin_mismatch_note("turboquant")
        if mismatch is not None:
            notes.append(mismatch)
        return notes


@dataclass(frozen=True, slots=True)
class TurboQuantVOnlyKVMethod:
    """arozanov/turboquant-mlx's ``VOnlyTurboQuantCache`` — fp16 K, TurboQuant-compressed V only.

    K stays in a plain fp16 KVCache (standard SDPA); only V is quantized-and-dequantized on
    fetch. The port's own inner cache still stores a full fp16 copy of V as a side effect of
    reusing ``KVCache`` for K (see :meth:`report_warnings`) — so this method's stored bytes can
    exceed a plain fp16 cache's, even though V itself compresses. Install: see
    ``TURBOQUANT_INSTALL_HINT``.
    """

    v_bits: int
    seed: int = TURBOQUANT_DEFAULT_SEED

    def __post_init__(self) -> None:
        """Reject V bit widths the port does not implement, and a non-positive rotation seed."""
        if self.v_bits not in _TURBOQUANT_BITS:
            raise CompareConfigError(
                f"turboquant-vonly supports v_bits 2/3/4, got v_bits={self.v_bits}"
            )
        if self.seed < 1:
            raise CompareConfigError(f"turboquant-vonly seed must be >= 1, got seed={self.seed}")

    def validate_before_load(self) -> None:
        """Every parameter is already validated at construction."""

    def ensure_available(self) -> None:
        """Import the port and verify its V-only API shape (no kernels run)."""
        self._cache_cls()

    @property
    def name(self) -> str:
        """``'turboquant-vonly'``."""
        return "turboquant-vonly"

    @property
    def label(self) -> str:
        """``'turboquant-vonly:v_bits'``, plus ``':seed'`` when the seed is not the default."""
        base = f"turboquant-vonly:{self.v_bits}"
        return base if self.seed == TURBOQUANT_DEFAULT_SEED else f"{base}:{self.seed}"

    @property
    def params(self) -> dict[str, int]:
        """``{"v_bits", "seed"}``."""
        return {"v_bits": self.v_bits, "seed": self.seed}

    def check(
        self, *, head_dim: int | None, model_type: str, v_dim: int | None = None
    ) -> list[str]:
        """The head_dim gate (see :func:`_gate_turboquant_head_dim`); no warnings.

        The V path still runs the port's fused Metal kernels, so the same power-of-two/<=256
        constraint applies even though K stays in plain fp16.

        Only the value width is gated: ``v_dim`` when given, else ``head_dim`` (V = K). The key
        width never meets a kernel.
        """
        width, width_name = _gated_widths(head_dim, v_dim)[-1]
        _gate_turboquant_head_dim(width, model_type=model_type, width_name=width_name)
        return []

    def _cache_cls(self) -> type:
        """Import the port and verify its V-only API shape; raise MethodUnavailableError with the pin."""
        turboquant_mlx = _import_turboquant()
        try:
            from turboquant_mlx.v_only_cache import VOnlyTurboQuantCache
        except ImportError as exc:
            raise MethodUnavailableError(
                "the installed `turboquant_mlx` has no `v_only_cache` module — this is the PyPI "
                "`turboquant-mlx` squatter, not the arozanov port, or a pinned commit predating "
                f"V-only support. Uninstall it and run: {TURBOQUANT_INSTALL_HINT}"
            ) from exc
        if not hasattr(turboquant_mlx, "__version__"):
            raise MethodUnavailableError(
                f"turboquant_mlx has no __version__; expected the port at {TURBOQUANT_PINNED_COMMIT}."
            )
        # Class-level (descriptor) presence, not instance-level: with mlx-lm 0.31.3,
        # VOnlyTurboQuantCache.state is a property that RAISES on a fresh/empty instance (it
        # reads the inner plain KVCache's `state`, which dereferences `.keys.shape` while `keys`
        # is still None before the first update_and_fetch). hasattr(instance, attr) swallows that
        # AttributeError as "attribute absent" and misreports the genuine port as missing `state`.
        # hasattr(cls, attr) reads the property descriptor off the class without invoking its
        # getter, so it survives a raising property. Behavioral verification of the FILLED
        # cache still happens below, via the 8-token probe (which fills before reading state).
        missing = [a for a in _TURBOQUANT_REQUIRED if not hasattr(VOnlyTurboQuantCache, a)]
        if missing:
            raise MethodUnavailableError(
                f"VOnlyTurboQuantCache is missing {missing}; expected the port at "
                f"{TURBOQUANT_PINNED_COMMIT} ({TURBOQUANT_INSTALL_HINT})."
            )
        inst = VOnlyTurboQuantCache()
        if hasattr(inst, "bits"):
            raise MethodUnavailableError(
                "VOnlyTurboQuantCache exposes `bits`, which would route it through mlx-lm's "
                "quantized attention instead of standard SDPA; the measured path would no longer "
                f"be the quantizer alone. Expected the port at {TURBOQUANT_PINNED_COMMIT}."
            )
        return VOnlyTurboQuantCache  # type: ignore[no-any-return]

    def _new(self, cls: type) -> object:
        return cls(bits=self.v_bits, seed=self.seed)

    def probe_capability(self, empty_cache: list[object]) -> None:
        """Every layer must be a plain mlx-lm ``KVCache``; then run and EVALUATE the V contract.

        Mirrors :meth:`TurboQuantKVMethod.probe_capability`'s 8-token contract, but the port's V
        dequant working buffer lives one level down at ``probe._v_tq._v_deq_buf`` (the inner
        ``TurboQuantKVCache`` instance the V-only wrapper delegates V storage to).
        """
        _require_plain_kv_cache(empty_cache, "TurboQuant-MLX V-only")
        cls = self._cache_cls()
        probe = self._new(cls)
        try:
            # fp16, not the fp32 mx.zeros default: the real port's inner plain KVCache stores
            # K (and the unused duplicate V) in whatever dtype it's fed, and bytes_per_token's
            # fp16 assumption (a real forward's activation dtype) only holds if the contract
            # probe itself feeds fp16 -- an fp32 probe silently doubles that portion of the
            # stored bytes and desyncs from the analytic formula below.
            # K and V differ, so a `state` with either in the wrong place is seen below.
            keys = mx.full((1, 1, 8, 64), 1.0, dtype=mx.float16)
            values = mx.full((1, 1, 8, 64), 2.0, dtype=mx.float16)
            probe.update_and_fetch(keys, values)  # type: ignore[attr-defined]
            mx.eval(probe.state)  # type: ignore[attr-defined]
        except Exception as exc:
            raise MethodUnavailableError(
                f"VOnlyTurboQuantCache failed to execute its kernels: {exc}; expected the port at "
                f"{TURBOQUANT_PINNED_COMMIT}."
            ) from exc
        for part in ("_k_cache", "_v_tq"):
            if getattr(probe, part, None) is None:
                raise MethodUnavailableError(
                    f"VOnlyTurboQuantCache has no {part} after update_and_fetch; "
                    f"expected the port at {TURBOQUANT_PINNED_COMMIT}."
                )
        k_cache, v_tq = probe._k_cache, probe._v_tq  # type: ignore[attr-defined]
        try:
            arrays = list(_iter_arrays(probe.state))  # type: ignore[attr-defined]
            filled = [(a.shape, a.dtype) for a in arrays]
            packed_v = [(a.shape, a.dtype) for a in _iter_arrays(v_tq.state)]
            got_bytes = self.measured_bytes([probe])
            kv_in_place = all(
                mx.array_equal(a[..., :8, :], side[..., :8, :])
                for a, side in zip(arrays, (k_cache.keys, k_cache.values), strict=False)
            )
        except Exception as exc:
            raise MethodUnavailableError(
                f"cannot read what VOnlyTurboQuantCache stored after update_and_fetch: {exc}; "
                f"expected the port at {TURBOQUANT_PINNED_COMMIT}."
            ) from exc
        # Arrays only, and no byte count: the K part of `state` is mlx-lm's own, which on 0.32.2
        # also holds the offset as an int and pads K and V to 256 tokens.
        if len(filled) != 4 or not kv_in_place or filled[-2:] != packed_v:
            raise MethodUnavailableError(
                "VOnlyTurboQuantCache `state` does not hold K, V, packed V and norms after "
                f"update_and_fetch (got {filled}); expected the port at {TURBOQUANT_PINNED_COMMIT}."
            )
        expected = self.bytes_per_token(n_layers=1, n_kv_heads=1, head_dim=64) * 8
        got_offset = getattr(probe, "offset", None)
        if got_offset != 8 or got_bytes != expected:
            raise MethodUnavailableError(
                f"VOnlyTurboQuantCache behaviour differs from the pinned port (offset {got_offset} "
                f"!= 8 or stored bytes {got_bytes} != {expected}); expected {TURBOQUANT_PINNED_COMMIT}."
            )
        if getattr(v_tq, "_v_deq_buf", None) is None:
            raise MethodUnavailableError(
                "VOnlyTurboQuantCache has no populated _v_tq._v_deq_buf after update_and_fetch; "
                f"expected the port at {TURBOQUANT_PINNED_COMMIT}."
            )
        probe.trim(0)  # type: ignore[attr-defined]
        if getattr(v_tq, "_v_deq_buf", None) is not None:
            raise MethodUnavailableError(
                "VOnlyTurboQuantCache.trim(0) did not release the V dequantized working buffer; "
                f"expected the port at {TURBOQUANT_PINNED_COMMIT}."
            )

    def make_cache(self, *, n_layers: int) -> list[object]:
        """Fresh V-only caches; buffered mode always (``no_v_buffer`` is never passed)."""
        cls = self._cache_cls()
        return [self._new(cls) for _ in range(n_layers)]

    def convert_prefix(self, fp_cache: list[object]) -> list[object]:
        """Replay each layer's stored full-precision prefix through a fresh V-only cache, then trim.

        Only the stored tokens are replayed, never the unused tail of the buffer. ``trim(0)`` drops
        the V dequantized working buffer the port retains after ``update_and_fetch``. One batched
        eval for all layers, as :meth:`TurboQuantKVMethod.convert_prefix` does.
        """
        cls = self._cache_cls()
        return _replay_prefix(fp_cache, lambda: self._new(cls), trim=True)

    def guard(self) -> AbstractContextManager[None]:
        """No known crash to translate."""
        return nullcontext()

    def bytes_per_token(
        self, *, n_layers: int, n_kv_heads: int, head_dim: int, v_dim: int | None = None
    ) -> int:
        """fp16 K + fp16 V (the port's unused duplicate) + packed V + fp32 norms, every layer.

        Source-verified against the pinned port (``v_only_cache.py``): ``update_and_fetch`` feeds
        BOTH tensors to the inner plain ``KVCache`` used for K storage, so ``state`` is four
        arrays, not two — this is what makes the method's stored bytes exceed a plain fp16 cache
        at low V bit-widths (see :meth:`report_warnings`).

        K is ``head_dim`` wide and V is ``v_dim`` wide; ``v_dim=None`` means V = K.
        """
        v_width = head_dim if v_dim is None else v_dim
        packed = _packed_dim(v_width, self.v_bits) * 4 + 4
        return n_layers * n_kv_heads * (head_dim + v_width) * 2 + packed * n_kv_heads * n_layers

    def working_set_bytes(
        self,
        *,
        window: int,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        dtype_bytes: int,
        v_dim: int | None = None,
    ) -> int:
        """Just the V half of :meth:`TurboQuantKVMethod.working_set_bytes` — K stays plain fp16.

        Only V's prefill transient plus its one retained ``_v_deq_buf`` working copy count;
        same step-256-padded buffer shape as the full-cache port, halved.

        The buffers are ``v_dim`` wide; ``v_dim=None`` means V = K (``head_dim``).
        """
        padded_window = _step_padded_window(window)
        v_width = head_dim if v_dim is None else v_dim
        return 2 * n_layers * n_kv_heads * padded_window * v_width * dtype_bytes

    def measured_bytes(self, cache: list[object]) -> int:
        """Stored bytes of each layer's two parts: the plain K cache and the packed V cache.

        The port's ``state`` joins both, and the K part can include unused buffer space there.
        """
        return stored_state_bytes(
            [part for layer in cache for part in (layer._k_cache, layer._v_tq)]  # type: ignore[attr-defined]
        )

    def provenance(self) -> dict[str, str]:
        """Package / module versions, installed vs pinned commit, and the port's V seed.

        No ``k_seed``: K stays fp16 and is never quantized. ``v_seed`` is ``seed + 1`` — the
        port's inner ``TurboQuantKVCache`` seeds its V quantizer at ``seed + 1`` unconditionally,
        the same offset :attr:`TurboQuantKVMethod.provenance` records.
        """
        turboquant_mlx = _import_turboquant()

        return {
            "package": "turboquant-mlx",
            "dist_version": _turboquant_dist_version(),
            "module_version": str(getattr(turboquant_mlx, "__version__", "unknown")),
            "commit": _installed_commit(),
            "pinned_commit": TURBOQUANT_PINNED_COMMIT,
            "v_seed": str(self.seed + 1),
            "no_v_buffer": "false",
        }

    def report_warnings(self) -> list[str]:
        """The numerics-path note, the duplicate-storage note, plus a pin-mismatch warning."""
        notes = [
            "turboquant-vonly: K stays fp16 and rides standard SDPA; only V is "
            "quantized-and-dequantized on fetch, so drift measures the V quantizer round-trip "
            "only, at the port's default seed.",
            "turboquant-vonly: the pinned port stores an unused fp16 copy of V in its inner "
            "KVCache, so stored bytes EXCEED a plain fp16 cache — the V-only value at this "
            "commit is V-compression quality, not memory.",
        ]
        mismatch = _pin_mismatch_note("turboquant-vonly")
        if mismatch is not None:
            notes.append(mismatch)
        return notes


@dataclass(frozen=True, slots=True)
class AffineKVMethod:
    """Per-tensor asymmetric affine quantization, measured quantizer-only.

    K and V each carry their own bit-width (shared group size, default 64 — the layout of
    the only known runtime, the ``arozanov/mlx-lm`` ``feature/turboquant-kv-cache`` fork's
    ``MixedQuantKVCache``). No shipped mlx-lm executes this config: the probe dequantizes
    on fetch and rides standard SDPA, so the number is quantizer fidelity for a
    hypothetical deployment, and every report says so.
    """

    k_bits: int
    v_bits: int
    group_size: int = 64

    def __post_init__(self) -> None:
        """Reject bit widths outside mx.quantize's set and a non-positive group size."""
        for side, bits in (("k_bits", self.k_bits), ("v_bits", self.v_bits)):
            if bits not in _STOCK_BITS:
                raise CompareConfigError(
                    f"unsupported {side}={bits}; MLX affine supports 2/3/4/6/8."
                )
        if self.group_size not in SUPPORTED_GROUP_SIZES:
            raise CompareConfigError(
                f"unsupported group_size={self.group_size}; MLX affine supports "
                f"{'/'.join(str(g) for g in SUPPORTED_GROUP_SIZES)}."
            )

    def validate_before_load(self) -> None:
        """Every parameter is already validated at construction."""

    def ensure_available(self) -> None:
        """Nothing to install: plain ``mx.quantize``."""

    @property
    def name(self) -> str:
        """``'affine'``."""
        return "affine"

    @property
    def label(self) -> str:
        """``'affine:k:v'``, plus ``':group'`` only when the group size is not the 64 default."""
        base = f"affine:{self.k_bits}:{self.v_bits}"
        return base if self.group_size == 64 else f"{base}:{self.group_size}"

    @property
    def params(self) -> dict[str, int]:
        """``{"k_bits", "v_bits", "group_size"}``."""
        return {"k_bits": self.k_bits, "v_bits": self.v_bits, "group_size": self.group_size}

    def check(
        self, *, head_dim: int | None, model_type: str, v_dim: int | None = None
    ) -> list[str]:
        """Pure pre-flight: the head_dim % group_size gate plain mx.quantize actually has.

        K (``head_dim``) and V (``v_dim``) are quantized separately, so the group size must
        divide both when they differ; ``v_dim=None`` means V = K.
        """
        for width, width_name in _gated_widths(head_dim, v_dim):
            if width is not None and width % self.group_size != 0:
                raise CacheNotQuantizableError(
                    f"group_size={self.group_size} does not divide the model's KV "
                    f"{width_name}={width}; choose a group size that divides {width}."
                )
        if head_dim is None:
            return [
                f"head_dim/group_size compatibility unverified for {model_type!r}; "
                "relying on MLX to surface a mismatch at first use."
            ]
        return []

    def probe_capability(self, empty_cache: list[object]) -> None:
        """Require plain per-layer KVCache — the same shape every other method replaces."""
        _require_plain_kv_cache(empty_cache, "the affine method")

    def make_cache(self, *, n_layers: int) -> list[object]:
        """Fresh per-layer affine caches."""
        return [
            _AffineCache(k_bits=self.k_bits, v_bits=self.v_bits, group_size=self.group_size)
            for _ in range(n_layers)
        ]

    def convert_prefix(self, fp_cache: list[object]) -> list[object]:
        """Quantize each layer's stored fp prefix into a fresh affine cache; one batched eval."""
        return _replay_prefix(
            fp_cache,
            lambda: _AffineCache(
                k_bits=self.k_bits, v_bits=self.v_bits, group_size=self.group_size
            ),
            trim=False,
        )

    def guard(self) -> AbstractContextManager[None]:
        """No known crash to translate."""
        return nullcontext()

    def bytes_per_token(
        self, *, n_layers: int, n_kv_heads: int, head_dim: int, v_dim: int | None = None
    ) -> int:
        """Per side: elements x (bits/8 + 4/group); sum the sides, round once.

        K is ``head_dim`` wide at ``k_bits`` and V is ``v_dim`` wide at ``v_bits``;
        ``v_dim=None`` means V = K.
        """
        v_width = head_dim if v_dim is None else v_dim
        k_side = n_layers * n_kv_heads * head_dim * (self.k_bits / 8 + 4 / self.group_size)
        v_side = n_layers * n_kv_heads * v_width * (self.v_bits / 8 + 4 / self.group_size)
        return round(k_side + v_side)

    def working_set_bytes(
        self,
        *,
        window: int,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        dtype_bytes: int,
        v_dim: int | None = None,
    ) -> int:
        """K+V dequantized-on-fetch transients at the exact window — ``mx.dequantize`` pads nothing.

        K is ``head_dim`` wide and V is ``v_dim`` wide; ``v_dim=None`` means V = K.
        """
        v_width = head_dim if v_dim is None else v_dim
        return n_layers * n_kv_heads * window * (head_dim + v_width) * dtype_bytes

    def measured_bytes(self, cache: list[object]) -> int:
        """Trimmed stored bytes (see :func:`stored_state_bytes`)."""
        return stored_state_bytes(cache)

    def provenance(self) -> dict[str, str]:
        """The quantizer package plus the only known (fork) runtime for this layout."""
        return {
            "package": "mlx",
            "version": importlib.metadata.version("mlx"),
            "k_bits": str(self.k_bits),
            "v_bits": str(self.v_bits),
            "group_size": str(self.group_size),
            "known_runtime": (
                "arozanov/mlx-lm@feature/turboquant-kv-cache (MixedQuantKVCache, "
                "mlx-lm 0.31.3) — not upstream mlx-lm"
            ),
        }

    def report_warnings(self) -> list[str]:
        """The hypothetical-deployment note every affine report must carry."""
        return [
            "affine: per-tensor asymmetric bits have no shipped runtime — upstream mlx-lm's "
            "QuantizedKVCache is symmetric; the only known implementation is an idle mlx-lm "
            "fork. The probe dequantizes on fetch and rides standard SDPA, so this drift is "
            "the quantizer round-trip only, for a hypothetical deployment."
        ]


def _positive_ints(parts: list[str], *, spec: str, expected: str, example: str) -> list[int]:
    if not parts or not all(p.isascii() and p.isdigit() and int(p) > 0 for p in parts):
        raise CompareConfigError(f"method spec {spec!r} must be {expected} (e.g. {example}).")
    return [int(p) for p in parts]


def parse_method_spec(spec: str) -> KVCacheMethod:
    """Parse ``'4:64'`` | ``'stock:4:64'`` | ``'turboquant:bits[:seed]'`` | ``'affine:k:v[:group]'``.

    A bare ``bits:group_size`` is stock (backward-compatible). Raises CompareConfigError
    (a ValueError) on anything malformed; every message starts ``method spec '<spec>'`` so the
    caller can prefix the flag it came from. The parser enumerates the shipped methods by
    hand; ``METHODS`` is the CLI's choices list, not a registry (a plugin registry is
    future work).
    """
    parts = spec.split(":")
    if parts and parts[0].isdigit():
        parts = ["stock", *parts]
    name, *args = parts
    try:
        return _build_method(spec, name, args)
    except CompareConfigError as exc:
        if str(exc).startswith(f"method spec {spec!r}"):
            raise
        raise CompareConfigError(f"method spec {spec!r}: {exc}") from exc


def _build_method(spec: str, name: str, args: list[str]) -> KVCacheMethod:
    if name == "stock":
        if len(args) != 2:
            raise CompareConfigError(f"method spec {spec!r} must be 'bits:group_size' (e.g. 4:64).")
        bits, gs = _positive_ints(args, spec=spec, expected="'bits:group_size'", example="4:64")
        return StockKVMethod(bits=bits, group_size=gs)
    if name == "turboquant":
        if len(args) not in (1, 2):
            raise CompareConfigError(
                f"method spec {spec!r} must be 'turboquant:bits' or 'turboquant:bits:seed'."
            )
        nums = _positive_ints(
            args, spec=spec, expected="'turboquant:bits[:seed]'", example="turboquant:4"
        )
        seed = nums[1] if len(nums) == 2 else TURBOQUANT_DEFAULT_SEED
        return TurboQuantKVMethod(bits=nums[0], seed=seed)
    if name == "turboquant-vonly":
        if len(args) not in (1, 2):
            raise CompareConfigError(
                f"method spec {spec!r} must be 'turboquant-vonly:v_bits' or "
                "'turboquant-vonly:v_bits:seed'."
            )
        nums = _positive_ints(
            args,
            spec=spec,
            expected="'turboquant-vonly:v_bits[:seed]'",
            example="turboquant-vonly:3",
        )
        seed = nums[1] if len(nums) == 2 else TURBOQUANT_DEFAULT_SEED
        return TurboQuantVOnlyKVMethod(v_bits=nums[0], seed=seed)
    if name == "affine":
        if len(args) not in (2, 3):
            raise CompareConfigError(
                f"method spec {spec!r} must be 'affine:k_bits:v_bits[:group_size]' "
                "(e.g. affine:8:4)."
            )
        nums = _positive_ints(
            args, spec=spec, expected="'affine:k_bits:v_bits[:group_size]'", example="affine:8:4"
        )
        gs = nums[2] if len(nums) == 3 else 64
        return AffineKVMethod(k_bits=nums[0], v_bits=nums[1], group_size=gs)
    raise CompareConfigError(
        f"method spec {spec!r}: unknown method {name!r}; known: {sorted(METHODS)}."
    )


METHODS: dict[str, type] = {
    "stock": StockKVMethod,
    "turboquant": TurboQuantKVMethod,
    "affine": AffineKVMethod,
    "turboquant-vonly": TurboQuantVOnlyKVMethod,
}
