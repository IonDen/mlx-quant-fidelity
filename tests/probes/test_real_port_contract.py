"""The pinned TurboQuant port against the installed mlx-lm: real port, real caches, no model.

Skipped when the port is absent or not at the pinned commit.
"""

import mlx.core as mx
import pytest
from mlx_lm.models.cache import KVCache
from tests.probes.port_skip import port_or_skip

from mlx_quant_fidelity.probes.kv_methods import TurboQuantKVMethod, TurboQuantVOnlyKVMethod


@pytest.mark.parametrize(
    "method",
    [TurboQuantKVMethod(bits=4), TurboQuantVOnlyKVMethod(v_bits=4)],
    ids=["uniform", "vonly"],
)
def test_the_pinned_port_passes_its_capability_probe(method):
    """Bug: the byte check counts the unused tail of the V-only port's inner KVCache, so the
    probe refuses the pinned port (65824 bytes against 2336) on an mlx-lm whose `state` is
    not cut to the stored tokens."""
    port_or_skip(method)
    method.probe_capability([KVCache()])


def _filled_prefix(n):
    """A real full-precision cache holding ``n`` random float16 tokens (8 heads, 64 wide)."""
    k = mx.random.normal((1, 8, n, 64), key=mx.random.key(0)).astype(mx.float16)
    v = mx.random.normal((1, 8, n, 64), key=mx.random.key(1)).astype(mx.float16)
    cache = KVCache()
    cache.update_and_fetch(k, v)
    return cache


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        (TurboQuantKVMethod(bits=4), 172_800),  # 36 B * 2 sides * 8 heads * 300 tokens
        (TurboQuantVOnlyKVMethod(v_bits=4), 700_800),  # (64 * 2 * 2 + 36) B * 8 * 300
    ],
    ids=["uniform", "vonly"],
)
def test_the_port_replays_a_prefix_of_300_tokens(method, expected):
    """Bug: the replay feeds the padded buffer, or the byte count includes it."""
    port_or_skip(method)
    (new,) = method.convert_prefix([_filled_prefix(300)])
    assert new.offset == 300
    assert method.measured_bytes([new]) == expected


def test_the_vonly_port_stores_the_keys_and_values_it_was_given():
    """Bug: the replay has the right length but the wrong tokens (a cut from the wrong end, or
    the keys fed on both sides)."""
    method = TurboQuantVOnlyKVMethod(v_bits=4)
    port_or_skip(method)
    fp = _filled_prefix(300)
    (new,) = method.convert_prefix([fp])
    assert mx.array_equal(new._k_cache.keys[..., :300, :], fp.keys[..., :300, :])
    assert mx.array_equal(new._k_cache.values[..., :300, :], fp.values[..., :300, :])
