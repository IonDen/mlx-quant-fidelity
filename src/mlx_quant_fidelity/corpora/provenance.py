"""Frozen provenance carriers so a report records exactly how a number was produced."""

from dataclasses import dataclass, replace
from numbers import Integral
from typing import Any

import mlx.core as mx


@dataclass(frozen=True, slots=True)
class CorpusProvenance:
    """Everything needed to reproduce a corpus tokenization + chunking."""

    name: str
    split: str
    tokenizer_id: str
    chunk_length: int
    stride: int
    bos_policy: str
    final_chunk_policy: str
    normalization: str
    n_tokens: int
    dataset_revision: str | None = None


@dataclass(frozen=True, slots=True)
class Corpus:
    """Tokenized corpus: a list of fixed-length token-id chunks + its provenance."""

    chunks: tuple[mx.array, ...]
    provenance: CorpusProvenance


def scored_provenance(corpus: Corpus, n_scored_chunks: int) -> CorpusProvenance:
    """The corpus provenance, with ``n_tokens`` recounted when only a prefix of chunks is scored.

    ``max_chunks`` scores a prefix of a caller's corpus; the report must not claim the whole
    corpus's token count. A ``chunk_length``, ``stride`` or ``n_tokens`` of another integer type
    (a NumPy one, say) becomes a plain ``int``; any other value stays as it is. Returns the
    original object when nothing was sliced or converted.
    """
    provenance = corpus.provenance
    whole: dict[str, Any] = {}
    for name in ("chunk_length", "stride", "n_tokens"):
        value = getattr(provenance, name, None)
        if type(value) is not int and isinstance(value, Integral):
            whole[name] = int(value)
    if whole:
        provenance = replace(provenance, **whole)
    if n_scored_chunks >= len(corpus.chunks):
        return provenance
    scored = corpus.chunks[:n_scored_chunks]
    return replace(provenance, n_tokens=sum(int(c.size) for c in scored))
