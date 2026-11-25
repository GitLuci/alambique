"""Similarity dedup, step 2 of curation.

Exact dedup already happens at ingestion (content_hash). The target here is the
near-duplicate: repetitive sessions with the same boilerplate, the largest
source of duplication in a personal dataset. A duplicate is not deleted: it gets
`signals.duplicate_of` and is left out of the default export.

Dependency-free implementation: a *bottom-k sketch* (a MinHash variant). For
each text, the K smallest hashes of its 3-word shingles; similarity is the
Jaccard index between sketches. Deterministic, and exact for texts with fewer
than K shingles.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from alambique.core.model import Interaction

SHINGLE_WORDS = 3
SKETCH_SIZE = 400  # bottom-k; caps the cost on long texts
DEFAULT_THRESHOLD = 0.8


@dataclass(frozen=True)
class Entry:
    """An interaction reduced to what dedup uses: id, golden, sketch, length."""

    id: str
    golden: bool
    sketch: frozenset[int]
    length: int


def sketch(text: str) -> frozenset[int]:
    """Bottom-k sketch of the text; empty if there is no content."""
    words = text.lower().split()
    if not words:
        return frozenset()
    if len(words) < SHINGLE_WORDS:
        shingles = {" ".join(words)}
    else:
        shingles = {
            " ".join(words[i : i + SHINGLE_WORDS]) for i in range(len(words) - SHINGLE_WORDS + 1)
        }
    hashes = sorted(
        int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big") for s in shingles
    )
    return frozenset(hashes[:SKETCH_SIZE])


def similarity(sketch_a: frozenset[int], sketch_b: frozenset[int]) -> float:
    if not sketch_a or not sketch_b:
        return 0.0
    inter = len(sketch_a & sketch_b)
    union = len(sketch_a | sketch_b)
    return inter / union


def find_duplicates(
    interactions: list[dict[str, Any]], threshold: float = DEFAULT_THRESHOLD
) -> dict[str, str]:
    """Map {duplicate_id: original_id}. The most complete one (most text) is the original.

    A golden interaction is never a duplicate: on a tie, the golden one is the
    original. Preferring the most complete (not the oldest) matters for proxy
    sessions that the structural collapse (`proxy.collapse`) could not merge
    (divergence beyond `cache_control`, yet still textual near-duplicates):
    otherwise the richest capture of a growing conversation became a "duplicate"
    of its short first turn and was left out of the export.
    """
    return find_duplicates_from_entries(
        [entry for it in interactions if (entry := sketch_entry(it)) is not None],
        threshold=threshold,
    )


def sketch_entry(interaction: dict[str, Any]) -> Entry | None:
    """What dedup needs from an interaction, and nothing else.

    This yields a ~24 KB record (400 hashes) instead of the hydrated interaction,
    whose median size was 609 KB on a real store. That is what makes it possible
    to scan ~26k rows without holding them all in memory at once.
    """
    text = Interaction(
        session_id="", source_tool="", messages=interaction["messages"]
    ).searchable_text()
    sk = sketch(text)
    if not sk:
        return None
    return Entry(interaction["id"], bool(interaction["golden"]), sk, len(text))


def find_duplicates_from_entries(
    entries: list[Entry], threshold: float = DEFAULT_THRESHOLD
) -> dict[str, str]:
    """Same as `find_duplicates`, from already extracted sketches."""
    # golden first, then most complete first: originals prefer golden and volume
    entries = sorted(entries, key=lambda e: (not e.golden, -e.length))

    duplicates: dict[str, str] = {}
    for i, entry in enumerate(entries):
        if entry.id in duplicates:
            continue
        for other in entries[i + 1 :]:
            if other.id in duplicates or other.golden:
                continue
            if similarity(entry.sketch, other.sketch) >= threshold:
                duplicates[other.id] = entry.id
    return duplicates
