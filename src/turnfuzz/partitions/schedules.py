"""Cut-set streaming chunk partition generators.

Every partition of wire bytes ``data`` (length L) is represented strictly as a sorted tuple of
cut indices ``C ⊆ {1, ..., L-1}``. Removing cuts COARSENS (merges) adjacent chunks while
maintaining the exact byte-concatenation invariant ``b"".join(apply_cuts(data, C)) == data``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from turnfuzz.ir.models import PartitionMode

MAX_EXHAUSTIVE_LEN = 12

_COMMON_DELIMITERS = (
    b"<tool_call>",
    b"</tool_call>",
    b"<think>",
    b"</think>",
    b"<function=",
    b"</function>",
    b"<parameter=",
    b"</parameter>",
    b"<|python_tag|>",
    b"<|eom_id|>",
    b"<|eom_id|><|python_tag|>",
    "<\uff5ctool\u2581calls\u2581begin\uff5c>".encode(),
    "<\uff5ctool\u2581calls\u2581end\uff5c>".encode(),
    "<\uff5ctool\u2581call\u2581begin\uff5c>".encode(),
    "<\uff5ctool\u2581call\u2581end\uff5c>".encode(),
    "<\uff5ctool\u2581sep\uff5c>".encode(),
    b"```json",
    b"[TOOL_CALLS]",
    b"[TOOL_CALLS][",
    b'{"name"',
    b'"arguments"',
    b'"parameters"',
    b"</tool_call><tool_call>",
    b"</tool_call>\n<tool_call>",
    b"</think><tool_call>",
    b"</think>\n<tool_call>",
    b'\\"',
    b"\\\\",
)


@dataclass(frozen=True)
class PartitionSchedule:
    """One named streaming cut-set schedule with realizability metadata."""

    name: str
    mode: PartitionMode
    cuts: tuple[int, ...]
    tokenizer_realizable: bool = True


def apply_cuts(data: bytes, cuts: tuple[int, ...] | list[int]) -> list[bytes]:
    """Slice ``data`` strictly at sorted valid cut indices ``0 < c < len(data)``."""
    n = len(data)
    if n == 0:
        return []
    clean = sorted({c for c in cuts if 0 < c < n})
    chunks: list[bytes] = []
    prev = 0
    for c in clean:
        chunks.append(data[prev:c])
        prev = c
    chunks.append(data[prev:])
    return chunks


def _is_utf8_continuation_byte(b: int) -> bool:
    return (b & 0xC0) == 0x80


def _all_utf8_char_boundaries(data: bytes) -> list[int]:
    return [i for i in range(1, len(data)) if not _is_utf8_continuation_byte(data[i])]


def _cuts_are_utf8_aligned(data: bytes, cuts: tuple[int, ...]) -> bool:
    return all(not _is_utf8_continuation_byte(data[c]) for c in cuts)


def _snap_to_utf8_boundary(data: bytes, pos: int) -> int | None:
    """Snap ``pos`` backward to the nearest valid UTF-8 character boundary in ``(0, len(data))``."""
    n = len(data)
    if pos <= 0 or pos >= n:
        return None
    while pos > 0 and _is_utf8_continuation_byte(data[pos]):
        pos -= 1
    return pos if 0 < pos < n else None


def generate_exhaustive_partitions(data: bytes) -> list[PartitionSchedule]:
    """True 2^(L-1) exhaustive partition enumeration strictly gated to ``len(data) <= 12``."""
    n = len(data)
    if n > MAX_EXHAUSTIVE_LEN:
        raise ValueError(
            f"Exhaustive 2^(L-1) partitioning requires len(data) <= {MAX_EXHAUSTIVE_LEN}, got {n}."
        )
    if n <= 1:
        return [PartitionSchedule(name="single", mode=PartitionMode.EXHAUSTIVE, cuts=())]
    out: list[PartitionSchedule] = []
    for mask in range(1 << (n - 1)):
        cuts = tuple(i + 1 for i in range(n - 1) if (mask >> i) & 1)
        realizable = _cuts_are_utf8_aligned(data, cuts)
        out.append(
            PartitionSchedule(
                name=f"exhaustive_mask_{mask}",
                mode=PartitionMode.EXHAUSTIVE,
                cuts=cuts,
                tokenizer_realizable=realizable,
            )
        )
    return out


def generate_adversarial_partitions(
    data: bytes,
    *,
    seed: int = 42,
    random_count: int = 12,
    include_byte_splits: bool = True,
    extra_delimiters: tuple[bytes, ...] = (),
) -> list[PartitionSchedule]:
    """Generate deterministic adversarial streaming schedules targeting real serving parser bugs.

    Guarantees:
      - ``tokenizer_realizable`` is ALWAYS computed truthfully from actual UTF-8 byte alignment.
      - When ``include_byte_splits=False``, ZERO mid-codepoint UTF-8 continuation cuts are emitted.
    """
    n = len(data)
    if n <= 1:
        return [PartitionSchedule(name="whole", mode=PartitionMode.ADVERSARIAL_BOUNDARY, cuts=())]

    schedules: list[PartitionSchedule] = []
    seen_cuts: set[tuple[int, ...]] = set()

    def _add(name: str, cuts: list[int] | tuple[int, ...], mode: PartitionMode) -> None:
        if include_byte_splits:
            raw_pts = [c for c in cuts if 0 < c < n]
        else:
            raw_pts = []
            for c in cuts:
                if 0 < c < n and not _is_utf8_continuation_byte(data[c]):
                    raw_pts.append(c)
        key = tuple(sorted(set(raw_pts)))
        if key not in seen_cuts:
            seen_cuts.add(key)
            schedules.append(
                PartitionSchedule(
                    name=name,
                    mode=mode,
                    cuts=key,
                    tokenizer_realizable=_cuts_are_utf8_aligned(data, key),
                )
            )

    # 1. Single coalesced chunk (catches parsers assuming 1 tag per chunk!)
    _add("whole_coalesced", (), PartitionMode.ADVERSARIAL_BOUNDARY)

    # 2. Delimiter-targeted cuts across all 5 protocols: start, mid, end, ±1, AND coalesced super-chunks!
    all_delims = _COMMON_DELIMITERS + extra_delimiters
    delim_points: set[int] = set()
    for delim in all_delims:
        start = 0
        while True:
            idx = data.find(delim, start)
            if idx == -1:
                break
            end = idx + len(delim)
            mid = idx + max(1, len(delim) // 2)
            # Single cut right inside delimiter
            mid_cut = mid if include_byte_splits else _snap_to_utf8_boundary(data, mid)
            if mid_cut is not None:
                _add(
                    f"split_inside_{idx}_{mid_cut}", (mid_cut,), PartitionMode.ADVERSARIAL_BOUNDARY
                )
            # Coalesced super-chunk wrapping the delimiter + surrounding bytes in one chunk!
            pre_raw = max(1, idx - 3)
            post_raw = min(n - 1, end + 3)
            pre = pre_raw if include_byte_splits else _snap_to_utf8_boundary(data, pre_raw)
            post = post_raw if include_byte_splits else _snap_to_utf8_boundary(data, post_raw)
            super_cuts = [pt for pt in (pre, post) if pt is not None]
            if super_cuts:
                _add(
                    f"coalesced_super_{super_cuts[0]}_{super_cuts[-1]}",
                    super_cuts,
                    PartitionMode.ADVERSARIAL_BOUNDARY,
                )
            # Exact boundary cuts around delimiter
            for pt in (idx - 1, idx, idx + 1, mid, end - 1, end, end + 1):
                if 0 < pt < n:
                    delim_points.add(pt)
            start = idx + 1

    if delim_points:
        sorted_pts = sorted(delim_points)
        realizable_pts = [p for p in sorted_pts if not _is_utf8_continuation_byte(data[p])]
        if realizable_pts:
            _add("all_delimiter_edges", realizable_pts, PartitionMode.ADVERSARIAL_BOUNDARY)

    # 3. Character-boundary fine stepping (1-char, 2-char, 4-char)
    char_bounds = _all_utf8_char_boundaries(data)
    if char_bounds:
        _add("char_step_1", char_bounds, PartitionMode.ADVERSARIAL_BOUNDARY)
        if len(char_bounds) >= 2:
            _add("char_step_2", char_bounds[1::2], PartitionMode.ADVERSARIAL_BOUNDARY)
        if len(char_bounds) >= 4:
            _add("char_step_4", char_bounds[3::4], PartitionMode.ADVERSARIAL_BOUNDARY)

    # 4. Mid-codepoint UTF-8 byte splits (ONLY when include_byte_splits=True!)
    if include_byte_splits:
        utf8_mid_cuts = [i for i in range(1, n) if _is_utf8_continuation_byte(data[i])]
        if utf8_mid_cuts:
            _add("utf8_mid_first", (utf8_mid_cuts[0],), PartitionMode.ADVERSARIAL_BOUNDARY)
            _add("utf8_mid_all", utf8_mid_cuts, PartitionMode.ADVERSARIAL_BOUNDARY)
        _add("byte_step_1", list(range(1, n)), PartitionMode.ADVERSARIAL_BOUNDARY)

    # 5. Seeded random partitions along valid UTF-8 boundaries (never splits mid-codepoint if include_byte_splits=False!)
    rng = random.Random(seed)
    pool = char_bounds if (char_bounds or not include_byte_splits) else list(range(1, n))
    for r_idx in range(random_count):
        if not pool:
            break
        k = rng.randint(1, min(len(pool), max(2, len(pool) // 3)))
        chosen = sorted(rng.sample(pool, k))
        _add(f"seeded_random_{r_idx}", chosen, PartitionMode.SEEDED_RANDOM)

    return schedules


def generate_tokenizer_realizable_partitions(
    data: bytes,
    token_byte_spans: list[tuple[int, int]],
    *,
    seed: int = 42,
) -> list[PartitionSchedule]:
    """Generate schedules strictly along real tokenizer token boundaries."""
    n = len(data)
    token_cuts = sorted({end for _, end in token_byte_spans if 0 < end < n})
    schedules: list[PartitionSchedule] = [
        PartitionSchedule("tok_whole", PartitionMode.TOKENIZER_REALIZABLE, (), True),
        PartitionSchedule(
            "tok_every_token",
            PartitionMode.TOKENIZER_REALIZABLE,
            tuple(token_cuts),
            _cuts_are_utf8_aligned(data, tuple(token_cuts)),
        ),
    ]
    if len(token_cuts) >= 2:
        pair_cuts = tuple(token_cuts[1::2])
        schedules.append(
            PartitionSchedule(
                "tok_pairs",
                PartitionMode.TOKENIZER_REALIZABLE,
                pair_cuts,
                _cuts_are_utf8_aligned(data, pair_cuts),
            )
        )
        rng = random.Random(seed)
        for i in range(6):
            k = rng.randint(1, len(token_cuts))
            chosen = tuple(sorted(rng.sample(token_cuts, k)))
            schedules.append(
                PartitionSchedule(
                    f"tok_rand_{i}",
                    PartitionMode.TOKENIZER_REALIZABLE,
                    chosen,
                    _cuts_are_utf8_aligned(data, chosen),
                )
            )
    return schedules
