"""True Cut-Set Zeller ``ddmin`` streaming chunk-boundary shrinker.

Why cut-set ``ddmin`` instead of naive chunk-list ``ddmin``:
  A streaming wire payload ``data`` of length ``L`` has ``L - 1`` possible cut positions
  ``{1, ..., L-1}``. Removing a cut index ``c`` MERGES the two adjacent chunks so that
  ``b"".join(apply_cuts(data, C)) == data`` ALWAYS holds bit-for-bit!
  Standard Zeller ``ddmin`` over the cut-set ``C`` minimizes the number of chunk splits
  while locking the EXACT ``FailureKind``, verifies that the initial cut-set actually fails
  before shrinking, and verifies true 1-minimality at completion.
"""

from __future__ import annotations

from collections.abc import Callable

from turnfuzz.ir.models import ShrinkResult
from turnfuzz.partitions.schedules import apply_cuts


def _chunks_repr(data: bytes, cuts: tuple[int, ...]) -> list[str]:
    chunks = apply_cuts(data, cuts)
    out: list[str] = []
    for ch in chunks:
        try:
            out.append(ch.decode("utf-8"))
        except UnicodeDecodeError:
            out.append(repr(ch))
    return out


def shrink_cuts_ddmin(
    wire: bytes,
    initial_cuts: tuple[int, ...] | list[int],
    predicate: Callable[[tuple[int, ...]], bool],
    *,
    max_tests: int = 256,
) -> ShrinkResult:
    """Minimize chunk cut-set ``initial_cuts`` via Zeller ``ddmin`` while locking failure predicate.

    Invariants:
      - Every candidate tested has ``b"".join(apply_cuts(wire, cand)) == wire``.
      - Explicitly verifies ``predicate(orig_cuts)`` FIRST; if False, never falsely certifies
        ``is_one_minimal=True``.
      - When ``is_one_minimal`` is True, removing ANY single remaining cut from
        ``minimized_cuts`` causes ``predicate`` to return False.
    """
    n_bytes = len(wire)
    orig_cuts = tuple(sorted({c for c in initial_cuts if 0 < c < n_bytes}))
    orig_chunk_count = len(orig_cuts) + (1 if n_bytes > 0 else 0)

    cache: dict[tuple[int, ...], bool] = {}
    tests_run = 0

    def _test(cand: tuple[int, ...]) -> bool:
        nonlocal tests_run
        if cand in cache:
            return cache[cand]
        if tests_run >= max_tests:
            return False
        tests_run += 1
        res = predicate(cand)
        cache[cand] = res
        return res

    # Mandatory precondition: verify that initial_cuts actually reproduces the failure!
    if not _test(orig_cuts):
        return ShrinkResult(
            original_chunk_count=orig_chunk_count,
            minimized_chunk_count=orig_chunk_count,
            original_cuts=list(orig_cuts),
            minimized_cuts=list(orig_cuts),
            minimized_chunks_repr=_chunks_repr(wire, orig_cuts),
            shrink_ratio=1.0,
            is_one_minimal=False,
            ddmin_tests_executed=tests_run,
        )

    # Fast path: check if empty cut-set (whole single chunk!) already triggers the failure
    if orig_cuts and _test(()):
        min_chunks = 1 if n_bytes > 0 else 0
        return ShrinkResult(
            original_chunk_count=orig_chunk_count,
            minimized_chunk_count=min_chunks,
            original_cuts=list(orig_cuts),
            minimized_cuts=[],
            minimized_chunks_repr=_chunks_repr(wire, ()),
            shrink_ratio=round(min_chunks / max(1, orig_chunk_count), 4),
            is_one_minimal=True,
            ddmin_tests_executed=tests_run,
        )

    cuts = list(orig_cuts)
    granularity = 2
    while len(cuts) >= 2 and tests_run < max_tests:
        subset_size = max(1, len(cuts) // granularity)
        reduced = False

        # 1. Try subsets (jump straight to small failing cut-set)
        i = 0
        while i < len(cuts) and tests_run < max_tests:
            sub = tuple(cuts[i : i + subset_size])
            if len(sub) < len(cuts) and _test(sub):
                cuts = list(sub)
                granularity = 2
                reduced = True
                break
            i += subset_size

        if reduced:
            continue

        # 2. Try complements (remove a block of cuts at once, merging adjacent chunks)
        i = 0
        while i < len(cuts) and tests_run < max_tests:
            comp = tuple(cuts[:i] + cuts[i + subset_size :])
            if len(comp) < len(cuts) and _test(comp):
                cuts = list(comp)
                granularity = max(granularity - 1, 2)
                reduced = True
                break
            i += subset_size

        if reduced:
            continue

        if granularity >= len(cuts):
            break
        granularity = min(len(cuts), granularity * 2)

    # Final 1-minimality verification pass (and single-cut polish if any cut can still be dropped)
    changed = True
    while changed and cuts and tests_run < max_tests:
        changed = False
        for idx in range(len(cuts)):
            cand = tuple(cuts[:idx] + cuts[idx + 1 :])
            if _test(cand):
                cuts = list(cand)
                changed = True
                break

    # Verify true 1-minimality: removing any single cut no longer reproduces
    is_one_minimal = True
    if cuts:
        for idx in range(len(cuts)):
            cand = tuple(cuts[:idx] + cuts[idx + 1 :])
            if cand in cache:
                if cache[cand]:
                    is_one_minimal = False
                    break
            elif tests_run < max_tests:
                if _test(cand):
                    is_one_minimal = False
                    break
            else:
                is_one_minimal = False
                break

    final_cuts = tuple(cuts)
    min_chunks = len(final_cuts) + (1 if n_bytes > 0 else 0)
    return ShrinkResult(
        original_chunk_count=orig_chunk_count,
        minimized_chunk_count=min_chunks,
        original_cuts=list(orig_cuts),
        minimized_cuts=list(final_cuts),
        minimized_chunks_repr=_chunks_repr(wire, final_cuts),
        shrink_ratio=round(min_chunks / max(1, orig_chunk_count), 4),
        is_one_minimal=is_one_minimal,
        ddmin_tests_executed=tests_run,
    )
