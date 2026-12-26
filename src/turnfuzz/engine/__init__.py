"""Differential fuzzing engine: strict IR comparison, cut-set ddmin shrinking, and reproducer codegen."""

from turnfuzz.engine.compare import ComparisonResult, compare_turns
from turnfuzz.engine.fuzzer import CorpusCase, build_adversarial_corpus, fuzz_adapter
from turnfuzz.engine.reproducer import generate_reproducer_source, write_reproducer
from turnfuzz.engine.shrinker import shrink_cuts_ddmin

__all__ = [
    "ComparisonResult",
    "CorpusCase",
    "build_adversarial_corpus",
    "compare_turns",
    "fuzz_adapter",
    "generate_reproducer_source",
    "shrink_cuts_ddmin",
    "write_reproducer",
]
