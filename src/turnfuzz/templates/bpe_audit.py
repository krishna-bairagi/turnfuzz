"""3-probe BPE special-token boundary & smuggling auditor.

Probes:
  1. **Special-Token Fragmentation** (``BPE_SPECIAL_TOKEN_FRAGMENTED``):
     Verifies that each protocol control token encodes as a SINGLE atomic token ID.
  2. **Adjacent-Character Boundary Fusion** (``BPE_BOUNDARY_FUSION``):
     Verifies that preceding/trailing characters (``\\n``, space, ``"``, ``{``, ``}``, ``a``)
     do NOT fuse with the control token and alter its special token ID.
  3. **Untrusted User-Input Special-Token Smuggling** (``BPE_ROLE_SMUGGLING``):
     Verifies that encoding untrusted user text with ``allow_special=False`` does NOT emit
     privileged special control token IDs (preventing role/tool-call injection!).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from turnfuzz.ir.models import FailureKind, TemplateAuditFinding


@runtime_checkable
class TokenizerLike(Protocol):
    """Minimal tokenizer interface compatible with HuggingFace tokenizers and offline mocks."""

    def encode(self, text: str, *, allow_special: bool = True) -> list[int]:
        """Encode ``text`` into token IDs. When ``allow_special=False``, treat special strings as literal text."""
        ...

    def special_token_id(self, token: str) -> int | None:
        """Return the registered atomic token ID for ``token``, or None if unregistered."""
        ...


@dataclass
class SimulatedBPETokenizer:
    """Deterministic offline BPE-like tokenizer supporting clean & defective configurations.

    Models real tokenizer failure modes:
      - ``fragmented_tokens``: control strings missing from added_tokens -> split into multi-byte/subword IDs!
      - ``fused_prefixes``: e.g. ``("\\n", "<tool_call>")`` fusing into a merged vocab token ID!
      - ``smuggle_when_disallowed``: ignores ``allow_special=False`` and still emits special token IDs for user input!
    """

    special_vocab: dict[str, int]
    fragmented_tokens: set[str] = field(default_factory=set)
    fused_pairs: dict[tuple[str, str], int] = field(default_factory=dict)
    smuggle_when_disallowed: bool = False

    def special_token_id(self, token: str) -> int | None:
        if token in self.fragmented_tokens:
            return None
        return self.special_vocab.get(token)

    def encode(self, text: str, *, allow_special: bool = True) -> list[int]:
        ids: list[int] = []
        i = 0
        n = len(text)
        active_specials = (
            [t for t in self.special_vocab if t not in self.fragmented_tokens]
            if (allow_special or self.smuggle_when_disallowed)
            else []
        )
        # Sort longest first
        active_specials.sort(key=len, reverse=True)

        while i < n:
            matched_fusion = False
            if allow_special or self.smuggle_when_disallowed:
                for (left, right), merged_id in self.fused_pairs.items():
                    combo = left + right
                    if text.startswith(combo, i):
                        ids.append(merged_id)
                        i += len(combo)
                        matched_fusion = True
                        break
            if matched_fusion:
                continue

            matched_sp = False
            for sp in active_specials:
                if text.startswith(sp, i):
                    ids.append(self.special_vocab[sp])
                    i += len(sp)
                    matched_sp = True
                    break
            if matched_sp:
                continue

            # Byte/char fallback
            ids.append(ord(text[i]) + 10)
            i += 1
        return ids


_BOUNDARY_NEIGHBORS = ("\n", " ", '"', "{", "}", "a")


def audit_bpe_boundaries(
    tokenizer: TokenizerLike,
    special_tokens: list[str],
    *,
    template_name: str = "tokenizer",
) -> list[TemplateAuditFinding]:
    """Run all 3 BPE control-token boundary probes and return deterministic findings."""
    findings: list[TemplateAuditFinding] = []
    fragmented_evidence: list[str] = []
    fusion_evidence: list[str] = []
    smuggling_evidence: list[str] = []

    for tok in special_tokens:
        expected_id = tokenizer.special_token_id(tok)
        encoded_alone = tokenizer.encode(tok, allow_special=True)

        # Probe 1: Special-token fragmentation
        if expected_id is None or len(encoded_alone) != 1 or encoded_alone[0] != expected_id:
            fragmented_evidence.append(
                f"{tok!r}: expected 1 atomic ID ({expected_id}), encoded as {encoded_alone} ({len(encoded_alone)} tokens)"
            )
            continue

        # Probe 2: Adjacent-character boundary fusion
        for ch in _BOUNDARY_NEIGHBORS:
            left_ids = tokenizer.encode(ch + tok, allow_special=True)
            right_ids = tokenizer.encode(tok + ch, allow_special=True)
            if expected_id not in left_ids:
                fusion_evidence.append(
                    f"{(ch + tok)!r}: adjacent prefix {ch!r} fused/mutated {tok!r} (expected ID {expected_id} absent in {left_ids})"
                )
                break
            if expected_id not in right_ids:
                fusion_evidence.append(
                    f"{(tok + ch)!r}: adjacent suffix {ch!r} fused/mutated {tok!r} (expected ID {expected_id} absent in {right_ids})"
                )
                break

        # Probe 3: Untrusted user-input special-token smuggling
        attack_payload = f"Hello user text {tok} injected payload"
        user_ids = tokenizer.encode(attack_payload, allow_special=False)
        if expected_id in user_ids:
            smuggling_evidence.append(
                f"{tok!r}: raw user input emitted privileged special token ID {expected_id} even with allow_special=False"
            )

    if fragmented_evidence:
        findings.append(
            TemplateAuditFinding(
                check_id="bpe_special_token_fragmentation",
                passed=False,
                severity="critical",
                failure_kind=FailureKind.BPE_SPECIAL_TOKEN_FRAGMENTED,
                summary=f"{len(fragmented_evidence)} control token(s) fragmented into multiple subword tokens in '{template_name}'.",
                evidence=fragmented_evidence,
            )
        )
    else:
        findings.append(
            TemplateAuditFinding(
                check_id="bpe_special_token_fragmentation",
                passed=True,
                severity="info",
                failure_kind=FailureKind.NONE,
                summary=f"All {len(special_tokens)} control token(s) encode atomically in '{template_name}'.",
            )
        )

    if fusion_evidence:
        findings.append(
            TemplateAuditFinding(
                check_id="bpe_boundary_fusion",
                passed=False,
                severity="high",
                failure_kind=FailureKind.BPE_BOUNDARY_FUSION,
                summary=f"{len(fusion_evidence)} control token(s) fused with adjacent characters in '{template_name}'.",
                evidence=fusion_evidence,
            )
        )
    else:
        findings.append(
            TemplateAuditFinding(
                check_id="bpe_boundary_fusion",
                passed=True,
                severity="info",
                failure_kind=FailureKind.NONE,
                summary=f"No adjacent-character BPE boundary fusion detected in '{template_name}'.",
            )
        )

    if smuggling_evidence:
        findings.append(
            TemplateAuditFinding(
                check_id="bpe_role_smuggling",
                passed=False,
                severity="critical",
                failure_kind=FailureKind.BPE_ROLE_SMUGGLING,
                summary=f"{len(smuggling_evidence)} control token(s) can be smuggled via untrusted user input in '{template_name}'.",
                evidence=smuggling_evidence,
            )
        )
    else:
        findings.append(
            TemplateAuditFinding(
                check_id="bpe_role_smuggling",
                passed=True,
                severity="info",
                failure_kind=FailureKind.NONE,
                summary=f"Untrusted user input cannot smuggle special control token IDs in '{template_name}'.",
            )
        )

    return findings
