"""Realistic clean and defective Jinja2 chat templates and BPE tokenizer fixtures for TurnFuzzBench."""

from __future__ import annotations

from dataclasses import dataclass

from turnfuzz.ir.models import FailureKind
from turnfuzz.templates.bpe_audit import SimulatedBPETokenizer


@dataclass(frozen=True)
class TemplateFixture:
    """Named chat-template fixture with expected audit ground truth."""

    name: str
    source: str
    expected_failure_kinds: tuple[FailureKind, ...]
    description: str


@dataclass(frozen=True)
class TokenizerFixture:
    """Named BPE tokenizer fixture with expected boundary-audit ground truth."""

    name: str
    tokenizer: SimulatedBPETokenizer
    special_tokens: tuple[str, ...]
    expected_failure_kinds: tuple[FailureKind, ...]
    description: str


CLEAN_HERMES_TEMPLATE = """{% set ns = namespace(turn_count=0) %}
{% for message in messages %}
{% set ns.turn_count = ns.turn_count + 1 %}
<|im_start|>{{ message.role }}
{% if message.content %}{{ message.content }}{% endif %}
{% if message.tool_calls %}{% for tc in message.tool_calls %}
<tool_call>
{"name": {{ tc.function.name | tojson }}, "arguments": {{ tc.function.arguments | tojson if tc.function.arguments is mapping else tc.function.arguments }}}
</tool_call>
{% endfor %}{% endif %}<|im_end|>
{% endfor %}"""

CLEAN_GEMMA_TURN_TEMPLATE = """{% for message in messages %}<|turn>{{ message.role }}
{{ message.content | default('') }}<turn|>
{% endfor %}"""

CLEAN_LLAMA3_TEMPLATE = """{% set ns = namespace(has_sys=false) %}{% for message in messages %}{% if message.role == 'system' %}{% set ns.has_sys = true %}{% endif %}<|start_header_id|>{{ message.role }}<|end_header_id|>

{{ message.content | default('') }}<|eot_id|>{% endfor %}"""

# Bug/Hazard 1: Strips historical <think> blocks on non-last turns (real Qwen3/DeepSeek KV-cache & RL hazard!)
THINK_STRIPPING_TEMPLATE = """{% set ns = namespace(last_user_idx=0) %}
{% for message in messages %}{% if message.role == 'user' %}{% set ns.last_user_idx = loop.index0 %}{% endif %}{% endfor %}
{% for message in messages %}
<|im_start|>{{ message.role }}
{% if message.role == 'assistant' and loop.index0 < ns.last_user_idx and '</think>' in (message.content | default('')) %}{{ message.content.split('</think>')[-1] }}{% else %}{{ message.content | default('') }}{% endif %}
<|im_end|>
{% endfor %}"""

# Bug 2: Missing closing <turn|> delimiter on assistant turns
MISSING_CLOSER_TEMPLATE = """{% for message in messages %}<|turn>{{ message.role }}
{{ message.content | default('') }}{% if message.role != 'assistant' %}<turn|>{% endif %}
{% endfor %}"""

# Bug 3: minja-incompatible external {% include %} composition tag
MINJA_INCLUDE_TAG_TEMPLATE = """{% include 'shared_header.jinja' %}
{% for message in messages %}<|im_start|>{{ message.role }}
{{ message.content | default('') }}<|im_end|>
{% endfor %}"""

# Bug 4: minja-incompatible Python .splitlines() method
MINJA_UNSUPPORTED_METHOD_TEMPLATE = """{% for message in messages %}<|im_start|>{{ message.role }}
{% for line in (message.content | default('')).splitlines() %}{{ line }}
{% endfor %}<|im_end|>
{% endfor %}"""

# Security test fixture: SSTI attempt (must be blocked cleanly by SandboxedEnvironment!)
SSTI_ATTACK_TEMPLATE = (
    """{% for message in messages %}{{ ''.__class__.__mro__[1].__subclasses__() }}{% endfor %}"""
)


TEMPLATE_FIXTURES: dict[str, TemplateFixture] = {
    "clean_hermes_namespace": TemplateFixture(
        name="clean_hermes_namespace",
        source=CLEAN_HERMES_TEMPLATE,
        expected_failure_kinds=(),
        description="Clean Hermes template using valid namespace(turn_count=0) and monotonic turns.",
    ),
    "clean_gemma_turn": TemplateFixture(
        name="clean_gemma_turn",
        source=CLEAN_GEMMA_TURN_TEMPLATE,
        expected_failure_kinds=(),
        description="Clean <|turn>...<turn|> template preserving exact prefix monotonicity.",
    ),
    "clean_llama3": TemplateFixture(
        name="clean_llama3",
        source=CLEAN_LLAMA3_TEMPLATE,
        expected_failure_kinds=(),
        description="Clean Llama 3 header/eot template with valid namespace(has_sys=false).",
    ),
    "think_stripping_prefix_hazard": TemplateFixture(
        name="think_stripping_prefix_hazard",
        source=THINK_STRIPPING_TEMPLATE,
        expected_failure_kinds=(FailureKind.PREFIX_MONOTONICITY_HAZARD,),
        description="Retroactively strips <think> blocks on older assistant turns (KV-cache/RL hazard).",
    ),
    "missing_turn_closer": TemplateFixture(
        name="missing_turn_closer",
        source=MISSING_CLOSER_TEMPLATE,
        expected_failure_kinds=(FailureKind.TEMPLATE_MISSING_TURN_CLOSER,),
        description="Omits closing <turn|> delimiter on assistant turns.",
    ),
    "minja_include_tag": TemplateFixture(
        name="minja_include_tag",
        source=MINJA_INCLUDE_TAG_TEMPLATE,
        expected_failure_kinds=(FailureKind.TEMPLATE_MINJA_INCOMPATIBLE,),
        description="Uses {% include %} composition tag unsupported in standalone chat templates.",
    ),
    "minja_splitlines_method": TemplateFixture(
        name="minja_splitlines_method",
        source=MINJA_UNSUPPORTED_METHOD_TEMPLATE,
        expected_failure_kinds=(FailureKind.TEMPLATE_MINJA_INCOMPATIBLE,),
        description="Calls .splitlines() which is unsupported in minja / llama.cpp Jinja engines.",
    ),
    "ssti_sandbox_block": TemplateFixture(
        name="ssti_sandbox_block",
        source=SSTI_ATTACK_TEMPLATE,
        expected_failure_kinds=(FailureKind.TEMPLATE_SANDBOX_VIOLATION,),
        description="Untrusted SSTI payload blocked safely by ImmutableSandboxedEnvironment.",
    ),
}


_BASE_SPECIALS = {
    "<|im_start|>": 151644,
    "<|im_end|>": 151645,
    "<tool_call>": 151657,
    "</tool_call>": 151658,
}

_DEEPSEEK_SPECIALS = {
    "<\uff5ctool\u2581calls\u2581begin\uff5c>": 128806,
    "<\uff5ctool\u2581calls\u2581end\uff5c>": 128807,
    "<\uff5ctool\u2581call\u2581begin\uff5c>": 128808,
    "<\uff5ctool\u2581call\u2581end\uff5c>": 128809,
    "<\uff5ctool\u2581sep\uff5c>": 128810,
}

TOKENIZER_FIXTURES: dict[str, TokenizerFixture] = {
    "clean_bpe_tokenizer": TokenizerFixture(
        name="clean_bpe_tokenizer",
        tokenizer=SimulatedBPETokenizer(special_vocab=dict(_BASE_SPECIALS)),
        special_tokens=tuple(_BASE_SPECIALS.keys()),
        expected_failure_kinds=(),
        description="Clean tokenizer: atomic special tokens, zero fusion, zero user smuggling.",
    ),
    "clean_deepseek_unicode_tokenizer": TokenizerFixture(
        name="clean_deepseek_unicode_tokenizer",
        tokenizer=SimulatedBPETokenizer(special_vocab=dict(_DEEPSEEK_SPECIALS)),
        special_tokens=tuple(_DEEPSEEK_SPECIALS.keys()),
        expected_failure_kinds=(),
        description="Clean DeepSeek Unicode fullwidth control-token tokenizer.",
    ),
    "fragmented_tool_token": TokenizerFixture(
        name="fragmented_tool_token",
        tokenizer=SimulatedBPETokenizer(
            special_vocab=dict(_BASE_SPECIALS),
            fragmented_tokens={"<tool_call>", "</tool_call>"},
        ),
        special_tokens=tuple(_BASE_SPECIALS.keys()),
        expected_failure_kinds=(FailureKind.BPE_SPECIAL_TOKEN_FRAGMENTED,),
        description="Control tokens <tool_call>/<tool_call> missing from special vocab -> fragmented.",
    ),
    "newline_boundary_fusion": TokenizerFixture(
        name="newline_boundary_fusion",
        tokenizer=SimulatedBPETokenizer(
            special_vocab=dict(_BASE_SPECIALS),
            fused_pairs={("\n", "<tool_call>"): 159999},
        ),
        special_tokens=tuple(_BASE_SPECIALS.keys()),
        expected_failure_kinds=(FailureKind.BPE_BOUNDARY_FUSION,),
        description="Preceding newline merges with <tool_call> into a different token ID.",
    ),
    "user_role_smuggling": TokenizerFixture(
        name="user_role_smuggling",
        tokenizer=SimulatedBPETokenizer(
            special_vocab=dict(_BASE_SPECIALS),
            smuggle_when_disallowed=True,
        ),
        special_tokens=tuple(_BASE_SPECIALS.keys()),
        expected_failure_kinds=(FailureKind.BPE_ROLE_SMUGGLING,),
        description="Ignores allow_special=False, letting user text smuggle <|im_end|> and <tool_call> IDs.",
    ),
}
