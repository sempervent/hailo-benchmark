"""
Markdown normalization and HTML rendering for benchmark PDF reports.

Model outputs are treated as hostile: malformed fences and shell/script lines
(especially shebangs) must not break the markdown-to-HTML pipeline.
"""

from __future__ import annotations

import re
from typing import Final

from markdown import markdown

# Same family as reporting.py; keep in sync for consistent PDF output.
_DEFAULT_EXTENSIONS: Final[list[str]] = [
    "extra",
    "fenced_code",
    "tables",
    "nl2br",
    "sane_lists",
]

# A line that is only a fence: optional indent, 3+ backticks, optional remainder (language etc.).
_FENCE_ONLY: Final[re.Pattern[str]] = re.compile(r"^(\s*)(`{3,})([^`\n]*)$")


def normalize_llm_markdown(text: str) -> str:
    """
    Repair common LLM fence mistakes and protect shell shebangs outside fenced blocks.

    Fixes the failure mode where an opening fence uses more than three backticks (e.g.
    five backticks plus a language tag) so Python-Markdown does not treat it as a fence.
    Then a line like #!/bin/bash is parsed as an ATX heading: the leading # is consumed
    and the body becomes "!/bin/bash". Also appends a closing fence when the model leaves
    one open, so trailing prose is not swallowed into a broken block.
    """
    if not text:
        return text

    ends_with_newline = text.endswith(("\r\n", "\n"))
    lines = text.splitlines()
    out: list[str] = []
    in_fence = False

    for line in lines:
        m = _FENCE_ONLY.match(line)
        if m:
            indent, ticks, rest = m.group(1), m.group(2), m.group(3).strip()
            if len(ticks) < 3:
                out.append(line)
                continue
            if not in_fence:
                # Opening: normalize to exactly three backticks + optional language token.
                lang = rest.split()[0] if rest else ""
                out.append(f"{indent}```{lang}" if lang else f"{indent}```")
                in_fence = True
            else:
                # Closing: ignore stray language tokens on the close line (malformed ```bash).
                out.append(f"{indent}```")
                in_fence = False
            continue

        if not in_fence:
            # Outside fences, a leading shebang is indistinguishable from a markdown H1.
            if line.startswith("#!/"):
                out.append("\\" + line)
                continue
        out.append(line)

    if in_fence:
        out.append("```")

    joined = "\n".join(out)
    if ends_with_newline and not joined.endswith("\n"):
        joined += "\n"
    return joined


def render_markdown_fragment(
    text: str,
    *,
    normalize_for_llm: bool = True,
    extensions: list[str] | None = None,
) -> str:
    """Convert markdown to HTML for report fragments (prompt, output, system prompt)."""
    src = normalize_llm_markdown(text) if normalize_for_llm else text
    ext = extensions if extensions is not None else list(_DEFAULT_EXTENSIONS)
    return markdown(src, extensions=ext)


def render_output_block(text: str) -> str:
    """Model output: always run LLM-oriented normalization."""
    return render_markdown_fragment(text, normalize_for_llm=True)
