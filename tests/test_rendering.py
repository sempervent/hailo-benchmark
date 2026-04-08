"""PDF / report markdown rendering: LLM output normalization and markdown→HTML."""

from __future__ import annotations

import pytest

from hailo_benchmark.rendering import normalize_llm_markdown, render_markdown_fragment


def test_valid_fenced_bash_renders_as_pre_code() -> None:
    text = """Intro

```bash
#!/bin/bash
echo ok
```

Outro.
"""
    html = render_markdown_fragment(text)
    assert '<pre><code class="language-bash">' in html
    assert "#!/bin/bash" in html
    assert "<h1>" not in html


def test_broken_extra_backticks_bash_ping_healthcheck_shape() -> None:
    """
    Reproduces the PDF defect: `````bash` was not a fence; #!/bin/bash became ATX H1
    with body '!/bin/bash'; prose merged into broken paragraphs.
    """
    broken = """Here is a small health check script.

`````bash
#!/bin/bash
# Ping the host and check if it's up
ping -c 1 127.0.0.1 || exit 1
```
The script pings once and fails if the host is down.
"""
    html = render_markdown_fragment(broken)
    assert "`````" not in html  # fence line not left as visible backtick garbage
    assert '<pre><code class="language-bash">' in html
    assert "#!/bin/bash" in html
    assert "# Ping the host" in html
    assert "<h1>!/bin" not in html
    assert "<h1>!/bin/bash</h1>" not in html
    assert "The script pings" in html


def test_malformed_open_close_fence_counts() -> None:
    """Opening with 5 backticks + `bash`, closing with 3 — normalize to balanced ```."""
    text = """`````bash
x=1
```
After
"""
    html = render_markdown_fragment(text)
    assert '<pre><code class="language-bash">' in html
    assert "x=1" in html
    assert "<p>After</p>" in html


def test_shebang_outside_fence_is_escaped_not_heading() -> None:
    """If the model forgets fences entirely, protect shebang from ATX parsing."""
    text = """Save as run.sh:

#!/bin/bash
echo hi
"""
    html = render_markdown_fragment(text)
    assert "<h1>!/bin/bash</h1>" not in html
    assert "#!/bin/bash" in html


def test_markdown_emphasis_lists_preserved() -> None:
    text = """**Bold** and *italic*.

- one
- two

1. first
2. second
"""
    html = render_markdown_fragment(text)
    assert "<strong>Bold</strong>" in html or "<strong>" in html
    assert "<em>italic</em>" in html or "<em>" in html
    assert "<ul>" in html
    assert "<ol>" in html


def test_normalize_idempotent_for_clean_triple_fence() -> None:
    clean = """```bash
#!/bin/bash
```
"""
    assert normalize_llm_markdown(clean) == clean


def test_normalize_does_not_strip_valid_hash_heading_when_intended() -> None:
    """Real markdown H1 should still work (outside code)."""
    text = "# Title line\n\nBody."
    html = render_markdown_fragment(text)
    assert "<h1>Title line</h1>" in html


@pytest.mark.parametrize(
    "raw,expect_substr",
    [
        ("```python\nx = 1\n```", "language-python"),
        ("```\nplain block\n```", "<pre><code>"),
    ],
)
def test_fences_common_cases(raw: str, expect_substr: str) -> None:
    html = render_markdown_fragment(raw)
    assert expect_substr in html
