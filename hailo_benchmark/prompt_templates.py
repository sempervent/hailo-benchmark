from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from hailo_benchmark.models import PromptCase, SystemPromptsConfig


def load_system_prompts_config(path: Path) -> SystemPromptsConfig:
    data = json.loads(path.read_text(encoding="utf-8"))
    return SystemPromptsConfig.model_validate(data)


def _safe_format(template: str, variables: dict[str, Any]) -> str:
    """Format template with variables; leave unknown placeholders unchanged."""
    try:
        return template.format(**variables)
    except KeyError:
        return re.sub(
            r"\{(\w+)\}",
            lambda m: str(variables[m.group(1)]) if m.group(1) in variables else m.group(0),
            template,
        )


def build_template_variables(case: PromptCase) -> dict[str, Any]:
    base: dict[str, Any] = {
        "category": case.category,
        "difficulty": case.difficulty,
        "name": case.name,
        "tags": ", ".join(case.tags) if case.tags else "",
    }
    base.update(case.template_vars)
    return base


def resolve_system_prompt(
    case: PromptCase,
    config: SystemPromptsConfig | None,
    *,
    cli_system_prompt: str | None = None,
) -> str | None:
    """Resolve system prompt: explicit case > CLI > category > default from config."""
    if case.system_prompt is not None and case.system_prompt.strip():
        text = case.system_prompt.strip()
        return _safe_format(text, build_template_variables(case))

    if cli_system_prompt is not None and cli_system_prompt.strip():
        return cli_system_prompt.strip()

    if config is None:
        return None

    cat = case.category
    if cat in config.categories:
        return _safe_format(config.categories[cat], build_template_variables(case))

    return _safe_format(config.default, build_template_variables(case))
