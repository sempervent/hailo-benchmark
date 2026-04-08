from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from hailo_benchmark.models import PromptCase


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_prompt_file(path: Path) -> list[PromptCase]:
    data = json.loads(path.read_text())
    return [PromptCase.model_validate(item) for item in data]


def load_prompt_files(paths: Iterable[str]) -> list[PromptCase]:
    prompts: list[PromptCase] = []
    for path in paths:
        prompts.extend(load_prompt_file(Path(path)))
    return prompts


def jsonl_write(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def safe_slug(text: str) -> str:
    out = []
    for ch in text.lower():
        if ch.isalnum():
            out.append(ch)
        elif ch in {"-", "_"}:
            out.append(ch)
        else:
            out.append("-")
    return "".join(out).strip("-")
