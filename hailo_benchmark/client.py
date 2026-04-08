from __future__ import annotations

import requests


def get_models(host: str, timeout: int = 30) -> list[str]:
    response = requests.get(f"{host.rstrip('/')}/hailo/v1/list", timeout=timeout)
    response.raise_for_status()
    data = response.json()
    return list(data.get("models", []))


def pull_model(host: str, model: str, timeout: int = 3600) -> dict:
    response = requests.post(
        f"{host.rstrip('/')}/api/pull",
        json={"model": model, "stream": False},
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()


def chat(
    host: str,
    model: str,
    prompt: str,
    *,
    system_prompt: str | None = None,
    stream: bool = False,
    options: dict | None = None,
    timeout: int = 1800,
) -> dict:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": model,
        "messages": messages,
        "stream": stream,
        "options": options or {},
    }

    response = requests.post(
        f"{host.rstrip('/')}/api/chat",
        json=payload,
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()
