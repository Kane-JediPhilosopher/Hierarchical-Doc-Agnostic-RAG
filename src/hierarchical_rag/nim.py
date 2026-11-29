"""NVIDIA NIM chat-model construction from explicit environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


def openai_base_url(url: str) -> str:
    value = url.rstrip("/")
    if value.endswith("/chat/completions"):
        value = value[: -len("/chat/completions")]
    if not value.endswith("/v1"):
        value = f"{value}/v1"
    return value


def create_nim_chat_model(
    *,
    env_file: str | Path | None = None,
    request_timeout: float = 120,
) -> ChatOpenAI:
    if env_file is not None:
        load_dotenv(Path(env_file), override=False)

    model = os.getenv("MODEL_ID", "").strip()
    api_key = os.getenv("MODEL_API_KEY", "").strip()
    url = os.getenv("MODEL_URL", "").strip()
    missing = [
        name
        for name, value in (
            ("MODEL_ID", model),
            ("MODEL_API_KEY", api_key),
            ("MODEL_URL", url),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(f"Missing NIM configuration: {', '.join(missing)}")

    options = {
        "model": model,
        "api_key": api_key,
        "base_url": openai_base_url(url),
        "temperature": 0,
        "top_p": 0.1,
        "timeout": request_timeout,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }
    return ChatOpenAI(
        **options,
    )
