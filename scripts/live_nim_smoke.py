"""Minimal credential-safe smoke test for an OpenAI-compatible NVIDIA NIM."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv


def chat_endpoint(base_url: str) -> str:
    url = base_url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return f"{url}/chat/completions"
    return f"{url}/v1/chat/completions"


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(project_root / ".env", override=False)

    model = os.getenv("MODEL_ID", "").strip()
    api_key = os.getenv("MODEL_API_KEY", "").strip()
    base_url = os.getenv("MODEL_URL", "").strip()
    missing = [
        name
        for name, value in (
            ("MODEL_ID", model),
            ("MODEL_API_KEY", api_key),
            ("MODEL_URL", base_url),
        )
        if not value
    ]
    if missing:
        print(json.dumps({"ok": False, "missing": missing}))
        return 2

    endpoint = chat_endpoint(base_url)
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": "Reply with exactly NIM_OK and no other text.",
            }
        ],
        "temperature": 0,
        "top_p": 0.1,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": False,
    }
    try:
        response = httpx.post(
            endpoint,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            json=payload,
            timeout=90,
        )
        response.raise_for_status()
        body = response.json()
        choice = body["choices"][0]
        message = choice["message"]
        content = str(message.get("content") or "").strip()
        reasoning = str(message.get("reasoning_content") or "").strip()
        finish_reason = str(choice.get("finish_reason") or "")
    except Exception as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "endpoint_host": urlparse(endpoint).netloc,
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:500],
                }
            )
        )
        return 1

    print(
        json.dumps(
            {
                "ok": bool(content),
                "endpoint_host": urlparse(endpoint).netloc,
                "model": model,
                "response_matches": content == "NIM_OK",
                "response_length": len(content),
                "reasoning_length": len(reasoning),
                "finish_reason": finish_reason,
            }
        )
    )
    return 0 if content else 1


if __name__ == "__main__":
    sys.exit(main())
