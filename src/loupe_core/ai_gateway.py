"""Optional stateless AI Feedback Gateway client (OpenAI-compatible).

When AI_BASE_URL is unset/empty, returns None so self-hosters operate 100% offline.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any


class AIFeedbackGateway:
    """Stateless client for Loupe AI Feedback Gateway or local Ollama/vLLM."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str = "loupe-skin-vision-v1",
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = (base_url or "").strip().rstrip("/")
        self.api_key = (api_key or "").strip()
        self.model = model
        self.timeout_s = timeout_s

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> AIFeedbackGateway:
        cfg = os.environ if env is None else env
        return cls(
            base_url=cfg.get("AI_BASE_URL", ""),
            api_key=cfg.get("AI_API_KEY", ""),
            model=cfg.get("AI_MODEL", "loupe-skin-vision-v1"),
        )

    @property
    def enabled(self) -> bool:
        return bool(self.base_url)

    def generate_feedback(
        self,
        metrics: dict[str, Any],
        telemetry: dict[str, Any] | None = None,
    ) -> str | None:
        """Send optical metrics to the stateless AI gateway and return markdown feedback."""
        if not self.enabled:
            return None

        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are Artaria Loupe's cosmetic skin appearance assistant summarizing calibrated "
                        "Artaria Loupe multi-spectral optical metrics. Be concise and objective, focus "
                        "strictly on cosmetic appearance trends, never diagnose diseases or make "
                        "medical claims, and note that this is not a medical evaluation or diagnosis."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {"metrics": metrics, "telemetry": telemetry or {}},
                        sort_keys=True,
                    ),
                },
            ],
        }

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        choices = body.get("choices") or []
        if not choices:
            return None
        message = choices[0].get("message") or {}
        content = message.get("content")
        return str(content) if content is not None else None
