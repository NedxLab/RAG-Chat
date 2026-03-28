import json
import logging
import re

import httpx

from app.ai.schemas import FusionOutput
from app.core.config import get_settings

logger = logging.getLogger(__name__)

_JSON_FENCE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


class LLMClient:
    def __init__(self) -> None:
        settings = get_settings()
        self._base = settings.ollama_base_url.rstrip("/")
        self._model = settings.ollama_model.strip()
        self._enabled = bool(self._model)
        self._timeout = httpx.Timeout(120.0, connect=10.0)

    def _completion(self, prompt: str, *, max_tokens: int = 1024, temperature: float = 0.2) -> str | None:
        if not self._enabled:
            return None
        url = f"{self._base}/v1/completions"
        payload = {
            "model": self._model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        try:
            with httpx.Client(timeout=self._timeout) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("Ollama request failed", extra={"extra_data": {"error": str(exc)}})
            return None

        err = data.get("error")
        if err:
            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            logger.warning("Ollama API error", extra={"extra_data": {"error": msg}})
            return None

        choices = data.get("choices") or []
        if not choices:
            return None
        first = choices[0]
        text = first.get("text") if isinstance(first, dict) else None
        return (text or "").strip() if text is not None else None

    @staticmethod
    def _parse_json_blob(raw: str) -> dict:
        raw = raw.strip()
        m = _JSON_FENCE.search(raw)
        if m:
            raw = m.group(1).strip()
        return json.loads(raw)

    def fuse_content(self, caption: str, transcript: str | None, ocr_text: str | None) -> FusionOutput:
        fallback = FusionOutput(
            clean_text=" ".join([part for part in [caption, transcript or "", ocr_text or ""] if part]).strip(),
            summary=caption[:280],
        )
        prompt = (
            "Create structured JSON with keys clean_text, summary, topics, keywords.\n"
            f"Caption: {caption}\nTranscript: {transcript or ''}\nOCR: {ocr_text or ''}\n"
            "Reply with JSON only, no markdown."
        )
        raw = self._completion(prompt, max_tokens=2048, temperature=0.2)
        if not raw:
            return fallback
        try:
            parsed = self._parse_json_blob(raw)
            return FusionOutput.model_validate(parsed)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Fusion failed, fallback used", extra={"extra_data": {"error": str(exc)}})
            return fallback

    def rewrite_query(self, user_query: str, history: list[dict[str, str]]) -> str:
        prompt = (
            "Rewrite to standalone search query. Reply with the query text only, no quotes.\n"
            f"History: {json.dumps(history, ensure_ascii=True)}\nUser: {user_query}"
        )
        raw = self._completion(prompt, max_tokens=256, temperature=0.0)
        return raw.strip() if raw else user_query

    def answer(self, query: str, context_chunks: list[str], tone_hint: str = "creator-like") -> str:
        if not context_chunks:
            return "No matching content found."
        prompt = (
            "You are the creator. Use the following clips to answer.\n"
            f"Tone: {tone_hint}\nContext: {context_chunks}\nQuestion: {query}"
        )
        raw = self._completion(prompt, max_tokens=1024, temperature=0.2)
        if raw:
            return raw
        return f"Based on your clips: {' '.join(context_chunks[:2])[:600]}"
