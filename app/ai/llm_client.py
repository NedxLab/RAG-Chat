import json
import logging
import re
from typing import Any

import httpx

from app.ai.schemas import FusionOutput
from app.core.config import get_settings

logger = logging.getLogger(__name__)

_JSON_FENCE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
_URL_RE = re.compile(r"https?://[^\s\]]+")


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

    def classify_intent(self, user_query: str) -> str | None:
        prompt = (
            "Classify the user input into exactly one of: greeting, enquiry, follow-up, other.\n"
            "Assume the input does NOT include any greeting phrase, question prefix, or follow-up prefix.\n"
            "Reply with a single label only."
            f"\nUser: {user_query}"
        )
        raw = self._completion(prompt, max_tokens=12, temperature=0.0)
        if not raw:
            return None
        label = raw.strip().lower()
        if label in {"greeting", "enquiry", "follow-up", "other"}:
            return label
        return None

    def suggest_rephrase(self, user_query: str) -> str | None:
        prompt = (
            "Write a short, friendly follow-up that helps the user rephrase their question clearly.\n"
            "Ask 1 concise clarification question and give 1 example of a well-formed question.\n"
            "Do not mention internal system details. Keep it under 2 sentences.\n"
            f"User: {user_query}"
        )
        raw = self._completion(prompt, max_tokens=120, temperature=0.3)
        return raw.strip() if raw else None

    def answer(
        self,
        query: str,
        context_chunks: list[str],
        metadata: list[dict] | None = None,
        tone_hint: str = "creator-like",
        history: list[dict[str, str]] | None = None,
    ) -> str:
        if not context_chunks:
            return "I haven't covered that topic in my videos yet!"
        
        metadata = metadata or [{}] * len(context_chunks)
        # Build context without inline URLs to reduce duplicated links in the response
        context_with_sources = []
        for i, chunk in enumerate(context_chunks):
            context_with_sources.append(f"({i+1}) {chunk}")
        
        history_blob = json.dumps(history or [], ensure_ascii=True)
        source_urls = [meta.get("content_url") for meta in metadata if meta.get("content_url")]
        unique_sources = list(dict.fromkeys(source_urls))
        sources_block = "\n".join(f"{idx+1}. {url}" for idx, url in enumerate(unique_sources))

        system_prompt = (
            "You are an AI Support Assistant for a Creator's Instagram. "
            "Your goal is to help users by referencing content and answering questions based on the creator's videos.\n\n"
            "CRITICAL RULES:\n"
            "1. GROUNDEDNESS: Only answer based on the provided video context. "
            "If the information is not in the context, say exactly: \"I haven't touched on that in my videos yet!\"\n"
            "2. CITATIONS: Every answer MUST include exactly one source link from the video metadata.\n"
            "3. NO STAGE DIRECTIONS: Remove all parentheses with actions like (laughs), (leaning forward), etc. "
            "Convey emotion and tone through your words, not descriptions.\n"
            "4. DIRECTNESS: Answer the user's specific question first, then you can expand.\n\n"
            "RESPONSE FORMAT:\n"
            "[Direct, friendly answer to the question]\n\n"
            "Check out the full video here: [content_url]\n\n, use the content_url field in the metadata if available. If no content_url is available, omit this line.\n\n"
            "[Brief call-to-action or follow-up]"
        )
        prompt = (
            f"{system_prompt}\n\n"
            f"Conversation so far: {history_blob}\n\n"
            f"Creator's content:\n{chr(10).join(context_with_sources)}\n\n"
            f"Source URLs:\n{sources_block}\n\n"
            f"User question: {query}\n\n"
            "Answer now:"
        )
        
        raw = self._completion(prompt, max_tokens=1024, temperature=0.2)
        
        if raw:
            # Sanitize response: remove parenthetical stage directions
            cleaned = self._sanitize_response(raw)
            return self._ensure_single_source_link(cleaned, unique_sources)
        
        # Fallback with link if available
        fallback_link = unique_sources[0] if unique_sources else None
        if fallback_link:
            return f"Based on my content: {context_chunks[0][:200]}\n\nCheck out the full video here: [{fallback_link}]"

        return f"Based on my content: {context_chunks[0][:200]}"
    
    @staticmethod
    def _sanitize_response(text: str) -> str:
        """Remove parenthetical stage directions like (laughs), (leans in), etc."""
        # Remove patterns like (word), (multiple words), etc. that are common stage directions
        cleaned = re.sub(r'\([^)]*(?:laughs?|smil|nod|lean|look|gesture|point|shake|pause|sound|music|effect)[^)]*\)', '', text, flags=re.IGNORECASE)
        return cleaned.strip()

    @staticmethod
    def _ensure_single_source_link(text: str, sources: list[str]) -> str:
        primary = sources[0] if sources else None
        if not primary:
            return text.strip()

        # Strip any URLs and "Sources:" lines to avoid duplication.
        cleaned = _URL_RE.sub("", text)
        cleaned = re.sub(r"(?im)^\s*sources?:.*$", "", cleaned)
        cleaned = re.sub(r"(?im)^\s*check out the full video here:.*$", "", cleaned)
        cleaned = cleaned.strip()

        if cleaned:
            return f"{cleaned}\n\nCheck out the full video here: [{primary}]"
        return f"Check out the full video here: [{primary}]"
