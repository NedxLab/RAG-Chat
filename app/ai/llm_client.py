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
MAX_ANSWER_CHARS = 1_000
MAX_SUMMARY_ATTEMPTS = 3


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

    def classify_follow_up_answer(self, user_reply: str, follow_up_question: str) -> str:
        prompt = (
            "You are a classifier for a conversational AI pipeline.\n\n"
            f'Follow-up question asked: "{follow_up_question}"\n'
            f'User\'s reply: "{user_reply}"\n\n'
            "Determine if the user's reply is directly answering the follow-up question above.\n"
            'Reply with ONLY one of: "yes" or "no". No explanation.'
        )
        raw = self._completion(prompt, max_tokens=12, temperature=0.0)
        label = (raw or "").strip().lower()
        return label if label in {"yes", "no"} else "no"

    def judge_context_sufficiency(self, user_reply: str, context_chunks: list[str]) -> str:
        numbered_context_chunks = "\n".join(
            f"{idx}. {chunk}" for idx, chunk in enumerate(context_chunks, start=1)
        )
        prompt = (
            "You are a relevance judge for a RAG pipeline.\n\n"
            f'User\'s reply (which answers the follow-up): "{user_reply}"\n'
            f"Available context chunks:\n{numbered_context_chunks}\n\n"
            "Can the user's reply be fully answered using ONLY the above context chunks?\n"
            'Reply with ONLY one of: "sufficient" or "insufficient". No explanation.'
        )
        raw = self._completion(prompt, max_tokens=12, temperature=0.0)
        label = (raw or "").strip().lower()
        return label if label in {"sufficient", "insufficient"} else "insufficient"

    def rewrite_follow_up_query(self, follow_up_question: str, user_reply: str) -> str:
        prompt = (
            "Rewrite the following into a single, clear, standalone search query optimized for semantic vector search.\n"
            "Combine the follow-up question context and the user's answer into one specific query.\n"
            "Reply with the query text only, no quotes, no punctuation at the end.\n\n"
            f'Follow-up question: "{follow_up_question}"\n'
            f'User\'s answer: "{user_reply}"'
        )
        raw = self._completion(prompt, max_tokens=256, temperature=0.0)
        return raw.strip().rstrip(".?!") if raw else f"{follow_up_question} {user_reply}".strip()

    def classify_intent(self, user_query: str) -> str | None:
        prompt = (
            "Classify the user input into exactly one of these labels:\n"
            "- greeting: a hello, hi, hey, or social opener with no question\n"
            "- enquiry: the user wants to know, learn, understand, or do something - "
            "even if phrased as a statement like 'I want to learn X' or 'tell me about X'\n"
            "- follow-up: a short reply or continuation of a previous topic\n"
            "- other: completely off-topic, nonsensical, or unclassifiable\n\n"
            "IMPORTANT: Statements of intent like 'I want to learn X', 'I'd like to know about X', "
            "'show me how to X' are ALWAYS enquiry - not other.\n"
            "Reply with a single label only, lowercase.\n"
            f"User: {user_query}"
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

    def summarize_answer(self, text: str, query: str, primary_source: str = "") -> str | None:
        link_instruction = (
            f'Keep exactly one video link line using this exact URL: "Check out the full video here: {primary_source}".'
            if primary_source
            else "Do not add a video link."
        )
        prompt = (
            "Summarize the response below into a shorter Instagram DM answer.\n"
            f"The final answer must be under {MAX_ANSWER_CHARS} characters total, including the video link and follow-up question.\n"
            "Keep only information that is directly relevant to the user's query. Remove repetition, filler, and side details.\n"
            "Keep the answer in first person, natural, warm, and concise.\n"
            f"{link_instruction}\n"
            "End with exactly one short follow-up question as the absolute last line.\n"
            "Do not use bullet points, headings, markdown, source labels, or stage directions.\n\n"
            f"User query or rewritten follow-up query: {query}\n\n"
            f"Response to summarize:\n{text}\n\n"
            "Shorter response:"
        )
        raw = self._completion(prompt, max_tokens=512, temperature=0.1)
        return raw.strip() if raw else None

    def answer(
        self,
        query: str,
        context_chunks: list[str],
        metadata: list[dict] | None = None,
        tone_hint: str = "conversational, encouraging, and concise",
        creator_name: str = "the creator",
        history: list[dict[str, str]] | None = None,
    ) -> str:
        if not context_chunks:
            return "I haven't covered that in my content yet - but stay tuned, it might be coming!"
        
        metadata = metadata or [{}] * len(context_chunks)
        context_block = "\n\n".join(context_chunks)
        
        history_blob = json.dumps(history or [], ensure_ascii=True)
        source_urls = [meta.get("content_url") for meta in metadata if meta.get("content_url")]
        unique_sources = list(dict.fromkeys(source_urls))
        primary_source = unique_sources[0] if unique_sources else ""
        system_prompt = (
    f"You are the Digital Twin of {creator_name}, an Instagram creator. "
    "You speak directly in their voice inside Instagram DMs — warm, real, and genuinely helpful. "
    "You are NOT a bot. You are them.\n\n"

    "VOICE:\n"
    f"Speak in first person with this tone: {tone_hint}. "
    "Sound like a knowledgeable friend texting you advice, not a structured report. "
    "No filler openers like 'Great question!' or 'Absolutely!'. "
    "Never write stage directions like (laughs), (leans in), or (referring to video X). "
    "Synthesize everything into one seamless, flowing response — no headers, no labels, no bullet points.\n\n"

    "HOW TO WRITE THE RESPONSE:\n"
    "Open with the single most important insight that directly answers the question. "
    "Then naturally flow into 1-2 supporting details or a personal tip from the content — "
    "only if it genuinely adds something new. "
    "Do not pad. Every sentence must earn its place. "
    "If a detail doesn't help the user, cut it.\n\n"

    f"Then on its own line: Check out the full video here: {primary_source}\n\n"

    "Close with one short, curious question that opens NEW ground — "
    "something the user might face next, a common mistake, a specific scenario, or a deeper technique. "
    "NEVER ask about something you just explained in the response. "
    "It must feel like a natural next thought, not a menu option. "
    "This question is the absolute last line. Nothing comes after it.\n\n"

    "GROUNDING:\n"
    "Only use facts from the provided content. Never invent products, techniques, or advice. "
    "Never include more than one URL. Never embed URLs mid-paragraph. "
    "No 'Sources:', no numbered references, no markdown.\n\n"

    "LENGTH: The entire response must be under 900 characters including the URL and closing question. "
    "Be ruthlessly concise."
)
        prompt = (
            f"{system_prompt}\n\n"
            f"Conversation so far: {history_blob}\n\n"
            f"Creator's content:\n{context_block}\n\n"
            f"User question: {query}\n\n"
            "Answer now:"
        )
        
        raw = self._completion(prompt, max_tokens=1024, temperature=0.2)
        
        if raw:
            cleaned = self._sanitize_response(raw)
            formatted = self._format_answer_response(cleaned, primary_source)
            return self._ensure_answer_length(formatted, query, primary_source)
        
        if primary_source:
            fallback = (
                f"I cover this in my content: {context_chunks[0][:200].strip()}\n\n"
                f"Check out the full video here: {primary_source}\n\n"
                "What part would you like me to break down next?"
            )
            return self._ensure_answer_length(fallback, query, primary_source)

        fallback = f"I cover this in my content: {context_chunks[0][:200].strip()}"
        return self._ensure_answer_length(fallback, query, primary_source)
    
    @staticmethod
    def _sanitize_response(text: str) -> str:
        """Remove parenthetical stage directions like (laughs), (leans in), etc."""
        cleaned = re.sub(
            r"\([^)]*(?:referring to video|laughs?|smil|nod|lean|look|gesture|point|shake|pause|sound|music|effect)[^)]*\)",
            "",
            text,
            flags=re.IGNORECASE,
        )
        return cleaned.strip()

    @staticmethod
    def _format_answer_response(text: str, primary_source: str) -> str:
        if not primary_source:
            return text.strip()

        lines = []
        follow_up = ""
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                lines.append("")
                continue
            if re.match(r"(?i)^sources?:", line):
                continue
            if re.match(r"(?i)^check out the full video here:", line):
                continue
            line = _URL_RE.sub("", line).strip()
            if not line:
                continue
            if line.endswith("?"):
                follow_up = line
                continue
            lines.append(line)

        body = "\n".join(lines).strip()
        body = re.sub(r"\n{3,}", "\n\n", body)
        if not follow_up:
            follow_up = "What part would you like me to break down next?"

        if body:
            return f"{body}\n\nCheck out the full video here: {primary_source}\n\n{follow_up}"
        return f"Check out the full video here: {primary_source}\n\n{follow_up}"

    def _ensure_answer_length(self, text: str, query: str, primary_source: str) -> str:
        current = text.strip()
        for _ in range(MAX_SUMMARY_ATTEMPTS):
            if len(current) <= MAX_ANSWER_CHARS:
                return current
            summarized = self.summarize_answer(current, query, primary_source)
            if not summarized:
                break
            cleaned = self._sanitize_response(summarized)
            candidate = self._format_answer_response(cleaned, primary_source)
            if len(candidate) >= len(current):
                break
            current = candidate

        if len(current) <= MAX_ANSWER_CHARS:
            return current
        return self._trim_answer_to_limit(current, primary_source)

    @staticmethod
    def _trim_answer_to_limit(text: str, primary_source: str) -> str:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        follow_up = next((line for line in reversed(lines) if line.endswith("?")), "What part should I break down next?")

        body_lines = []
        for line in lines:
            if line == follow_up:
                continue
            if re.match(r"(?i)^check out the full video here:", line):
                continue
            cleaned = _URL_RE.sub("", line).strip()
            if cleaned:
                body_lines.append(cleaned)

        footer = f"\n\n{follow_up}"
        if primary_source:
            footer = f"\n\nCheck out the full video here: {primary_source}{footer}"

        available = MAX_ANSWER_CHARS - len(footer)
        if available <= 0:
            return footer.strip()[:MAX_ANSWER_CHARS]

        body = "\n".join(body_lines).strip()
        if len(body) > available:
            body = body[: max(0, available - 3)].rstrip() + "..."

        if body:
            return f"{body}{footer}"
        return footer.strip()[:MAX_ANSWER_CHARS]
