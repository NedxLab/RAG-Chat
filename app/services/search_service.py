import logging
import re
from typing import Any

from app.ai.llm_client import LLMClient
from app.api.schemas import ChatRequest, ChatResponse
from app.db.chroma_repository import ChromaRepository
from app.services.memory_service import MemoryService

logger = logging.getLogger(__name__)

GREETING_PHRASES = {
    "hi",
    "hello",
    "hey",
    "yo",
    "sup",
    "good morning",
    "good afternoon",
    "good evening",
}

QUESTION_PREFIXES = (
    "how",
    "what",
    "why",
    "when",
    "where",
    "which",
    "can",
    "could",
    "should",
    "do",
    "does",
    "is",
    "are",
    "will",
    "would",
)

FOLLOW_UP_PREFIXES = (
    "and ",
    "also ",
    "what about",
    "what if",
    "then ",
    "so ",
    "ok ",
    "okay ",
    "cool ",
    "thanks",
    "thank you",
    "btw ",
    "by the way ",
    "can you",
    "could you",
    "tell me more",
    "more ",
    "another ",
    "next ",
    "why ",
    "how about",
    "what else",
    "which one",
    "does that",
    "do that",
    "is that",
    "are those",
)

_INTENT_KEYWORDS = re.compile(
    r"\b(how|what|when|where|who|why|can i|could you|tell me|show me|"
    r"i want|i need|i'd like|i would like|teach me|explain|learn|help me)\b",
    re.IGNORECASE,
)


def _normalize(text: str) -> str:
    return " ".join(text.lower().strip().split())


def _is_greeting(text: str) -> bool:
    normalized = _normalize(text)
    if not normalized:
        return False
    if normalized in GREETING_PHRASES:
        return True
    return any(normalized.startswith(f"{phrase} ") for phrase in GREETING_PHRASES)


def _looks_like_question(text: str) -> bool:
    normalized = _normalize(text)
    return "?" in text or normalized.startswith(QUESTION_PREFIXES)

def _is_follow_up(text: str, history: list[dict[str, Any]]) -> bool:
    if not history:
        return False
    normalized = _normalize(text)
    if any(normalized.startswith(prefix) for prefix in FOLLOW_UP_PREFIXES):
        return True
    words = normalized.split()
    if len(words) <= 8 and any(word in {"it", "that", "those", "them", "this", "these", "again"} for word in words):
        return True
    return False


def _is_enquiry(text: str) -> bool:
    normalized = _normalize(text)
    if not normalized:
        return False
    return _looks_like_question(normalized)


class SearchService:
    def __init__(self) -> None:
        self.repo = ChromaRepository()
        self.llm = LLMClient()
        self.memory = MemoryService()

    def _classify(self, text: str, history: list[dict[str, Any]]) -> str:
        if _is_greeting(text):
            return "greeting"
        if _is_follow_up(text, history):
            return "follow-up"
        if _is_enquiry(text):
            return "enquiry"
        if _INTENT_KEYWORDS.search(text):
            return "enquiry"
        llm_label = self.llm.classify_intent(text)
        return llm_label or "enquiry"

    @staticmethod
    def _latest_assistant_context(history: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not history or history[0].get("role") != "assistant":
            return None
        metadata = history[0].get("metadata") or {}
        return metadata if metadata.get("follow_up_question") else None

    @staticmethod
    def _extract_follow_up_question(answer: str) -> str | None:
        for line in reversed([line.strip() for line in answer.splitlines() if line.strip()]):
            if line.endswith("?"):
                return line
        return None

    def _answer_from_context(
        self,
        query: str,
        docs: list[str],
        ids: list[str],
        metadatas: list[dict[str, Any]],
        history_context: list[dict[str, Any]],
        session_id: str,
        user_message: str,
    ) -> ChatResponse:
        if not docs:
            answer = "I haven't covered that in my content yet - but stay tuned, it might be coming!"
        else:
            try:
                answer = self.llm.answer(query, docs, metadata=metadatas, history=history_context)
            except Exception as exc:  # noqa: BLE001
                logger.warning("LLM answer failed; retrying", extra={"extra_data": {"error": str(exc)}})
                try:
                    answer = self.llm.answer(query, docs, metadata=metadatas, history=history_context)
                except Exception:
                    answer = f"Summary fallback: {docs[0][:400]}"

        assistant_metadata = {
            "follow_up_question": self._extract_follow_up_question(answer),
            "context_chunks": docs,
            "context_ids": ids,
            "metadata": metadatas,
            "query": query,
        }
        self.memory.add_message(session_id, "user", user_message)
        self.memory.add_message(session_id, "assistant", answer, metadata=assistant_metadata)
        return ChatResponse(answer=answer, context_ids=ids)

    def _route_follow_up_reply(
        self,
        request: ChatRequest,
        previous: dict[str, Any],
        history: list[dict[str, Any]],
    ) -> tuple[str, list[str] | None, list[str] | None, list[dict[str, Any]] | None, str]:
        follow_up_question = str(previous.get("follow_up_question") or "")
        context_chunks = list(previous.get("context_chunks") or [])
        classification = self.llm.classify_follow_up_answer(request.message, follow_up_question)

        if classification != "yes":
            logger.debug(
                "Follow-up reply classification",
                extra={"extra_data": {"answers_follow_up": classification, "route": "new_retrieval"}},
            )
            standalone_query = self.llm.rewrite_query(request.message, [])
            return standalone_query, None, None, None, "new_retrieval"

        sufficiency = self.llm.judge_context_sufficiency(request.message, context_chunks)
        if sufficiency == "sufficient":
            logger.debug(
                "Follow-up reply classification",
                extra={"extra_data": {"answers_follow_up": classification, "sufficiency": sufficiency, "route": "reuse_context"}},
            )
            query = f"{follow_up_question} {request.message}".strip()
            return (
                query,
                context_chunks,
                list(previous.get("context_ids") or []),
                list(previous.get("metadata") or []),
                "reuse_context",
            )

        rewritten = self.llm.rewrite_follow_up_query(follow_up_question, request.message)
        logger.debug(
            "Follow-up reply classification",
            extra={"extra_data": {"answers_follow_up": classification, "sufficiency": sufficiency, "route": "reretrieve"}},
        )
        return rewritten, None, None, None, "reretrieve"

    async def chat(self, request: ChatRequest) -> ChatResponse:
        history = self.memory.get_history(request.session_id)
        previous_assistant = self._latest_assistant_context(history)

        if previous_assistant:
            standalone_query, cached_docs, cached_ids, cached_metadata, route = self._route_follow_up_reply(
                request,
                previous_assistant,
                history,
            )
            history_context = history[:5]
            if route == "reuse_context":
                return self._answer_from_context(
                    standalone_query,
                    cached_docs or [],
                    cached_ids or [],
                    cached_metadata or [],
                    history_context,
                    request.session_id,
                    request.message,
                )

            results = self.repo.query(standalone_query, limit=3)
            docs = (results.get("documents") or [[]])[0]
            ids = (results.get("ids") or [[]])[0]
            metadatas = (results.get("metadatas") or [[]])[0]
            return self._answer_from_context(
                standalone_query,
                docs,
                ids,
                metadatas,
                history_context if route == "reretrieve" else [],
                request.session_id,
                request.message,
            )

        classification = self._classify(request.message, history)
        logger.debug("Chat message classified", extra={"extra_data": {"classification": classification}})
        if classification == "greeting":
            answer = "Hi! Welcome! How can I help you today?"
            self.memory.add_message(request.session_id, "user", request.message)
            self.memory.add_message(request.session_id, "assistant", answer)
            return ChatResponse(answer=answer, context_ids=[])

        if classification == "other":
            standalone_query = self.llm.rewrite_query(request.message, history[:5])
            results = self.repo.query(standalone_query, limit=3)
            docs = (results.get("documents") or [[]])[0]
            ids = (results.get("ids") or [[]])[0]
            metadatas = (results.get("metadatas") or [[]])[0]

            if docs:
                return self._answer_from_context(
                    standalone_query,
                    docs,
                    ids,
                    metadatas,
                    [],
                    request.session_id,
                    request.message,
                )

            answer = (
                self.llm.suggest_rephrase(request.message)
                or "Could you rephrase that with a bit more detail so I can help?"
            )
            self.memory.add_message(request.session_id, "user", request.message)
            self.memory.add_message(request.session_id, "assistant", answer)
            return ChatResponse(answer=answer, context_ids=[])

        history_context = history[:5] if classification == "follow-up" else []
        standalone_query = self.llm.rewrite_query(request.message, history_context)
        results = self.repo.query(standalone_query, limit=3)
        docs = (results.get("documents") or [[]])[0]
        ids = (results.get("ids") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]

        return self._answer_from_context(
            standalone_query,
            docs,
            ids,
            metadatas,
            history_context,
            request.session_id,
            request.message,
        )
