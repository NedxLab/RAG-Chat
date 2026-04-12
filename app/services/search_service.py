import logging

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

def _is_follow_up(text: str, history: list[dict[str, str]]) -> bool:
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

    def _classify(self, text: str, history: list[dict[str, str]]) -> str:
        if _is_greeting(text):
            return "greeting"
        if _is_follow_up(text, history):
            return "follow-up"
        if _is_enquiry(text):
            return "enquiry"
        llm_label = self.llm.classify_intent(text)
        return llm_label or "other"

    async def chat(self, request: ChatRequest) -> ChatResponse:
        history = self.memory.get_history(request.session_id)
        classification = self._classify(request.message, history)

        if classification == "greeting":
            answer = "Hi! Welcome! How can I help you today?"
            self.memory.add_message(request.session_id, "user", request.message)
            self.memory.add_message(request.session_id, "assistant", answer)
            return ChatResponse(answer=answer, context_ids=[])

        if classification == "other":
            answer = (
                self.llm.suggest_rephrase(request.message)
                or "Could you rephrase that with a bit more detail so I can help?"
            )
            self.memory.add_message(request.session_id, "user", request.message)
            self.memory.add_message(request.session_id, "assistant", answer)
            return ChatResponse(answer=answer, context_ids=[])

        history_context = history[-5:] if classification == "follow-up" else []
        standalone_query = self.llm.rewrite_query(request.message, history_context)
        results = self.repo.query(standalone_query, limit=3)
        docs = (results.get("documents") or [[]])[0]
        ids = (results.get("ids") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]

        if not docs:
            answer = "I haven't touched on that in my videos yet!"
        else:
            try:
                answer = self.llm.answer(standalone_query, docs, metadata=metadatas, history=history_context)
            except Exception as exc:  # noqa: BLE001
                logger.warning("LLM answer failed; retrying", extra={"extra_data": {"error": str(exc)}})
                try:
                    answer = self.llm.answer(standalone_query, docs, metadata=metadatas, history=history_context)
                except Exception:
                    answer = f"Summary fallback: {docs[0][:400]}"

        self.memory.add_message(request.session_id, "user", request.message)
        self.memory.add_message(request.session_id, "assistant", answer)
        return ChatResponse(answer=answer, context_ids=ids)
