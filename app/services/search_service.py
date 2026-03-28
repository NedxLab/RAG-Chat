import logging

from app.ai.llm_client import LLMClient
from app.api.schemas import ChatRequest, ChatResponse
from app.db.chroma_repository import ChromaRepository
from app.services.memory_service import MemoryService

logger = logging.getLogger(__name__)


class SearchService:
    def __init__(self) -> None:
        self.repo = ChromaRepository()
        self.llm = LLMClient()
        self.memory = MemoryService()

    async def chat(self, request: ChatRequest) -> ChatResponse:
        history = self.memory.get_history(request.session_id)
        standalone_query = self.llm.rewrite_query(request.message, history[-5:])
        results = self.repo.query(standalone_query, limit=3)
        docs = (results.get("documents") or [[]])[0]
        ids = (results.get("ids") or [[]])[0]
        if not docs:
            answer = "No matching content found."
        else:
            try:
                answer = self.llm.answer(standalone_query, docs)
            except Exception as exc:  # noqa: BLE001
                logger.warning("LLM answer failed; retrying", extra={"extra_data": {"error": str(exc)}})
                try:
                    answer = self.llm.answer(standalone_query, docs)
                except Exception:
                    answer = f"Summary fallback: {docs[0][:400]}"

        self.memory.add_message(request.session_id, "user", request.message)
        self.memory.add_message(request.session_id, "assistant", answer)
        return ChatResponse(answer=answer, context_ids=ids)
