import asyncio

from app.api.schemas import ChatRequest
from app.services.search_service import SearchService


class FakeMemory:
    def __init__(self) -> None:
        self.messages: list[tuple[str, str, str]] = []

    def get_history(self, session_id: str) -> list[dict]:
        return []

    def add_message(self, session_id: str, role: str, content: str, metadata: dict | None = None) -> None:
        self.messages.append((session_id, role, content))


class FakeRepo:
    def query(self, query: str, limit: int = 3) -> dict:
        return {
            "documents": [["matched creator content"]],
            "ids": [["doc-1"]],
            "metadatas": [[{"content_url": "https://example.com/reel"}]],
        }


class FakeLLM:
    def __init__(self) -> None:
        self.rewrite_calls: list[str] = []

    def classify_intent(self, text: str) -> str:
        return "other"

    def rewrite_query(self, message: str, history: list[dict]) -> str:
        self.rewrite_calls.append(message)
        return message

    def answer(self, query: str, docs: list[str], metadata: list[dict], history: list[dict]) -> str:
        return (
            "I cover this in my content.\n\n"
            "Check out the full video here: https://example.com/reel\n\n"
            "Want the beginner version?"
        )

    def suggest_rephrase(self, message: str) -> str:
        return "Could you rephrase that?"


def test_intent_keyword_safety_net_classifies_learning_statement_as_enquiry() -> None:
    service = object.__new__(SearchService)
    service.llm = FakeLLM()

    classification = service._classify("I want to learn how to make up", [])

    assert classification == "enquiry"
    assert service.llm.rewrite_calls == []


def test_other_classification_attempts_retrieval_before_rephrase() -> None:
    service = object.__new__(SearchService)
    service.llm = FakeLLM()
    service.repo = FakeRepo()
    service.memory = FakeMemory()

    response = asyncio.run(service.chat(ChatRequest(session_id="s1", message="random phrasing")))

    assert response.context_ids == ["doc-1"]
    assert "matched creator content" not in response.answer
    assert service.llm.rewrite_calls == ["random phrasing"]
