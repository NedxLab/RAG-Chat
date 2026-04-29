from fastapi.testclient import TestClient

from app.api.dependencies import get_dedup_service
from app.api.main import app


class FakeDedupService:
    def __init__(self, duplicate: bool = False, status: str = "ok") -> None:
        self.duplicate = duplicate
        self.status = status
        self.message_ids: list[str] = []

    async def check_and_store(self, message_id: str) -> bool:
        self.message_ids.append(message_id)
        return self.duplicate

    async def health(self) -> dict[str, str]:
        return {"status": self.status}


def test_webhook_dedup_returns_duplicate_status() -> None:
    service = FakeDedupService(duplicate=True)
    app.dependency_overrides[get_dedup_service] = lambda: service
    client = TestClient(app)

    response = client.post("/api/v1/webhook/dedup", json={"message_id": "mid.123"})

    app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.json() == {"duplicate": True, "message_id": "mid.123"}
    assert service.message_ids == ["mid.123"]


def test_webhook_dedup_health() -> None:
    app.dependency_overrides[get_dedup_service] = lambda: FakeDedupService(status="ok")
    client = TestClient(app)

    response = client.get("/api/v1/webhook/dedup/health")

    app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
