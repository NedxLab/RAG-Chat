from app.db.chroma_repository import ChromaRepository
from app.workers.tasks import process_ingestion_task


def main() -> None:
    repo = ChromaRepository()
    records = repo.collection.get(include=["metadatas"])
    for metadata in records.get("metadatas", []):
        if not metadata:
            continue
        payload = {
            "id": metadata.get("id"),
            "video": metadata.get("video"),
            "content_url": metadata.get("content_url"),
            "platform": metadata.get("platform", "instagram"),
            "caption": metadata.get("caption", ""),
            "engagement": metadata.get("engagement", {}),
        }
        process_ingestion_task.delay(payload)


if __name__ == "__main__":
    main()
