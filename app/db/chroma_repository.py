import logging
import os
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.utils.embedding_functions import onnx_mini_lm_l6_v2

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class ChromaRepository:
    def __init__(self) -> None:
        settings = get_settings()
        self._ensure_persist_dirs(settings)
        self._patch_onnx_cache_path(settings)

        self._client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        self._collection: Collection = self._client.get_or_create_collection(
            name=settings.chroma_collection, metadata={"hnsw:space": "cosine"}
        )

    def _ensure_persist_dirs(self, settings: Any) -> None:
        Path(settings.chroma_persist_dir).expanduser().resolve().mkdir(parents=True, exist_ok=True)
        Path(settings.data_cache_dir).expanduser().resolve().mkdir(parents=True, exist_ok=True)

    def _patch_onnx_cache_path(self, settings: Any) -> None:
        target_cache = Path(settings.data_cache_dir).expanduser().resolve() / "chroma" / "onnx_models" / onnx_mini_lm_l6_v2.ONNXMiniLM_L6_V2.MODEL_NAME
        target_cache.parent.mkdir(parents=True, exist_ok=True)

        onnx_mini_lm_l6_v2.ONNXMiniLM_L6_V2.DOWNLOAD_PATH = target_cache
        os.environ.setdefault("CHROMA_DOWNLOAD_PATH", str(target_cache))

    @property
    def collection(self) -> Collection:
        return self._collection

    def exists(self, item_id: str, url: str) -> bool:
        by_id = self._collection.get(ids=[item_id])
        if by_id.get("ids"):
            return True
        by_meta_id = self._collection.get(where={"id": item_id})
        if by_meta_id.get("ids"):
            return True
        by_video = self._collection.get(where={"video": url})
        return bool(by_video.get("ids"))

    def upsert_document(self, item_id: str, text: str, metadata: dict[str, Any]) -> None:
        self._collection.upsert(ids=[item_id], documents=[text], metadatas=[metadata])

    def upsert_documents(self, ids: list[str], documents: list[str], metadatas: list[dict[str, Any]]) -> None:
        if not ids or not documents or not metadatas:
            return
        if not (len(ids) == len(documents) == len(metadatas)):
            raise ValueError("ids, documents, and metadatas must be the same length")
        self._collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    def query(self, query: str, limit: int = 3) -> dict[str, Any]:
        return self._collection.query(query_texts=[query], n_results=limit, include=["documents", "metadatas"])
