from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, HttpUrl


class EngagementMetrics(BaseModel):
    likes: str = "0"
    comments: str = "0"


class IngestRequest(BaseModel):
    id: str
    video: HttpUrl
    content_url: Optional[HttpUrl] = None
    platform: str = Field(pattern="^(instagram|tiktok)$")
    caption: str = ""
    engagement: Dict[str, EngagementMetrics] = Field(default_factory=dict)


class IngestResponse(BaseModel):
    job_id: str
    status: str = "queued"


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    answer: str
    context_ids: List[str] = Field(default_factory=list)


class DedupRequest(BaseModel):
    message_id: str = Field(min_length=1)


class DedupResponse(BaseModel):
    duplicate: bool
    message_id: str


class DedupHealthResponse(BaseModel):
    status: str


class ErrorResponse(BaseModel):
    code: str
    message: str
    timestamp: datetime
