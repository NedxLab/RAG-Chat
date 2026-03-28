from datetime import datetime
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class ProcessedVideo(BaseModel):
    id: str
    video: str
    content_url: Optional[str] = None
    platform: str
    caption: str = ""
    engagement: Dict[str, Any] = Field(default_factory=dict)
    transcript: Optional[str] = None
    ocr_text: Optional[str] = None
    created_at: datetime
    pipeline_version: str
    needs_reprocessing: bool = False
