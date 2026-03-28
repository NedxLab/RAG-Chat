from typing import Any, Dict, Optional

from pydantic import BaseModel, Field, HttpUrl


class MediaIngestionItem(BaseModel):
    id: Optional[str] = None
    video: HttpUrl
    content_url: Optional[HttpUrl] = None
    platform: str
    caption: str = ""
    engagement: Dict[str, Any] = Field(default_factory=dict)
