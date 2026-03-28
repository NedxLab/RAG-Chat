from typing import List

from pydantic import BaseModel, Field


class FusionOutput(BaseModel):
    clean_text: str = ""
    summary: str = ""
    topics: List[str] = Field(default_factory=list)
    keywords: List[str] = Field(default_factory=list)
