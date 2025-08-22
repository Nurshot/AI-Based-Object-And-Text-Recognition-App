from sqlmodel import SQLModel, Field, Column, JSON
from typing import Optional, List
from datetime import datetime

class Detection(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    image_path: str
    detected_objects: List[dict] = Field(sa_column=Column(JSON))
    detected_text: Optional[str] = None
    confidence_score: float
    detection_time: datetime = Field(default_factory=datetime.utcnow)
    processing_time_ms: float
