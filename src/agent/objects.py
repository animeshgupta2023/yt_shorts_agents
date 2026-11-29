from pydantic import BaseModel, Field
from typing import List

class ImportantMoment(BaseModel):
    start: float = Field(..., description="Start timestamp in seconds.")
    end: float = Field(..., description="End timestamp in seconds.")
    title: str = Field(..., description="Short 4-7 word title for this moment.")
    summary: str = Field(..., description="A brief summary of the Q&A and key concept.")

class ImportantMomentsList(BaseModel):
    moments: List[ImportantMoment]

class EvaluatedMoment(BaseModel):
    start: float = Field(..., description="Start timestamp in seconds.")
    end: float = Field(..., description="End timestamp in seconds.")
    title: str = Field(..., description="Short 4-7 word title for this moment.")
    summary: str = Field(..., description="A brief summary of the moment.")
    score: int = Field(..., ge=1, le=10, description="Relevance and depth score (1-10).")
    explanation: str = Field(..., description="Brief explanation for the score given.")


class EvaluatedMomentsList(BaseModel):
    moments: List[EvaluatedMoment]