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

class RefinedBoundary(BaseModel):
    start: float = Field(..., description="Refined start timestamp in seconds.")
    end: float = Field(..., description="Refined end timestamp in seconds.")
    start_quote: str = Field(
        ...,
        description="Exact verbatim first 5 to 8 words where the host's question or topic cleanly begins.",
    )
    end_quote: str = Field(
        ...,
        description="Exact verbatim last 5 to 8 words where the speaker finishes a complete sentence.",
    )