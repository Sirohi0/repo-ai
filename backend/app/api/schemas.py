"""
Pydantic schemas for all API request and response models.
"""

from pydantic import BaseModel, Field
from typing import Optional


# ── Ingest ────────────────────────────────────────────────────────────────────

class IngestRequest(BaseModel):
    repo_url: str = Field(..., description="GitHub repo URL to clone and index")
    repo_name: Optional[str] = Field(None, description="Optional name override")

class IngestResponse(BaseModel):
    repo_name: str
    chunks_indexed: int
    message: str


# ── Ask ───────────────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    repo_name: str = Field(..., description="Name of the indexed repo")
    question: str = Field(..., description="Natural language question")
    history: list[dict] = Field(default=[], description="Previous turns")

class SourceChunk(BaseModel):
    file: str
    name: str
    start_line: int
    end_line: int
    score: float

class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    chunks_used: int


# ── Summarize ─────────────────────────────────────────────────────────────────

class SummarizeRequest(BaseModel):
    repo_name: str

class SummarizeResponse(BaseModel):
    summary: str


# ── Health ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    version: str = "1.0.0"

# ── Explain Function ──────────────────────────────────────────────────────────

class ExplainRequest(BaseModel):
    repo_name: str
    function_name: str = Field(..., description="Name of the function to explain")

class ExplainResponse(BaseModel):
    explanation: str
    sources: list[SourceChunk]


# ── Review Code ───────────────────────────────────────────────────────────────

class ReviewRequest(BaseModel):
    repo_name: str
    focus: str = Field(default="general", description="Focus area: general, security, performance")

class ReviewResponse(BaseModel):
    review: str
    sources: list[SourceChunk]


# ── Debug / Analyze Bug ───────────────────────────────────────────────────────

class DebugRequest(BaseModel):
    repo_name: str
    description: str = Field(..., description="Description of the bug")

class DebugResponse(BaseModel):
    analysis: str
    sources: list[SourceChunk]