"""
FastAPI route definitions for Repo AI.
"""

from fastapi import APIRouter, HTTPException
from app.api.schemas import (
    IngestRequest, IngestResponse,
    AskRequest, AskResponse, SourceChunk,
    SummarizeRequest, SummarizeResponse,
    ExplainRequest, ExplainResponse,
    ReviewRequest, ReviewResponse,
    DebugRequest, DebugResponse,
    HealthResponse,
)
from app.ingestion.repo_loader import clone_repo
from app.parsing.chunker import chunk_repo
from app.embeddings.embedder import embed_chunks
from app.embeddings.vector_store import store_chunks
from app.ai.reasoning import ask, summarize_repo, explain_function, review_code, analyze_bug
from app.utils.logger import logger

router = APIRouter()


# ── Health ────────────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok")


# ── Ingest ────────────────────────────────────────────────────────────────────

@router.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest):
    try:
        # 1 — clone repo
        result = clone_repo(req.repo_url)
        repo_id = result["repo_id"]
        file_list = result["files"]

        logger.info(f"Cloned repo: {repo_id}")
        logger.info(f"Files: {len(file_list)}")

        # 2 — chunk repo
        chunks = chunk_repo(file_list)
        logger.info(f"Chunks produced: {len(chunks)}")

        # 3 — embed + store
        chunks_with_embeddings = embed_chunks(chunks)

        # 🔥 FIX: remove duplicate IDs
        seen_ids = set()
        unique_chunks = []
        for chunk in chunks_with_embeddings:
            cid = chunk.get("id") or chunk.get("chunk_id")
            if cid not in seen_ids:
                seen_ids.add(cid)
                unique_chunks.append(chunk)

        logger.info(f"After dedup: {len(unique_chunks)}")

        BATCH_SIZE = 1000  # safe size

        total = 0

        for i in range(0, len(unique_chunks), BATCH_SIZE):
            batch = unique_chunks[i:i + BATCH_SIZE]
            count = store_chunks(repo_id, batch)
            total += count
            logger.info(f"Stored batch {i//BATCH_SIZE + 1}, size={len(batch)}")

        count = total

        return IngestResponse(
            repo_name=repo_id,
            chunks_indexed=count,
            message="Ingestion complete",
        )

    except Exception as e:
        logger.error(f"Ingest failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── Ask ───────────────────────────────────────────────────────────────────────

@router.post("/ask", response_model=AskResponse)
def ask_question(req: AskRequest):
    try:
        result = ask(req.repo_name, req.question, req.history)

        sources = [SourceChunk(**s) for s in result["sources"]]

        return AskResponse(
            answer=result["answer"],
            sources=sources,
            chunks_used=result["chunks_used"],
        )

    except Exception as e:
        logger.error(f"Ask failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── Summarize ─────────────────────────────────────────────────────────────────

@router.post("/summarize", response_model=SummarizeResponse)
def summarize(req: SummarizeRequest):
    try:
        summary = summarize_repo(req.repo_name)

        return SummarizeResponse(summary=summary)

    except Exception as e:
        logger.error(f"Summarize failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    
# ── Explain Function ──────────────────────────────────────────────────────────

@router.post("/explain", response_model=ExplainResponse)
def explain(req: ExplainRequest):
    """Explain what a specific function does."""
    try:
        result = explain_function(req.repo_name, req.function_name)
        sources = [SourceChunk(**s) for s in result.get("sources", [])]
        return ExplainResponse(
            explanation=result.get("answer") or result.get("explanation", str(result)),
            sources=sources,
        )
    except Exception as e:
        logger.error(f"Explain failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── Review Code ───────────────────────────────────────────────────────────────

@router.post("/review", response_model=ReviewResponse)
def review(req: ReviewRequest):
    """Review code quality of an indexed repo."""
    try:
        result = review_code(req.repo_name, req.focus)
        sources = [SourceChunk(**s) for s in result.get("sources", [])]
        return ReviewResponse(
            review=result.get("answer") or result.get("review", str(result)),
            sources=sources,
        )
    except Exception as e:
        logger.error(f"Review failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── Debug / Analyze Bug ───────────────────────────────────────────────────────

@router.post("/debug", response_model=DebugResponse)
def debug(req: DebugRequest):
    """Analyze a bug description against the codebase."""
    try:
        result = analyze_bug(req.repo_name, req.description)
        sources = [SourceChunk(**s) for s in result.get("sources", [])]
        return DebugResponse(
            analysis=result.get("answer") or result.get("analysis", str(result)),
            sources=sources,
        )
    except Exception as e:
        logger.error(f"Debug failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))