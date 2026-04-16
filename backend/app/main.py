from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from app.config import get_settings
from app.utils.logger import setup_logger, logger
from app.api.routes import router

settings = get_settings()


# ──────────────────────────────────────────────
# Lifespan — runs on startup and shutdown
# ──────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    setup_logger()
    logger.info(f"🚀 {settings.app_name} starting up...")
    logger.info(f"   Environment : {settings.app_env}")
    logger.info(f"   LLM Provider: {settings.llm_provider} ({settings.llm_model})")
    logger.info(f"   Repos path  : {settings.repos_path}")
    logger.info(f"   ChromaDB    : {settings.chroma_db_path}")
    yield
    # Shutdown
    logger.info("👋 Repo AI shutting down...")


# ──────────────────────────────────────────────
# App instance
# ──────────────────────────────────────────────
app = FastAPI(
    title=settings.app_name,
    description="AI-powered code repository analysis and Q&A",
    version="0.1.0",
    debug=settings.debug,
    lifespan=lifespan,
)


# ──────────────────────────────────────────────
# CORS — allows frontend (React) to talk to backend
# ──────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # Vite default port
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────
app.include_router(router, prefix="/api/v1")


@app.get("/", tags=["Health"])
async def root():
    return {
        "app": settings.app_name,
        "status": "running",
        "version": "0.1.0",
        "environment": settings.app_env,
    }


@app.get("/health", tags=["Health"])
async def health_check():
    return {
        "status": "healthy",
        "llm_provider": settings.llm_provider,
        "embedding_model": settings.embedding_model,
    }


# ──────────────────────────────────────────────
# Run directly with: python main.py
# Or use: uvicorn app.main:app --reload
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=settings.app_port,
        reload=settings.debug,
    )