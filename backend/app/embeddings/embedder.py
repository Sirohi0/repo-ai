"""
embedder.py

Loads the fine-tuned embedding model and converts text into vectors.
Falls back to the stock pretrained model if fine-tuned model isn't found.
"""

from pathlib import Path
from sentence_transformers import SentenceTransformer
from app.utils.logger import logger


# Path to your fine-tuned model
FINETUNED_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "fine_tuned_embedder"
FALLBACK_MODEL       = "all-MiniLM-L6-v2"

_model = None  # singleton — load once, reuse forever


def get_model() -> SentenceTransformer:
    """Load the embedding model (singleton)."""
    global _model
    if _model is not None:
        return _model

    if FINETUNED_MODEL_PATH.exists():
        logger.info(f"Loading fine-tuned model from {FINETUNED_MODEL_PATH}")
        _model = SentenceTransformer(str(FINETUNED_MODEL_PATH))
    else:
        logger.warning(f"Fine-tuned model not found — falling back to {FALLBACK_MODEL}")
        _model = SentenceTransformer(FALLBACK_MODEL)

    return _model


def embed_text(text: str) -> list[float]:
    """Embed a single string. Used for query embedding at search time."""
    model = get_model()
    vector = model.encode(text, show_progress_bar=False)
    return vector.tolist()


def embed_chunks(chunks: list[dict]) -> list[dict]:
    """
    Embed a list of chunks in batch.
    Adds an 'embedding' field to each chunk and returns them.
    """
    model = get_model()

    texts = [c["text_for_embedding"] for c in chunks]
    logger.info(f"Embedding {len(texts)} chunks...")

    vectors = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    for chunk, vector in zip(chunks, vectors):
        chunk["embedding"] = vector.tolist()

    logger.info("Embedding complete.")
    return chunks