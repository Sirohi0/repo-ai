"""
vector_store.py

Stores and searches chunk embeddings using ChromaDB.
Each repo gets its own ChromaDB collection.
"""

import chromadb
from pathlib import Path
from app.utils.logger import logger
from app.config import get_settings

CHROMA_PATH = Path(get_settings().chroma_db_path)
_client = None  # singleton ChromaDB client


def get_client() -> chromadb.PersistentClient:
    """Get or create the ChromaDB persistent client."""
    global _client
    if _client is None:
        CHROMA_PATH.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        logger.info(f"ChromaDB client initialized at {CHROMA_PATH}")
    return _client


def get_collection(repo_id: str):
    """Get or create a ChromaDB collection for a specific repo."""
    client = get_client()
    collection = client.get_or_create_collection(
        name=repo_id,
        metadata={"hnsw:space": "cosine"},  # use cosine similarity
    )
    return collection


def store_chunks(repo_id: str, chunks: list[dict]) -> int:
    """
    Store embedded chunks into ChromaDB.
    Chunks must already have an 'embedding' field from embedder.py.
    Returns number of chunks stored.
    """
    collection = get_collection(repo_id)

    ids         = []
    embeddings  = []
    documents   = []
    metadatas   = []

    for chunk in chunks:
        if "embedding" not in chunk:
            logger.warning(f"Chunk {chunk.get('chunk_id')} missing embedding — skipping")
            continue

        ids.append(chunk["chunk_id"])
        embeddings.append(chunk["embedding"])
        documents.append(chunk["content"])
        metadatas.append({
            "name":       chunk["name"],
            "type":       chunk["type"],
            "file":       str(chunk["file"]),
            "language":   chunk["language"],
            "start_line": chunk["start_line"],
            "end_line":   chunk["end_line"],
            "docstring":  chunk.get("docstring", "")[:500],  # cap length
        })

    if not ids:
        logger.warning("No chunks to store.")
        return 0

    # Upsert — safe to call multiple times on same repo
    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )

    logger.info(f"Stored {len(ids)} chunks for repo '{repo_id}'")
    return len(ids)


def search(repo_id: str, query_embedding: list[float], top_k: int = 5) -> list[dict]:
    """
    Search a repo's chunks by embedding similarity.
    Returns top_k most relevant chunks with metadata.
    """
    collection = get_collection(repo_id)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for i in range(len(results["ids"][0])):
        chunks.append({
            "chunk_id":   results["ids"][0][i],
            "content":    results["documents"][0][i],
            "score":      round(1 - results["distances"][0][i], 4),  # convert distance to similarity
            **results["metadatas"][0][i],
        })

    return chunks


def delete_repo(repo_id: str) -> bool:
    """Delete all embeddings for a repo."""
    try:
        client = get_client()
        client.delete_collection(repo_id)
        logger.info(f"Deleted collection for repo '{repo_id}'")
        return True
    except Exception as e:
        logger.error(f"Failed to delete collection '{repo_id}': {e}")
        return False


def list_repos() -> list[str]:
    """List all repo IDs currently stored in ChromaDB."""
    client = get_client()
    return [c.name for c in client.list_collections()]