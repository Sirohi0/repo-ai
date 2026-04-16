"""
build_training_data.py

Clones a set of Python repos, chunks them, and extracts
(code, docstring) training pairs for fine-tuning the embedding model.

Output: scripts/training_data.jsonl
Each line: {"anchor": "function code", "positive": "docstring description"}
"""

import sys
import os
import json
import hashlib
from pathlib import Path

# Make sure backend/app is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from app.ingestion.repo_loader import clone_repo
from app.parsing.chunker import chunk_repo
from app.utils.logger import logger


# ── Repos to collect training data from ──────────────────────────────────────
# These are well-documented Python repos — high docstring coverage = good pairs
TARGET_REPOS = [
    "https://github.com/tiangolo/fastapi",         # already cloned — will skip
    "https://github.com/pallets/flask",
    "https://github.com/psf/requests",
    "https://github.com/sqlalchemy/sqlalchemy",
    "https://github.com/pydantic/pydantic",
]

OUTPUT_FILE = Path(__file__).parent / "training_data.jsonl"
MIN_DOCSTRING_LENGTH = 20   # ignore trivially short docstrings
MIN_CODE_LENGTH = 30        # ignore trivially short functions


def build_training_pairs(repos: list[str]) -> list[dict]:
    """
    For each repo:
      1. Clone it (skips if already cloned)
      2. Chunk all Python files
      3. Extract chunks that have docstrings → training pairs
    """
    all_pairs = []
    seen_hashes = set()  # dedup identical pairs

    for repo_url in repos:
        logger.info(f"Processing repo: {repo_url}")

        try:
            # Step 1 — clone / reuse
            result = clone_repo(repo_url)
            file_list = result["files"]
            logger.info(f"  Files to process: {len(file_list)}")

            # Step 2 — chunk
            chunks = chunk_repo(file_list)
            logger.info(f"  Chunks produced: {len(chunks)}")

            # Step 3 — extract pairs
            pairs = extract_pairs(chunks)
            logger.info(f"  Training pairs extracted: {len(pairs)}")

            # Step 4 — dedup
            for pair in pairs:
                pair_hash = hashlib.md5(
                    (pair["anchor"] + pair["positive"]).encode()
                ).hexdigest()
                if pair_hash not in seen_hashes:
                    seen_hashes.add(pair_hash)
                    all_pairs.append(pair)

        except Exception as e:
            logger.error(f"  Failed to process {repo_url}: {e}")
            continue

    return all_pairs


def extract_pairs(chunks: list[dict]) -> list[dict]:
    """
    From a list of chunks, pull out those that have docstrings.
    Returns (anchor=code, positive=docstring) pairs.
    """
    pairs = []

    for chunk in chunks:
        docstring = chunk.get("docstring", "").strip()
        code = chunk.get("content", "").strip()

        # Skip if either side is too short
        if len(docstring) < MIN_DOCSTRING_LENGTH:
            continue
        if len(code) < MIN_CODE_LENGTH:
            continue

        # Anchor = function name + code (what a user might search for)
        # Positive = docstring (what the function actually does)
        anchor = f"{chunk['type']}: {chunk['name']}\n{code}"
        positive = docstring

        pairs.append({
            "anchor": anchor,
            "positive": positive,
            "name": chunk["name"],
            "file": str(chunk["file"]),
            "language": chunk["language"],
        })

    return pairs


def save_pairs(pairs: list[dict], output_file: Path):
    """Save training pairs as JSONL — one JSON object per line."""
    with open(output_file, "w", encoding="utf-8") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")
    logger.info(f"Saved {len(pairs)} pairs to {output_file}")


def print_sample(pairs: list[dict], n: int = 3):
    """Print a few examples so you can sanity-check the data."""
    print(f"\n{'='*60}")
    print(f"SAMPLE TRAINING PAIRS (showing {n} of {len(pairs)})")
    print(f"{'='*60}")
    for pair in pairs[:n]:
        print(f"\nFunction : {pair['name']}")
        print(f"File     : {Path(pair['file']).name}")
        print(f"ANCHOR   : {pair['anchor'][:200]}...")
        print(f"POSITIVE : {pair['positive'][:150]}...")
        print("-" * 60)


if __name__ == "__main__":
    logger.info("Starting training data collection...")
    logger.info(f"Target repos: {len(TARGET_REPOS)}")

    pairs = build_training_pairs(TARGET_REPOS)

    if not pairs:
        logger.error("No training pairs collected — check repo list and internet connection.")
        sys.exit(1)

    save_pairs(pairs, OUTPUT_FILE)
    print_sample(pairs)

    print(f"\n✅ Done! Total training pairs: {len(pairs)}")
    print(f"📄 Saved to: {OUTPUT_FILE}")
    print(f"\nNext step: run fine_tune_embedder.py")