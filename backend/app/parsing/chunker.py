from pathlib import Path
from app.parsing.parser import parse_file
from app.utils.logger import logger


MAX_CHUNK_CHARS = 1500
MIN_CHUNK_CHARS = 30


def chunk_file(file_path: str, language: str) -> list[dict]:
    """
    Parse a file and convert parsed units into embedding-ready chunks.
    Each chunk has everything needed for embedding + retrieval.
    """
    units = parse_file(file_path, language)
    chunks = []

    for unit in units:
        # Skip trivially small units
        if len(unit["content"]) < MIN_CHUNK_CHARS:
            continue

        # Split oversized units into sub-chunks
        if len(unit["content"]) > MAX_CHUNK_CHARS:
            sub_chunks = _split_large_unit(unit)
            chunks.extend(sub_chunks)
        else:
            chunks.append(_build_chunk(unit))

    return chunks


def chunk_repo(file_list: list[dict]) -> list[dict]:
    """
    Chunk all files in an ingested repo.
    file_list comes directly from repo_loader.clone_repo() output.
    """
    all_chunks = []

    for file_info in file_list:
        file_path = file_info.get("path")
        language = file_info.get("language", "unknown")

        if not file_path or language == "unknown":
            continue

        try:
            file_chunks = chunk_file(file_path, language)
            all_chunks.extend(file_chunks)
        except Exception as e:
            logger.warning(f"Skipping {file_path}: {e}")

    logger.info(f"Total chunks produced: {len(all_chunks)}")
    return all_chunks


def _build_chunk(unit: dict) -> dict:
    """
    Build a final chunk dict from a parsed unit.
    The 'text_for_embedding' field is what gets embedded —
    it combines the function name + docstring + code for richer semantics.
    """
    # Combine name + docstring + code for embedding
    # This is what makes semantic search work well
    embedding_text = _build_embedding_text(unit)

    return {
        "chunk_id": _make_chunk_id(unit),
        "text_for_embedding": embedding_text,
        "content": unit["content"],
        "docstring": unit["docstring"],
        "name": unit["name"],
        "type": unit["type"],
        "file": _clean_file_path(unit["file"]),
        "language": unit["language"],
        "start_line": unit["start_line"],
        "end_line": unit["end_line"],
    }

def _clean_file_path(file_path: str) -> str:
    """
    Convert full system path into clean repo-relative path.
    Example:
    data/repos/tiangolo_fastapi_xxx/fastapi/applications.py
    → fastapi/applications.py
    """
    try:
        path = Path(file_path)

        # Find 'repos' folder and take everything after repo name
        parts = path.parts

        if "repos" in parts:
            idx = parts.index("repos")

            # Skip: repos / repo_name
            clean_parts = parts[idx + 2:]

            return "/".join(clean_parts)

        # fallback
        return path.name

    except Exception:
        return str(file_path)

def _build_embedding_text(unit: dict) -> str:
    """
    Construct the text that will be embedded.
    Combining name + docstring + code gives far better
    semantic search results than embedding raw code alone.
    """
    parts = []

    if unit["name"] and unit["type"] != "file":
        parts.append(f"{unit['type']}: {unit['name']}")

    if unit["docstring"]:
        parts.append(f"description: {unit['docstring']}")

    parts.append(unit["content"])

    return "\n".join(parts)


def _split_large_unit(unit: dict) -> list[dict]:
    """
    Split oversized units by line blocks.
    Preserves the unit's metadata on every sub-chunk.
    """
    lines = unit["content"].splitlines()
    sub_chunks = []
    current_lines = []
    current_chars = 0
    part = 1

    for line in lines:
        current_lines.append(line)
        current_chars += len(line)

        if current_chars >= MAX_CHUNK_CHARS:
            sub_unit = {**unit}
            sub_unit["content"] = "\n".join(current_lines)
            sub_unit["name"] = f"{unit['name']}_part{part}"
            sub_chunks.append(_build_chunk(sub_unit))
            current_lines = []
            current_chars = 0
            part += 1

    # Remaining lines
    if current_lines:
        sub_unit = {**unit}
        sub_unit["content"] = "\n".join(current_lines)
        sub_unit["name"] = f"{unit['name']}_part{part}"
        sub_chunks.append(_build_chunk(sub_unit))

    return sub_chunks


def _make_chunk_id(unit: dict) -> str:
    """Generate a stable, unique chunk ID."""
    file_stem = Path(unit["file"]).stem
    return f"{file_stem}__{unit['name']}__{unit['start_line']}"