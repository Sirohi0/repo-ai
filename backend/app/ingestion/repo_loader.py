"""
repo_loader.py
--------------
Handles cloning GitHub repos and managing their local storage.
Responsibilities: clone, hash, check if already exists, delete.
"""

import hashlib
import shutil
from pathlib import Path

import git
from git import Repo, GitCommandError

from app.config import get_settings
from app.utils.logger import logger
from app.ingestion.file_filter import filter_repo_files

settings = get_settings()


def _get_repo_id(github_url: str) -> str:
    """
    Generate a unique, filesystem-safe ID for a repo URL.
    Example: https://github.com/user/repo → "user_repo_a1b2c3"
    """
    # Extract owner/repo from URL
    clean = github_url.rstrip("/").replace(".git", "")
    parts = clean.split("/")
    owner = parts[-2] if len(parts) >= 2 else "unknown"
    name = parts[-1] if len(parts) >= 1 else "unknown"

    # Short hash for uniqueness
    url_hash = hashlib.md5(github_url.encode()).hexdigest()[:6]

    return f"{owner}_{name}_{url_hash}"


def _get_repo_path(repo_id: str) -> Path:
    """Returns the local path where a repo should be stored."""
    return settings.repos_dir / repo_id


def repo_exists(github_url: str) -> bool:
    """Check if a repo has already been cloned."""
    repo_id = _get_repo_id(github_url)
    repo_path = _get_repo_path(repo_id)
    return repo_path.exists() and any(repo_path.iterdir())


def clone_repo(github_url: str) -> dict:
    """
    Clone a GitHub repo to local storage.

    Args:
        github_url: Full GitHub URL e.g. https://github.com/user/repo

    Returns:
        {
            "repo_id": str,
            "repo_path": Path,
            "files": list of file metadata dicts,
            "total_files": int,
            "already_existed": bool,
        }

    Raises:
        ValueError: If URL is invalid
        RuntimeError: If cloning fails
    """
    # Validate URL
    if not github_url.startswith("https://github.com/"):
        raise ValueError(f"Invalid GitHub URL: {github_url}. Must start with https://github.com/")

    repo_id = _get_repo_id(github_url)
    repo_path = _get_repo_path(repo_id)

    # Skip cloning if already exists
    if repo_path.exists() and any(repo_path.iterdir()):
        logger.info(f"Repo already exists locally: {repo_id}")
        files = filter_repo_files(repo_path)
        return {
            "repo_id": repo_id,
            "repo_path": repo_path,
            "files": files,
            "total_files": len(files),
            "already_existed": True,
        }

    # Create directory
    repo_path.mkdir(parents=True, exist_ok=True)

    # Clone
    logger.info(f"Cloning repo: {github_url} → {repo_path}")
    try:
        Repo.clone_from(
            github_url,
            repo_path,
            depth=1,          # Shallow clone — faster, we don't need full history
            single_branch=True,
        )
        logger.info(f"Successfully cloned: {repo_id}")

    except GitCommandError as e:
        # Clean up failed clone
        shutil.rmtree(repo_path, ignore_errors=True)
        raise RuntimeError(f"Failed to clone repo: {str(e)}")

    except Exception as e:
        shutil.rmtree(repo_path, ignore_errors=True)
        raise RuntimeError(f"Unexpected error cloning repo: {str(e)}")

    # Filter files
    files = filter_repo_files(repo_path)
    logger.info(f"Found {len(files)} processable files in {repo_id}")

    return {
        "repo_id": repo_id,
        "repo_path": repo_path,
        "files": files,
        "total_files": len(files),
        "already_existed": False,
    }


def delete_repo(github_url: str) -> bool:
    """
    Delete a cloned repo from local storage.

    Returns:
        True if deleted, False if it didn't exist.
    """
    repo_id = _get_repo_id(github_url)
    repo_path = _get_repo_path(repo_id)

    if not repo_path.exists():
        logger.warning(f"Repo not found for deletion: {repo_id}")
        return False

    shutil.rmtree(repo_path)
    logger.info(f"Deleted repo: {repo_id}")
    return True


def get_repo_info(github_url: str) -> dict | None:
    """
    Get info about a locally cloned repo without re-cloning.
    Returns None if repo hasn't been cloned yet.
    """
    repo_id = _get_repo_id(github_url)
    repo_path = _get_repo_path(repo_id)

    if not repo_path.exists():
        return None

    files = filter_repo_files(repo_path)

    # Count by language
    language_counts = {}
    for f in files:
        lang = f["language"]
        language_counts[lang] = language_counts.get(lang, 0) + 1

    return {
        "repo_id": repo_id,
        "repo_path": str(repo_path),
        "total_files": len(files),
        "languages": language_counts,
        "total_size_bytes": sum(f["size_bytes"] for f in files),
    }