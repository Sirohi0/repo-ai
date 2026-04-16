"""
file_filter.py
--------------
Decides which files are worth processing and which to ignore.
Rule: If it's not human-written code or docs, skip it.
"""

from pathlib import Path

# ──────────────────────────────────────────────
# Folders to completely skip
# ──────────────────────────────────────────────
IGNORED_DIRS = {
    ".git", ".github", ".vscode", ".idea",
    "node_modules", "venv", ".venv", "env",
    "__pycache__", ".pytest_cache", ".mypy_cache",
    "build", "dist", "out", "target",
    ".next", ".nuxt", "coverage",
    "eggs", ".eggs", "*.egg-info",
}

# ──────────────────────────────────────────────
# File extensions we WANT to process
# ──────────────────────────────────────────────
SUPPORTED_EXTENSIONS = {
    # Python
    ".py",
    # JavaScript / TypeScript
    ".js", ".ts", ".jsx", ".tsx",
    # Java
    ".java",
    # C / C++
    ".c", ".cpp", ".h", ".hpp",
    # Go
    ".go",
    # Rust
    ".rs",
    # Ruby
    ".rb",
    # PHP
    ".php",
    # C#
    ".cs",
    # Docs & Config
    ".md", ".txt", ".rst",
    ".json", ".yaml", ".yml", ".toml", ".ini", ".env.example",
    # Web
    ".html", ".css", ".scss",
    # Shell
    ".sh", ".bash",
    # SQL
    ".sql",
}

# ──────────────────────────────────────────────
# Specific filenames to always skip
# ──────────────────────────────────────────────
IGNORED_FILENAMES = {
    "package-lock.json", "yarn.lock", "poetry.lock",
    "Pipfile.lock", "composer.lock",
    ".DS_Store", "Thumbs.db",
    ".gitignore", ".gitattributes",
    ".prettierrc", ".eslintrc",
}

# ──────────────────────────────────────────────
# Max file size (skip huge files — they're usually generated)
# ──────────────────────────────────────────────
MAX_FILE_SIZE_BYTES = 500_000  # 500 KB


def is_ignored_dir(path: Path) -> bool:
    """Check if any part of the path is an ignored directory."""
    for part in path.parts:
        if part in IGNORED_DIRS:
            return True
    return False


def is_supported_file(path: Path) -> bool:
    """
    Returns True if the file should be processed.
    Checks: extension, filename, size, ignored dirs.
    """
    # Skip ignored directories anywhere in the path
    if is_ignored_dir(path):
        return False

    # Skip ignored filenames
    if path.name in IGNORED_FILENAMES:
        return False

    # Skip unsupported extensions
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return False

    # Skip files that are too large
    try:
        if path.stat().st_size > MAX_FILE_SIZE_BYTES:
            return False
    except (OSError, FileNotFoundError):
        return False

    return True


def get_language(path: Path) -> str:
    """Map file extension to a language name."""
    ext_map = {
        ".py": "python",
        ".js": "javascript", ".jsx": "javascript",
        ".ts": "typescript", ".tsx": "typescript",
        ".java": "java",
        ".c": "c", ".h": "c",
        ".cpp": "cpp", ".hpp": "cpp",
        ".go": "go",
        ".rs": "rust",
        ".rb": "ruby",
        ".php": "php",
        ".cs": "csharp",
        ".md": "markdown",
        ".txt": "text", ".rst": "text",
        ".json": "json",
        ".yaml": "yaml", ".yml": "yaml",
        ".toml": "toml",
        ".html": "html",
        ".css": "css", ".scss": "css",
        ".sh": "shell", ".bash": "shell",
        ".sql": "sql",
    }
    return ext_map.get(path.suffix.lower(), "unknown")


def filter_repo_files(repo_path: Path) -> list[dict]:
    """
    Walk a repo directory and return a list of all valid files with metadata.

    Returns:
        List of dicts:
        {
            "path": Path object,
            "relative_path": str (relative to repo root),
            "language": str,
            "size_bytes": int,
        }
    """
    valid_files = []

    for file_path in repo_path.rglob("*"):
        if not file_path.is_file():
            continue

        if is_supported_file(file_path):
            valid_files.append({
                "path": file_path,
                "relative_path": str(file_path.relative_to(repo_path)),
                "language": get_language(file_path),
                "size_bytes": file_path.stat().st_size,
            })

    return valid_files