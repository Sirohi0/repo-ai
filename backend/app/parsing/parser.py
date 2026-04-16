import ast
import re
from pathlib import Path
from typing import Optional
from app.utils.logger import logger


def parse_file(file_path: str, language: str) -> list[dict]:
    """
    Parse a source file and extract logical units (functions, classes, sections).
    Returns a list of parsed units with metadata.
    """
    try:
        content = _read_file(file_path)
        if not content:
            return []

        if language == "python":
            return _parse_python(content, file_path)
        else:
            return _parse_generic(content, file_path, language)

    except Exception as e:
        logger.warning(f"Failed to parse {file_path}: {e}")
        return []


def _read_file(file_path: str) -> Optional[str]:
    """Read file with encoding fallback."""
    for encoding in ["utf-8", "latin-1", "cp1252"]:
        try:
            with open(file_path, "r", encoding=encoding) as f:
                return f.read()
        except (UnicodeDecodeError, FileNotFoundError):
            continue
    return None


def _parse_python(content: str, file_path: str) -> list[dict]:
    """
    Parse Python files using the AST module.
    Extracts functions and classes with their docstrings.
    """
    units = []

    try:
        tree = ast.parse(content)
    except SyntaxError as e:
        logger.warning(f"AST parse failed for {file_path}: {e}")
        return _parse_generic(content, file_path, "python")

    lines = content.splitlines()

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue

        start_line = node.lineno - 1
        end_line = node.end_lineno
        chunk_lines = lines[start_line:end_line]
        chunk_content = "\n".join(chunk_lines)

        # Extract docstring if present
        docstring = ast.get_docstring(node) or ""

        # Get node type
        node_type = "class" if isinstance(node, ast.ClassDef) else "function"

        # Get arguments for functions
        args = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = [a.arg for a in node.args.args]

        units.append({
            "name": node.name,
            "type": node_type,
            "content": chunk_content,
            "docstring": docstring,
            "args": args,
            "file": file_path,
            "language": "python",
            "start_line": node.lineno,
            "end_line": end_line,
        })

    # If no functions/classes found, treat whole file as one unit
    if not units and content.strip():
        units.append(_whole_file_unit(content, file_path, "python"))

    logger.debug(f"Parsed {len(units)} units from {Path(file_path).name}")
    return units


def _parse_generic(content: str, file_path: str, language: str) -> list[dict]:
    """
    Generic regex-based parser for JS, Java, and other languages.
    Falls back to splitting by function-like patterns.
    """
    units = []

    # Regex to detect function-like blocks across languages
    func_pattern = re.compile(
        r'((?:(?:public|private|protected|static|async|export|def)\s+)*'
        r'(?:function\s+)?(\w+)\s*\([^)]*\)\s*(?::\s*\w+\s*)?\{)',
        re.MULTILINE
    )

    lines = content.splitlines()
    matches = list(func_pattern.finditer(content))

    for i, match in enumerate(matches):
        start_char = match.start()
        end_char = matches[i + 1].start() if i + 1 < len(matches) else len(content)

        chunk_content = content[start_char:end_char].strip()
        if len(chunk_content) < 20:
            continue

        start_line = content[:start_char].count("\n") + 1
        end_line = content[:end_char].count("\n") + 1

        units.append({
            "name": match.group(2),
            "type": "function",
            "content": chunk_content,
            "docstring": "",
            "args": [],
            "file": file_path,
            "language": language,
            "start_line": start_line,
            "end_line": end_line,
        })

    if not units and content.strip():
        units.append(_whole_file_unit(content, file_path, language))

    return units


def _whole_file_unit(content: str, file_path: str, language: str) -> dict:
    """Fallback — treat the entire file as one unit."""
    return {
        "name": Path(file_path).stem,
        "type": "file",
        "content": content[:3000],  # cap at 3000 chars
        "docstring": "",
        "args": [],
        "file": file_path,
        "language": language,
        "start_line": 1,
        "end_line": content.count("\n") + 1,
    }