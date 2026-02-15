"""Smart file chunking — respects code boundaries."""

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import tiktoken

enc = tiktoken.get_encoding("cl100k_base")


@dataclass
class Chunk:
    path: str
    start_line: int
    end_line: int
    content: str
    tokens: int


# File extensions to language mapping
LANG_MAP = {
    ".py": "python", ".js": "javascript", ".ts": "typescript",
    ".jsx": "javascript", ".tsx": "typescript", ".rs": "rust",
    ".go": "go", ".java": "java", ".c": "c", ".cpp": "cpp",
    ".h": "c", ".rb": "ruby", ".php": "php", ".swift": "swift",
    ".kt": "kotlin",
}

DOC_EXTENSIONS = {".md", ".rst", ".txt", ".html", ".pdf"}
CONFIG_EXTENSIONS = {".yaml", ".yml", ".toml", ".json", ".ini"}
DATA_EXTENSIONS = {".csv", ".sql"}

ALL_EXTENSIONS = set(LANG_MAP.keys()) | DOC_EXTENSIONS | CONFIG_EXTENSIONS | DATA_EXTENSIONS

# Patterns that indicate natural break points in code
CODE_BREAK_PATTERNS = {
    "python": re.compile(r"^(class |def |async def )", re.MULTILINE),
    "javascript": re.compile(r"^(function |class |export |const \w+ = )", re.MULTILINE),
    "typescript": re.compile(r"^(function |class |export |interface |type |const \w+ = )", re.MULTILINE),
    "rust": re.compile(r"^(fn |pub fn |impl |struct |enum |trait |mod )", re.MULTILINE),
    "go": re.compile(r"^(func |type )", re.MULTILINE),
    "java": re.compile(r"^(public |private |protected |class |interface )", re.MULTILINE),
}

DEFAULT_BREAK = re.compile(r"^\S", re.MULTILINE)


DEFAULT_EXCLUDE = {
    ".git", "__pycache__", "node_modules", ".venv", "venv",
    ".eggs", "dist", "build", ".tox", ".mypy_cache",
    ".pytest_cache", ".distill",
}


def should_include(path: Path, include: Optional[set[str]], exclude: Optional[set[str]]) -> bool:
    """Check if a file should be indexed."""
    if any(part in DEFAULT_EXCLUDE for part in path.parts):
        return False
    if exclude and any(path.match(p) for p in exclude):
        return False
    if path.suffix not in ALL_EXTENSIONS:
        return False
    if include and not any(path.match(p) for p in include):
        return False
    return True


def count_tokens(text: str) -> int:
    return len(enc.encode(text))


def chunk_file(filepath: str, chunk_size: int = 512) -> list[Chunk]:
    """Chunk a file respecting code boundaries."""
    path = Path(filepath)
    try:
        content = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return []

    if not content.strip():
        return []

    lang = LANG_MAP.get(path.suffix)
    lines = content.split("\n")

    # Find natural break points
    break_pattern = CODE_BREAK_PATTERNS.get(lang, DEFAULT_BREAK) if lang else DEFAULT_BREAK
    break_indices = set()
    for match in break_pattern.finditer(content):
        line_num = content[:match.start()].count("\n")
        break_indices.add(line_num)

    chunks = []
    current_start = 0
    current_lines: list[str] = []
    current_tokens = 0

    for i, line in enumerate(lines):
        line_tokens = count_tokens(line)

        if (current_tokens + line_tokens > chunk_size
                and current_lines
                and i in break_indices):
            chunk_text = "\n".join(current_lines)
            chunks.append(Chunk(
                path=str(filepath),
                start_line=current_start + 1,
                end_line=current_start + len(current_lines),
                content=chunk_text,
                tokens=current_tokens,
            ))
            current_start = i
            current_lines = []
            current_tokens = 0

        current_lines.append(line)
        current_tokens += line_tokens

    # Last chunk
    if current_lines:
        chunk_text = "\n".join(current_lines)
        chunks.append(Chunk(
            path=str(filepath),
            start_line=current_start + 1,
            end_line=current_start + len(current_lines),
            content=chunk_text,
            tokens=current_tokens,
        ))

    return chunks


def discover_files(root: str, include: Optional[set[str]] = None, exclude: Optional[set[str]] = None) -> list[str]:
    """Discover indexable files in a directory."""
    root_path = Path(root)
    files = []
    for path in root_path.rglob("*"):
        if path.is_file() and should_include(path, include, exclude):
            files.append(str(path))
    return sorted(files)
