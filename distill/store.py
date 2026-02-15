"""Vector store backed by SQLite + sqlite-vec."""

import hashlib
import json
import os
import sqlite3
from pathlib import Path
from typing import Optional

import numpy as np
import sqlite_vec

from distill.chunker import Chunk


DEFAULT_DB_PATH = ".distill/index.db"
EMBEDDING_DIM = 768  # nomic-embed-text default


def get_db(db_path: str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Get a database connection with sqlite-vec loaded."""
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    db = sqlite3.connect(db_path)
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
    _init_tables(db)
    return db


def _init_tables(db: sqlite3.Connection):
    db.executescript(f"""
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            path TEXT NOT NULL,
            start_line INTEGER,
            end_line INTEGER,
            content TEXT NOT NULL,
            tokens INTEGER,
            content_hash TEXT NOT NULL,
            indexed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS file_meta (
            path TEXT PRIMARY KEY,
            mtime REAL,
            size INTEGER,
            chunk_count INTEGER,
            indexed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS chunk_embeddings USING vec0(
            id INTEGER PRIMARY KEY,
            embedding float[{EMBEDDING_DIM}]
        );

        CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path);
    """)
    db.commit()


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def file_needs_reindex(db: sqlite3.Connection, path: str) -> bool:
    """Check if a file needs re-indexing based on mtime/size."""
    try:
        stat = os.stat(path)
    except OSError:
        return False

    row = db.execute(
        "SELECT mtime, size FROM file_meta WHERE path = ?", (path,)
    ).fetchone()

    if row is None:
        return True
    return row[0] != stat.st_mtime or row[1] != stat.st_size


def store_chunks(db: sqlite3.Connection, chunks: list[Chunk], embeddings: list[list[float]]):
    """Store chunks and their embeddings."""
    if not chunks:
        return

    path = chunks[0].path

    # Remove old data for this file
    old_ids = [row[0] for row in db.execute(
        "SELECT id FROM chunks WHERE path = ?", (path,)
    ).fetchall()]

    if old_ids:
        db.execute(f"DELETE FROM chunks WHERE path = ?", (path,))
        for old_id in old_ids:
            db.execute("DELETE FROM chunk_embeddings WHERE id = ?", (old_id,))

    # Insert new chunks
    for chunk, embedding in zip(chunks, embeddings):
        cursor = db.execute(
            "INSERT INTO chunks (path, start_line, end_line, content, tokens, content_hash) VALUES (?, ?, ?, ?, ?, ?)",
            (chunk.path, chunk.start_line, chunk.end_line, chunk.content, chunk.tokens, content_hash(chunk.content)),
        )
        chunk_id = cursor.lastrowid
        embedding_bytes = np.array(embedding, dtype=np.float32).tobytes()
        db.execute(
            "INSERT INTO chunk_embeddings (id, embedding) VALUES (?, ?)",
            (chunk_id, embedding_bytes),
        )

    # Update file metadata
    try:
        stat = os.stat(path)
        db.execute(
            "INSERT OR REPLACE INTO file_meta (path, mtime, size, chunk_count) VALUES (?, ?, ?, ?)",
            (path, stat.st_mtime, stat.st_size, len(chunks)),
        )
    except OSError:
        pass

    db.commit()


def search(db: sqlite3.Connection, query_embedding: list[float], top_k: int = 5) -> list[dict]:
    """Search for similar chunks."""
    embedding_bytes = np.array(query_embedding, dtype=np.float32).tobytes()

    rows = db.execute(
        """
        SELECT c.id, c.path, c.start_line, c.end_line, c.content, c.tokens,
               ce.distance
        FROM chunk_embeddings ce
        JOIN chunks c ON c.id = ce.id
        WHERE ce.embedding MATCH ?
        ORDER BY ce.distance
        LIMIT ?
        """,
        (embedding_bytes, top_k),
    ).fetchall()

    results = []
    for row in rows:
        results.append({
            "id": row[0],
            "path": row[1],
            "start_line": row[2],
            "end_line": row[3],
            "content": row[4],
            "tokens": row[5],
            "score": 1 - row[6],  # Convert distance to similarity
        })
    return results


def get_status(db: sqlite3.Connection) -> dict:
    """Get index statistics."""
    total_chunks = db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    total_files = db.execute("SELECT COUNT(*) FROM file_meta").fetchone()[0]
    total_tokens = db.execute("SELECT COALESCE(SUM(tokens), 0) FROM chunks").fetchone()[0]
    return {
        "total_files": total_files,
        "total_chunks": total_chunks,
        "total_tokens": total_tokens,
    }


def forget_path(db: sqlite3.Connection, path: str):
    """Remove a path from the index."""
    old_ids = [row[0] for row in db.execute(
        "SELECT id FROM chunks WHERE path LIKE ?", (f"{path}%",)
    ).fetchall()]

    for old_id in old_ids:
        db.execute("DELETE FROM chunk_embeddings WHERE id = ?", (old_id,))

    db.execute("DELETE FROM chunks WHERE path LIKE ?", (f"{path}%",))
    db.execute("DELETE FROM file_meta WHERE path LIKE ?", (f"{path}%",))
    db.commit()
    return len(old_ids)
