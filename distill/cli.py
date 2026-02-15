"""CLI interface for distill."""

import sys
from typing import Optional

import click
from rich.console import Console
from rich.markdown import Markdown
from rich.progress import Progress

from distill import __version__
from distill.chunker import chunk_file, discover_files
from distill.embed import embed_texts, embed_query
from distill.store import get_db, store_chunks, search, get_status, forget_path, file_needs_reindex

import litellm

console = Console()

DEFAULT_MODEL = "ollama/llama3"


def generate_answer(question: str, context_chunks: list[dict], model: str) -> str:
    """Generate an answer using retrieved context."""
    context = "\n\n---\n\n".join(
        f"**{c['path']}:{c['start_line']}-{c['end_line']}**\n{c['content']}"
        for c in context_chunks
    )

    prompt = f"""Answer the question based on the following code/documentation context.
Be specific — reference file names and line numbers when relevant.
If the context doesn't contain enough information, say so.

Context:
{context}

Question: {question}"""

    response = litellm.completion(
        model=model,
        messages=[
            {"role": "system", "content": "You are a helpful assistant that answers questions about codebases and documentation. Be concise and accurate."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=2048,
    )
    return response.choices[0].message.content.strip()


@click.group()
@click.version_option(__version__)
def main():
    """distill — Local RAG in one command."""
    pass


@main.command()
@click.argument("path", default=".")
@click.option("--include", default=None, help="File patterns to include (comma-separated)")
@click.option("--exclude", default=None, help="File patterns to exclude (comma-separated)")
@click.option("--chunk-size", default=512, help="Target chunk size in tokens")
@click.option("--embed-model", default=None, help="Embedding model")
@click.option("--db", default=None, help="Database path")
def index(path: str, include: Optional[str], exclude: Optional[str], chunk_size: int, embed_model: Optional[str], db: Optional[str]):
    """Index files in a directory."""
    include_set = set(include.split(",")) if include else None
    exclude_set = set(exclude.split(",")) if exclude else None

    db_conn = get_db(db or ".distill/index.db")

    files = discover_files(path, include=include_set, exclude=exclude_set)
    if not files:
        console.print("[yellow]No indexable files found.[/yellow]")
        return

    # Filter to files that need re-indexing
    files_to_index = [f for f in files if file_needs_reindex(db_conn, f)]
    if not files_to_index:
        console.print(f"[green]All {len(files)} files are up to date.[/green]")
        return

    console.print(f"Indexing {len(files_to_index)} files ({len(files) - len(files_to_index)} cached)...")

    total_chunks = 0
    with Progress(console=console) as progress:
        task = progress.add_task("Indexing...", total=len(files_to_index))

        for filepath in files_to_index:
            chunks = chunk_file(filepath, chunk_size=chunk_size)
            if chunks:
                texts = [c.content for c in chunks]
                embeddings = embed_texts(texts, model=embed_model)
                store_chunks(db_conn, chunks, embeddings)
                total_chunks += len(chunks)
            progress.advance(task)

    console.print(f"[green]✓ Indexed {len(files_to_index)} files → {total_chunks} chunks[/green]")
    db_conn.close()


@main.command()
@click.argument("question")
@click.option("--model", default=None, help="LLM model")
@click.option("--embed-model", default=None, help="Embedding model")
@click.option("--top-k", default=5, help="Number of chunks to retrieve")
@click.option("--db", default=None, help="Database path")
@click.option("--verbose", is_flag=True, help="Show retrieved chunks")
def ask(question: str, model: Optional[str], embed_model: Optional[str], top_k: int, db: Optional[str], verbose: bool):
    """Ask a question about indexed files."""
    db_conn = get_db(db or ".distill/index.db")

    with console.status("Searching..."):
        q_embedding = embed_query(question, model=embed_model)
        results = search(db_conn, q_embedding, top_k=top_k)

    if not results:
        console.print("[yellow]No relevant chunks found. Have you run `distill index`?[/yellow]")
        return

    if verbose:
        console.print("\n[dim]Retrieved chunks:[/dim]")
        for r in results:
            console.print(f"  [dim][{r['score']:.2f}] {r['path']}:{r['start_line']}-{r['end_line']}[/dim]")
        console.print()

    with console.status("Generating answer..."):
        answer = generate_answer(question, results, model=model or DEFAULT_MODEL)

    console.print(Markdown(answer))
    db_conn.close()


@main.command()
@click.argument("query")
@click.option("--top-k", default=10, help="Number of results")
@click.option("--embed-model", default=None, help="Embedding model")
@click.option("--db", default=None, help="Database path")
def search_cmd(query: str, top_k: int, embed_model: Optional[str], db: Optional[str]):
    """Raw similarity search (no LLM)."""
    db_conn = get_db(db or ".distill/index.db")

    q_embedding = embed_query(query, model=embed_model)
    results = search(db_conn, q_embedding, top_k=top_k)

    if not results:
        console.print("[yellow]No results found.[/yellow]")
        return

    for r in results:
        console.print(f"\n[bold][{r['score']:.2f}][/bold] {r['path']}:{r['start_line']}-{r['end_line']}")
        # Show first few lines
        lines = r["content"].split("\n")[:5]
        for line in lines:
            console.print(f"  [dim]{line}[/dim]")
        if len(r["content"].split("\n")) > 5:
            console.print(f"  [dim]...[/dim]")

    db_conn.close()


# Register search command with proper name
search_cmd.name = "search"


@main.command()
@click.option("--model", default=None, help="LLM model")
@click.option("--embed-model", default=None, help="Embedding model")
@click.option("--top-k", default=5, help="Number of chunks to retrieve")
@click.option("--db", default=None, help="Database path")
def chat(model: Optional[str], embed_model: Optional[str], top_k: int, db: Optional[str]):
    """Interactive chat mode."""
    db_conn = get_db(db or ".distill/index.db")
    console.print("[bold]distill chat[/bold] — type 'quit' to exit\n")

    history = []
    while True:
        try:
            question = console.input("[bold green]distill>[/bold green] ")
        except (EOFError, KeyboardInterrupt):
            break

        if question.strip().lower() in ("quit", "exit", "q"):
            break

        if not question.strip():
            continue

        q_embedding = embed_query(question, model=embed_model)
        results = search(db_conn, q_embedding, top_k=top_k)

        if results:
            answer = generate_answer(question, results, model=model or DEFAULT_MODEL)
            console.print()
            console.print(Markdown(answer))
            console.print()
        else:
            console.print("[yellow]No relevant context found.[/yellow]\n")

    db_conn.close()


@main.command()
@click.option("--db", default=None, help="Database path")
def status(db: Optional[str]):
    """Show index statistics."""
    db_conn = get_db(db or ".distill/index.db")
    s = get_status(db_conn)

    console.print(f"\n[bold]distill index[/bold]")
    console.print(f"  Files:  {s['total_files']}")
    console.print(f"  Chunks: {s['total_chunks']}")
    console.print(f"  Tokens: {s['total_tokens']:,}")
    console.print()
    db_conn.close()


@main.command()
@click.argument("path")
@click.option("--db", default=None, help="Database path")
def forget(path: str, db: Optional[str]):
    """Remove a path from the index."""
    db_conn = get_db(db or ".distill/index.db")
    removed = forget_path(db_conn, path)
    console.print(f"[green]Removed {removed} chunks matching '{path}'[/green]")
    db_conn.close()


if __name__ == "__main__":
    main()
