"""Command-line interface (`uv run rag`) for ingestion, status, terminal Q&A, and serving."""

import argparse
from pathlib import Path
import sys
import threading
import webbrowser

import anthropic
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import uvicorn

from rag.config import get_settings
from rag.generation import format_page_label
from rag.service import RAGService

console = Console()


def _cmd_ingest(args: argparse.Namespace) -> None:
    """Incrementally sync PDFs from `data/pdfs/` (or `--dir`) into SQLite."""
    settings = get_settings()
    if args.dir:
        # Clone immutable settings with overridden directory path without mutating cached copy
        settings = settings.model_copy(update={"pdf_dir": Path(args.dir)})

    with RAGService.from_settings(settings) as service:
        summary = service.ingest(force=args.force)

    table = Table(title="PDF Ingestion Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Count", justify="right", style="bold")
    table.add_row("Added", str(summary.added))
    table.add_row("Updated", str(summary.updated))
    table.add_row("Skipped (unchanged)", str(summary.skipped))
    table.add_row("Removed", str(summary.removed))
    table.add_row("Total Chunks in DB", str(summary.total_chunks))
    table.add_row("Elapsed (s)", f"{summary.elapsed_seconds:.2f}")
    console.print(table)


def _cmd_status(_: argparse.Namespace) -> None:
    """Display indexed PDFs, chunk totals, database size, and API key status."""
    settings = get_settings()
    with RAGService.from_settings(settings) as service:
        docs = service.list_documents()
        total_chunks = service.count_chunks()

    db_size_kb = (
        round(settings.db_path.stat().st_size / 1024, 1)
        if settings.db_path.exists()
        else 0.0
    )
    key_ready = "Configured" if settings.anthropic_api_key.strip() else "MISSING (set in .env)"

    console.print(
        Panel.fit(
            f"PDF Folder: [bold]{settings.pdf_dir}[/bold]\n"
            f"Database:   [bold]{settings.db_path}[/bold] ({db_size_kb} KB)\n"
            f"Chunks:     [bold]{total_chunks}[/bold]\n"
            f"API Key:    [bold]{key_ready}[/bold]",
            title="RAG System Status",
        )
    )

    if docs:
        table = Table(title="Indexed Lecture PDFs")
        table.add_column("Filename", style="green")
        table.add_column("Title")
        table.add_column("Pages", justify="right")
        table.add_column("Chunks", justify="right")
        for doc in docs:
            table.add_row(doc.filename, doc.title, str(doc.page_count), str(doc.chunk_count))
        console.print(table)


def _cmd_ask(args: argparse.Namespace) -> None:
    """Run one terminal Q&A query and print the grounded answer plus citations."""
    settings = get_settings()
    try:
        with RAGService.from_settings(settings) as service:
            result = service.answer(args.question, session_id=args.session)
    except (ValueError, anthropic.APIError) as exc:
        # Surface missing API key, blank question, or Anthropic API errors cleanly without tracebacks
        console.print(f"[bold red]Error:[/bold red] {exc}")
        sys.exit(1)

    if result.rewritten_query:
        console.print(f"[dim]Searched as: {result.rewritten_query}[/dim]")

    console.print(Panel(result.answer, title=f"Answer ({result.grounding})"))
    for cit in result.citations:
        pages = format_page_label(cit.page_start, cit.page_end)
        heading = cit.heading or "General"
        console.print(
            f"[bold cyan][{cit.index}][/bold cyan] {cit.filename} ({pages}) — "
            f"[italic]{heading}[/italic]\n    \"{cit.cited_text}\""
        )


def _cmd_serve(args: argparse.Namespace) -> None:
    """Start the local FastAPI backend and built-in single-page chat UI."""
    if args.sync:
        settings = get_settings()
        with RAGService.from_settings(settings) as service:
            summary = service.ingest(force=False)
        console.print(
            f"[green]Synced PDFs:[/green] +{summary.added} added, "
            f"{summary.updated} updated, {summary.skipped} skipped, "
            f"{summary.removed} removed ({summary.total_chunks} total chunks)."
        )

    if args.open:
        # Map wildcard bind host 0.0.0.0 to loopback so the browser opens a reachable local URL
        browser_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
        url = f"http://{browser_host}:{args.port}"
        timer = threading.Timer(1.2, webbrowser.open, args=[url])
        timer.daemon = True
        timer.start()

    uvicorn.run(
        "rag.api.app:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct and return the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="rag",
        description="University AI Module RAG Q&A Assistant",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Index PDFs incrementally from data/pdfs/")
    p_ingest.add_argument("--dir", type=str, default=None, help="Override PDF directory")
    p_ingest.add_argument(
        "--force",
        action="store_true",
        help="Re-index all PDFs regardless of SHA-256 hash",
    )
    p_ingest.set_defaults(func=_cmd_ingest)

    p_status = sub.add_parser("status", help="Show indexed PDFs and configuration status")
    p_status.set_defaults(func=_cmd_status)

    p_ask = sub.add_parser("ask", help="Ask one question in the terminal")
    p_ask.add_argument("question", type=str, help="Question to ask")
    p_ask.add_argument("--session", type=str, default=None, help="Optional session UUID")
    p_ask.set_defaults(func=_cmd_ask)

    p_serve = sub.add_parser("serve", help="Start FastAPI server and built-in web chat UI")
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.add_argument(
        "--sync",
        action="store_true",
        help="Run incremental PDF ingestion before starting the local server",
    )
    p_serve.add_argument(
        "--open",
        action="store_true",
        help="Automatically open the chat UI in your default browser after startup",
    )
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint wired to `[project.scripts] rag = 'rag:main'`."""
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
