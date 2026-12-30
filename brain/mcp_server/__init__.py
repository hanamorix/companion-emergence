"""brain.mcp_server — MCP server exposing brain-tools to Claude.

Spawned as `python -m brain.mcp_server --persona-dir <path>` by
ClaudeCliProvider via --mcp-config. Lifecycle is per-chat-call: claude
spawns this process when it resolves the mcp config; the process runs
until claude closes the stdio connection.

Public surface:
    run_server(persona_dir: Path) — entry; runs until stdio closes
    register_tools                 — re-exported from .tools for testing

Spec: the 2026-04-27 MCP-config-path design, never committed and lost (#797).
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import suppress
from io import TextIOWrapper
from pathlib import Path

import anyio
from mcp.server import Server
from mcp.server.stdio import stdio_server

from brain.mcp_server.tools import register_tools
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import MemoryStore
from brain.utils.llm_output import whole_text
from brain.utils.sqlite_open import mark_tool_server

__all__ = ["run_server", "register_tools"]

logger = logging.getLogger(__name__)


def run_server(persona_dir: Path, *, tool_prefix: str = "") -> None:
    """Run the MCP server stdio loop until the client disconnects.

    Raises FileNotFoundError if persona_dir does not exist.
    """
    if not persona_dir.is_dir():
        raise FileNotFoundError(f"persona_dir does not exist: {persona_dir}")
    mark_tool_server()  # every reply waits for this process's first opens (#838 B100)
    asyncio.run(_run(persona_dir, tool_prefix))


async def _readable_lines() -> AsyncIterator[str]:
    """The messages on stdin, read as ``stdio_server`` reads them, with "?" for half an emoji in a text (#1016): the library
    drops a message that holds one, and the call in it would never be answered."""
    async for line in anyio.wrap_file(TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace")):
        if "\\ud" in line.lower():  # an escaped half, or a whole emoji escaped as its two halves
            with suppress(ValueError, RecursionError):  # not JSON: the library answers for it
                line = whole_text(json.dumps(json.loads(line), ensure_ascii=False))
        yield line


async def _run(persona_dir: Path, tool_prefix: str = "") -> None:
    _load_vocabulary(persona_dir)
    server = Server("brain-tools")
    store = MemoryStore(db_path=persona_dir / "memories.db")
    hebbian = HebbianMatrix(db_path=persona_dir / "hebbian.db")
    try:
        register_tools(
            server, persona_dir=persona_dir, store=store, hebbian=hebbian, tool_prefix=tool_prefix
        )
        async with stdio_server(stdin=_readable_lines()) as (read_stream, write_stream):
            await server.run(
                read_stream,
                write_stream,
                server.create_initialization_options(),
            )
    finally:
        try:
            hebbian.close()
        finally:
            store.close()


def _load_vocabulary(persona_dir: Path) -> None:
    """Register the persona's own emotion names in this process before any tool runs (#689).

    The brain tools (record_monologue, add_memory, the emotion reads) run in this per-turn process, and the registry is
    per process; without this every name outside the baseline is unknown here. No store, so no rebuild from memories and no
    clean-up of core entries; a corrupt file is repaired like any other read of it (`vocabulary_file.repair`, #838 B6), and one
    that cannot be read is left as it is (logged, baseline names only). Fail-soft: the tools must still serve.
    """
    try:
        from brain.emotion.persona_loader import load_persona_vocabulary
        from brain.emotion.vocabulary_file import vocabulary_path

        load_persona_vocabulary(vocabulary_path(persona_dir), read_only=True, persona_dir=persona_dir)
    except Exception:  # noqa: BLE001
        logger.warning("mcp server: could not load the persona vocabulary; tools see only the baseline names", exc_info=True)
