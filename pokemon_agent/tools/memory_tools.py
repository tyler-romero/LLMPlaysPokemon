"""Domain-agnostic tools over the SQLite three-tier memory store (L0 pinned cache, L1 index, L2 event log)."""

import base64
import logging

from pokemon_agent.game.emulator import Emulator
from pokemon_agent.game.observation import at_model_scale
from pokemon_agent.memory.store import (
    DEFAULT_QUERY_LIMIT,
    DEFAULT_SEARCH_LIMIT,
    L0_MAX_CHARS,
    MAX_QUERY_LIMIT,
    MAX_SEARCH_LIMIT,
    MemoryStore,
    MemoryStoreError,
)
from pokemon_agent.tools.base import Tool, ToolError, ToolOutput

logger = logging.getLogger(__name__)

MEMORY_READ_TOOL_NAMES = ("memory_describe", "memory_search", "memory_query", "memory_view_asset")
MEMORY_WRITE_TOOL_NAMES = ("note_set", "note_remove")
MEMORY_TOOL_NAMES = (*MEMORY_READ_TOOL_NAMES, *MEMORY_WRITE_TOOL_NAMES)


class MemoryTool(Tool):
    """Base for tools backed by `MemoryStore`."""

    def __init__(self, emulator: Emulator, memory: MemoryStore | None = None):
        super().__init__(emulator)
        self.store = memory or MemoryStore()


class MemoryDescribeTool(MemoryTool):
    name = "memory_describe"
    description = (
        "Inspect the memory database schema: tables (`events`, `assets`, `episodes`, `notes`), row counts, "
        "event `kind`/`name` breakdown, active notes, and auto-discovered `payload_json` paths with sample values. "
        "Call this first before writing SQL queries so you know exact column names and JSON paths."
    )
    parameters = {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }

    def execute(self, tool_input: dict) -> str:
        return self.store.describe()


class MemorySearchTool(MemoryTool):
    name = "memory_search"
    description = (
        "Run SQLite FTS5 full-text search (BM25-ranked) across the immutable event log (`events`), your notes "
        "(`notes`), and compaction `episodes`. Returns ranked snippets with exact `seq`, `turn`, or note `key` "
        "pointers so you can follow up with `memory_query` or `memory_view_asset`. Supports FTS5 syntax "
        '("exact phrase", OR, NOT, prefix*).'
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": 'Full-text search query (e.g. \'"exact phrase"\', \'alpha OR beta\', \'prefix*\').',
            },
            "scope": {
                "type": "string",
                "enum": ["all", "events", "notes", "episodes"],
                "description": "Which tier/table to search (default: 'all').",
            },
            "kind": {
                "type": "string",
                "description": "Optional filter on `events.kind` when searching events (e.g. 'observation', 'tool', 'reasoning').",
            },
            "from_turn": {
                "type": "integer",
                "description": "Optional inclusive lower bound on turn number.",
            },
            "to_turn": {
                "type": "integer",
                "description": "Optional inclusive upper bound on turn number.",
            },
            "limit": {
                "type": "integer",
                "description": f"Max matches per section (default {DEFAULT_SEARCH_LIMIT}, max {MAX_SEARCH_LIMIT}).",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    }

    def execute(self, tool_input: dict) -> str:
        try:
            return self.store.search(
                tool_input.get("query", ""),
                scope=tool_input.get("scope") or "all",
                kind=tool_input.get("kind"),
                from_turn=tool_input.get("from_turn"),
                to_turn=tool_input.get("to_turn"),
                limit=tool_input.get("limit") or DEFAULT_SEARCH_LIMIT,
            )
        except MemoryStoreError as e:
            return ToolError(str(e))


class MemoryQueryTool(MemoryTool):
    name = "memory_query"
    description = (
        "Run a read-only SQLite SQL query over `events`, `assets`, `episodes`, `notes`, and their FTS5 tables "
        "(`events_fts`, `notes_fts`, `episodes_fts`). Use `json_extract(payload_json, '$.path')` to filter or "
        "aggregate structured event payloads, and JOIN `notes` with `events` to verify whether anything changed "
        "since a note's `updated_turn` or `source_seqs`. Call `memory_describe` first to see exact fields."
    )
    parameters = {
        "type": "object",
        "properties": {
            "sql": {
                "type": "string",
                "description": "Read-only SQLite SELECT / WITH query.",
            },
            "limit": {
                "type": "integer",
                "description": f"Max rows to display (default {DEFAULT_QUERY_LIMIT}, max {MAX_QUERY_LIMIT}).",
            },
        },
        "required": ["sql"],
        "additionalProperties": False,
    }

    def execute(self, tool_input: dict) -> str:
        try:
            return self.store.query(
                tool_input.get("sql", ""),
                limit=tool_input.get("limit") or DEFAULT_QUERY_LIMIT,
            )
        except MemoryStoreError as e:
            return ToolError(str(e))


class MemoryViewAssetTool(MemoryTool):
    name = "memory_view_asset"
    description = (
        "Retrieve and view a stored binary/image asset from the `assets` table (such as a past screenshot). "
        "Pass either `asset_id` or `event_seq` (discovered via `memory_search` or `memory_query`)."
    )
    parameters = {
        "type": "object",
        "properties": {
            "asset_id": {
                "type": "string",
                "description": "Asset ID from `assets.asset_id`.",
            },
            "event_seq": {
                "type": "integer",
                "description": "Event `seq` whose attached asset to view (alternative to `asset_id`).",
            },
        },
        "additionalProperties": False,
    }

    def execute(self, tool_input: dict) -> str | ToolOutput:
        asset_id = tool_input.get("asset_id")
        event_seq = tool_input.get("event_seq")
        if not asset_id and event_seq is None:
            return ToolError("Error: provide either 'asset_id' or 'event_seq'.")
        asset = self.store.get_asset(asset_id=asset_id, event_seq=event_seq)
        if asset is None:
            target = f"asset_id={asset_id!r}" if asset_id else f"event_seq={event_seq}"
            return ToolError(f"Error: no asset found for {target}.")
        meta_bits = [f"asset_id={asset.asset_id}", f"turn={asset.turn}"]
        if asset.event_seq is not None:
            meta_bits.append(f"event_seq={asset.event_seq}")
        if asset.meta:
            meta_bits.append(f"meta={asset.meta}")
        caption = "Asset " + " · ".join(meta_bits)
        if asset.mime_type.startswith("image/"):
            png = at_model_scale(asset.data) if asset.mime_type == "image/png" else asset.data
            return ToolOutput(text=caption, images=[base64.standard_b64encode(png).decode()])
        return f"{caption} ({asset.mime_type}, {len(asset.data):,} bytes)"


class NoteSetTool(MemoryTool):
    name = "note_set"
    description = (
        "Create or update a note in the `notes` table (keyed upsert). Notes are optional hypotheses, summaries, or "
        "bookmarks—never a replacement for the lossless `events` log.\n"
        f"* `pinned=true` puts the note in L0 hot cache (always injected into every turn, surviving compaction; "
        f"total pinned budget is {L0_MAX_CHARS:,} chars).\n"
        "* `pinned=false` keeps the note in L1 (not injected every turn, but FTS5/SQL-searchable and promotable "
        "later). Omitting `pinned` keeps an existing note's pin status (or false for a new note).\n"
        "* Pass `source_seqs` with the `events.seq` IDs that support the note so you can verify or invalidate it later."
    )
    parameters = {
        "type": "object",
        "properties": {
            "key": {
                "type": "string",
                "description": "Unique key naming the note (e.g. 'plan/current', 'hypothesis/route').",
            },
            "content": {
                "type": "string",
                "description": "Concise plain-text content for the note.",
            },
            "pinned": {
                "type": "boolean",
                "description": "True for L0 hot cache (injected every turn); false for L1 indexed note.",
            },
            "source_seqs": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Optional list of `events.seq` IDs providing provenance for this note.",
            },
        },
        "required": ["key", "content"],
        "additionalProperties": False,
    }

    def execute(self, tool_input: dict) -> str:
        try:
            result = self.store.note_set(
                tool_input.get("key", ""),
                tool_input.get("content", ""),
                pinned=tool_input.get("pinned"),
                source_seqs=tool_input.get("source_seqs"),
            )
        except MemoryStoreError as e:
            return ToolError(str(e))
        logger.info(f"[Memory] {result}")
        return result


class NoteRemoveTool(MemoryTool):
    name = "note_remove"
    description = (
        "Soft-delete an active note by `key` (unpins it from L0 and sets `deleted_turn`). "
        "Removed notes remain queryable in SQLite (`WHERE deleted_turn IS NOT NULL`) for auditing past beliefs."
    )
    parameters = {
        "type": "object",
        "properties": {
            "key": {
                "type": "string",
                "description": "Key of the active note to remove.",
            },
        },
        "required": ["key"],
        "additionalProperties": False,
    }

    def execute(self, tool_input: dict) -> str:
        try:
            result = self.store.note_remove(tool_input.get("key", ""))
        except MemoryStoreError as e:
            return ToolError(str(e))
        logger.info(f"[Memory] {result}")
        return result
