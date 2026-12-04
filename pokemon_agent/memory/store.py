"""Domain-agnostic three-tier agent memory over an immutable SQLite event log.

Architecture (inspired by *The Bitter Lesson for Agent Memory*):
* L2 (Event Log): Append-only `events` (+ FTS5 `events_fts`) and binary `assets` — lossless ground truth.
* L1 (Index): Compaction `episodes` (+ FTS5 `episodes_fts`) and unpinned `notes` (`pinned = 0`, + FTS5 `notes_fts`)
  with provenance pointers (`source_seqs`) back into `events`.
* L0 (Hot Cache): Pinned `notes` (`pinned = 1`), strictly size-capped and rendered directly into context on every turn.

This module knows nothing about Pokemon or any specific host environment; domain-specific observations live inside
`events.payload_json` and are auto-discovered by `describe()`.
"""

import json
import os
import re
import shutil
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

DEFAULT_DB_NAME = "memory.db"
L0_MAX_CHARS = 3_000
NOTE_MAX_CHARS = 20_000
MAX_RESULT_CHARS = 20_000
DEFAULT_QUERY_LIMIT = 100
MAX_QUERY_LIMIT = 500
DEFAULT_SEARCH_LIMIT = 20
MAX_SEARCH_LIMIT = 50
QUERY_TIMEOUT_SECONDS = 3.0

_ALLOWED_READONLY_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
}
if hasattr(sqlite3, "SQLITE_RECURSIVE"):
    _ALLOWED_READONLY_ACTIONS.add(sqlite3.SQLITE_RECURSIVE)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS events (
    seq          INTEGER PRIMARY KEY AUTOINCREMENT,
    turn         INTEGER NOT NULL,
    ts           REAL NOT NULL,
    kind         TEXT NOT NULL,
    name         TEXT,
    text         TEXT NOT NULL DEFAULT '',
    payload_json TEXT,
    ok           INTEGER
);
CREATE INDEX IF NOT EXISTS idx_events_turn ON events(turn);
CREATE INDEX IF NOT EXISTS idx_events_kind_name ON events(kind, name);

CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(
    kind,
    name,
    text,
    payload_json,
    content='events',
    content_rowid='seq',
    tokenize='unicode61'
);
CREATE TRIGGER IF NOT EXISTS events_ai AFTER INSERT ON events BEGIN
    INSERT INTO events_fts(rowid, kind, name, text, payload_json)
    VALUES (new.seq, new.kind, COALESCE(new.name, ''), new.text, COALESCE(new.payload_json, ''));
END;

CREATE TABLE IF NOT EXISTS assets (
    asset_id   TEXT PRIMARY KEY,
    event_seq  INTEGER REFERENCES events(seq),
    turn       INTEGER NOT NULL,
    ts         REAL NOT NULL,
    mime_type  TEXT NOT NULL,
    meta_json  TEXT,
    data       BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_assets_turn ON assets(turn);
CREATE INDEX IF NOT EXISTS idx_assets_event_seq ON assets(event_seq);

CREATE TABLE IF NOT EXISTS episodes (
    episode_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    start_turn   INTEGER NOT NULL,
    end_turn     INTEGER NOT NULL,
    start_seq    INTEGER NOT NULL,
    end_seq      INTEGER NOT NULL,
    ts           REAL NOT NULL,
    title        TEXT NOT NULL DEFAULT '',
    summary      TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
    title,
    summary,
    content='episodes',
    content_rowid='episode_id',
    tokenize='unicode61'
);
CREATE TRIGGER IF NOT EXISTS episodes_ai AFTER INSERT ON episodes BEGIN
    INSERT INTO episodes_fts(rowid, title, summary)
    VALUES (new.episode_id, new.title, new.summary);
END;
CREATE TRIGGER IF NOT EXISTS episodes_ad AFTER DELETE ON episodes BEGIN
    INSERT INTO episodes_fts(episodes_fts, rowid, title, summary)
    VALUES('delete', old.episode_id, old.title, old.summary);
END;
CREATE TRIGGER IF NOT EXISTS episodes_au AFTER UPDATE ON episodes BEGIN
    INSERT INTO episodes_fts(episodes_fts, rowid, title, summary)
    VALUES('delete', old.episode_id, old.title, old.summary);
    INSERT INTO episodes_fts(rowid, title, summary)
    VALUES (new.episode_id, new.title, new.summary);
END;

CREATE TABLE IF NOT EXISTS notes (
    key          TEXT PRIMARY KEY,
    content      TEXT NOT NULL,
    source_seqs  TEXT NOT NULL DEFAULT '[]',
    pinned       INTEGER NOT NULL DEFAULT 0,
    created_turn INTEGER NOT NULL,
    updated_turn INTEGER NOT NULL,
    updated_ts   REAL NOT NULL,
    deleted_turn INTEGER
);
CREATE INDEX IF NOT EXISTS idx_notes_active_pinned ON notes(deleted_turn, pinned);

CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
    key,
    content,
    content='notes',
    content_rowid='rowid',
    tokenize='unicode61'
);
CREATE TRIGGER IF NOT EXISTS notes_ai AFTER INSERT ON notes BEGIN
    INSERT INTO notes_fts(rowid, key, content) VALUES (new.rowid, new.key, new.content);
END;
CREATE TRIGGER IF NOT EXISTS notes_ad AFTER DELETE ON notes BEGIN
    INSERT INTO notes_fts(notes_fts, rowid, key, content) VALUES('delete', old.rowid, old.key, old.content);
END;
CREATE TRIGGER IF NOT EXISTS notes_au AFTER UPDATE ON notes BEGIN
    INSERT INTO notes_fts(notes_fts, rowid, key, content) VALUES('delete', old.rowid, old.key, old.content);
    INSERT INTO notes_fts(rowid, key, content) VALUES (new.rowid, new.key, new.content);
END;
"""


@dataclass(frozen=True)
class AssetRecord:
    asset_id: str
    event_seq: int | None
    turn: int
    ts: float
    mime_type: str
    meta: dict[str, Any]
    data: bytes


class MemoryStoreError(ValueError):
    """Validation or query error returned cleanly to the caller/model."""


def _readonly_authorizer(action: int, arg1: str | None, arg2: str | None, db_name: str | None, source: str | None):
    if action in _ALLOWED_READONLY_ACTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _one_line(text: str, limit: int = 120) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


_XML_TAG_ONLY = re.compile(r"^</?[A-Za-z_][A-Za-z0-9_.-]*(?:\s+[^>]*)?/?>$")
_INLINE_XML_TAGS = re.compile(r"</?[A-Za-z_][A-Za-z0-9_.-]*(?:\s+[^>]*)?/?>")


def _extract_episode_title(summary: str, fallback: str) -> str:
    """Pick the first meaningful prose line from a summary, skipping bare XML tags and rules."""
    for raw in summary.splitlines():
        line = raw.strip()
        if not line or _XML_TAG_ONLY.match(line):
            continue
        cleaned = _INLINE_XML_TAGS.sub("", line).strip()
        cleaned = re.sub(r"^(?:#+\s*|[-*•]\s*)", "", cleaned).strip()
        if not cleaned or set(cleaned) <= {"-", "=", "_", "*"}:
            continue
        return _one_line(cleaned, 80)
    return fallback


def _fallback_fts_query(raw: str) -> str:
    """Turn arbitrary user/model text into a safe FTS5 AND-query of quoted alphanumeric tokens."""
    tokens = re.findall(r"[A-Za-z0-9_]+", raw)
    return " ".join(f'"{tok}"' for tok in tokens)


def _format_cell(value: Any, max_len: int = 400) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<blob {len(value)} bytes>"
    text = str(value)
    if len(text) > max_len:
        return text[: max_len - 1] + "…"
    return text


def _discover_json_paths(payloads: list[str], max_depth: int = 2) -> list[tuple[str, str, str]]:
    """Inspect a sample of JSON objects and return [(json_path, types, sample_value), ...]."""
    seen: dict[str, tuple[set[str], str]] = {}

    def walk(obj: Any, prefix: str, depth: int):
        if isinstance(obj, dict) and depth <= max_depth:
            for k, v in obj.items():
                if not isinstance(k, str):
                    continue
                path = f"{prefix}.{k}" if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k) else f'{prefix}."{k}"'
                tname = type(v).__name__ if v is not None else "null"
                if path not in seen:
                    seen[path] = ({tname}, _one_line(_json_dumps(v), 60))
                else:
                    types, sample = seen[path]
                    types.add(tname)
                    if sample == "null" and v is not None:
                        seen[path] = (types, _one_line(_json_dumps(v), 60))
                if isinstance(v, dict) and depth < max_depth:
                    walk(v, path, depth + 1)

    for raw in payloads:
        try:
            parsed = json.loads(raw)
        except Exception:
            continue
        if isinstance(parsed, dict):
            walk(parsed, "$", 1)

    return [(path, "/".join(sorted(types)), sample) for path, (types, sample) in sorted(seen.items())]


class MemoryStore:
    """SQLite-backed L0/L1/L2 memory store shared by agents, tools, and the observer."""

    def __init__(self, db_path: str | Path = ":memory:", l0_max_chars: int = L0_MAX_CHARS):
        self.db_path = ":memory:" if str(db_path) == ":memory:" else str(Path(db_path).resolve())
        self.l0_max_chars = l0_max_chars
        self.turn: int = 0
        self._lock = threading.RLock()
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=10.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.commit()

    def close(self):
        with self._lock:
            self._conn.close()

    # ----- checkpoints & durability -------------------------------------------------------------------------------

    def snapshot_to(self, destination: str | Path):
        """Write an atomic, consistent snapshot of the SQLite database using the online backup API."""
        dest = Path(destination).resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        if tmp.exists():
            tmp.unlink()
        with self._lock:
            backup_conn = sqlite3.connect(str(tmp))
            try:
                self._conn.backup(backup_conn)
            finally:
                backup_conn.close()
        os.replace(tmp, dest)

    @staticmethod
    def restore_from(source: str | Path, destination: str | Path):
        """Replace `destination` with a copy of `source`, clearing any stale WAL/SHM sidecars."""
        src = Path(source).resolve()
        dest = Path(destination).resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        for sidecar in (Path(f"{dest}-wal"), Path(f"{dest}-shm")):
            if sidecar.exists():
                sidecar.unlink()
        shutil.copy2(src, dest)

    # ----- L2 writes (immutable event log & assets) ---------------------------------------------------------------

    def append_event(
        self,
        kind: str,
        *,
        name: str | None = None,
        text: str = "",
        payload: Any = None,
        ok: bool | None = None,
        turn: int | None = None,
        ts: float | None = None,
    ) -> int:
        """Append one immutable event to L2 and return its `seq`."""
        event_turn = self.turn if turn is None else int(turn)
        event_ts = time.time() if ts is None else float(ts)
        payload_json = None if payload is None else (_json_dumps(payload) if not isinstance(payload, str) else payload)
        ok_int = None if ok is None else (1 if ok else 0)
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO events(turn, ts, kind, name, text, payload_json, ok) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (event_turn, event_ts, kind, name, text or "", payload_json, ok_int),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def add_asset(
        self,
        data: bytes,
        *,
        mime_type: str = "image/png",
        event_seq: int | None = None,
        meta: dict[str, Any] | None = None,
        turn: int | None = None,
        ts: float | None = None,
    ) -> str:
        """Store a binary asset linked to an L2 event and return its short `asset_id`."""
        asset_id = uuid.uuid4().hex[:10]
        asset_turn = self.turn if turn is None else int(turn)
        asset_ts = time.time() if ts is None else float(ts)
        meta_json = _json_dumps(meta) if meta is not None else None
        with self._lock:
            self._conn.execute(
                "INSERT INTO assets(asset_id, event_seq, turn, ts, mime_type, meta_json, data) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (asset_id, event_seq, asset_turn, asset_ts, mime_type, meta_json, sqlite3.Binary(data)),
            )
            self._conn.commit()
        return asset_id

    def get_asset(self, asset_id: str | None = None, *, event_seq: int | None = None) -> AssetRecord | None:
        """Fetch an asset by `asset_id` or the first asset linked to `event_seq`."""
        with self._lock:
            if asset_id:
                row = self._conn.execute(
                    "SELECT asset_id, event_seq, turn, ts, mime_type, meta_json, data "
                    "FROM assets WHERE asset_id = ?",
                    (asset_id,),
                ).fetchone()
            elif event_seq is not None:
                row = self._conn.execute(
                    "SELECT asset_id, event_seq, turn, ts, mime_type, meta_json, data "
                    "FROM assets WHERE event_seq = ? ORDER BY rowid ASC LIMIT 1",
                    (int(event_seq),),
                ).fetchone()
            else:
                return None
        if row is None:
            return None
        meta = json.loads(row["meta_json"]) if row["meta_json"] else {}
        return AssetRecord(
            asset_id=row["asset_id"],
            event_seq=row["event_seq"],
            turn=row["turn"],
            ts=row["ts"],
            mime_type=row["mime_type"],
            meta=meta,
            data=bytes(row["data"]),
        )

    # ----- L1 automatic episode index (populated on compaction) ---------------------------------------------------

    def record_episode(
        self,
        summary: str,
        *,
        title: str = "",
        end_turn: int | None = None,
        ts: float | None = None,
    ) -> int:
        """Record an L1 episode spanning from the previous episode's end up to the latest L2 event.

        If a compaction fires back-to-back with no new non-compaction events since the previous episode (e.g.
        automatic + manual compaction on the same turn), the latest episode is updated in place instead of creating
        a 1-event duplicate.
        """
        ep_ts = time.time() if ts is None else float(ts)
        summary_text = (summary or "").strip()
        with self._lock:
            prev = self._conn.execute(
                "SELECT episode_id, start_turn, end_turn, start_seq, end_seq FROM episodes "
                "ORDER BY episode_id DESC LIMIT 1"
            ).fetchone()
            bounds = self._conn.execute("SELECT MIN(seq), MAX(seq), MIN(turn), MAX(turn) FROM events").fetchone()
            min_seq, max_seq, min_turn, max_turn = bounds
            ep_end_turn = end_turn if end_turn is not None else (max_turn if max_turn is not None else self.turn)

            if prev is not None:
                new_work = self._conn.execute(
                    "SELECT COUNT(*) FROM events WHERE seq > ? AND kind != 'compaction'",
                    (prev["end_seq"],),
                ).fetchone()[0]
                if new_work == 0:
                    ep_start_turn = prev["start_turn"]
                    ep_end_seq = max_seq if max_seq is not None else prev["end_seq"]
                    ep_title = title or _extract_episode_title(summary_text, f"Turns {ep_start_turn}-{ep_end_turn}")
                    self._conn.execute(
                        "UPDATE episodes SET end_turn = ?, end_seq = ?, ts = ?, title = ?, summary = ? "
                        "WHERE episode_id = ?",
                        (max(prev["end_turn"], ep_end_turn), ep_end_seq, ep_ts, ep_title, summary_text, prev["episode_id"]),
                    )
                    self._conn.commit()
                    return int(prev["episode_id"])

            start_seq = (prev["end_seq"] + 1) if prev else (min_seq or 0)
            end_seq = max_seq or start_seq
            start_turn = (prev["end_turn"] + 1) if prev else (min_turn or 1)
            if start_turn > ep_end_turn:
                start_turn = ep_end_turn
            ep_title = title or _extract_episode_title(summary_text, f"Turns {start_turn}-{ep_end_turn}")
            cur = self._conn.execute(
                "INSERT INTO episodes(start_turn, end_turn, start_seq, end_seq, ts, title, summary) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (start_turn, ep_end_turn, start_seq, end_seq, ep_ts, ep_title, summary_text),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    # ----- L0 / L1 notes (unified table with `pinned` flag) -------------------------------------------------------

    def note_set(
        self,
        key: str,
        content: str,
        *,
        pinned: bool | None = None,
        source_seqs: list[int] | None = None,
    ) -> str:
        """Create or update a note. `pinned=True` places it in L0 (hot cache); `pinned=False` keeps it in L1."""
        key = (key or "").strip()
        if not key:
            raise MemoryStoreError("Error: note 'key' must be a non-empty string.")
        if len(key) > 120:
            raise MemoryStoreError("Error: note 'key' must be at most 120 characters.")
        if not isinstance(content, str) or not content.strip():
            raise MemoryStoreError("Error: note 'content' must be a non-empty string.")
        if len(content) > NOTE_MAX_CHARS:
            raise MemoryStoreError(
                f"Error: note content is {len(content):,} chars, exceeding the {NOTE_MAX_CHARS:,}-char limit."
            )
        seqs_json: str | None = None
        if source_seqs is not None:
            if not isinstance(source_seqs, list) or not all(
                isinstance(s, int) and not isinstance(s, bool) and s > 0 for s in source_seqs
            ):
                raise MemoryStoreError("Error: 'source_seqs' must be a list of positive integer event seq IDs.")
            seqs_json = _json_dumps(sorted(set(source_seqs)))

        now = time.time()
        turn = self.turn
        with self._lock:
            existing = self._conn.execute(
                "SELECT key, content, source_seqs, pinned, created_turn, deleted_turn FROM notes WHERE key = ?",
                (key,),
            ).fetchone()
            is_active = existing is not None and existing["deleted_turn"] is None
            target_pinned = (
                bool(pinned) if pinned is not None else (bool(existing["pinned"]) if is_active else False)
            )
            target_seqs = seqs_json if seqs_json is not None else (existing["source_seqs"] if is_active else "[]")

            if target_pinned:
                others = self._conn.execute(
                    "SELECT key, length(content) AS sz FROM notes "
                    "WHERE pinned = 1 AND deleted_turn IS NULL AND key != ? ORDER BY key",
                    (key,),
                ).fetchall()
                used_other = sum(r["sz"] for r in others)
                if used_other + len(content) > self.l0_max_chars:
                    breakdown = ", ".join(f"{r['key']} ({r['sz']} chars)" for r in others) or "none"
                    raise MemoryStoreError(
                        f"Error: pinning '{key}' ({len(content)} chars) would use "
                        f"{used_other + len(content):,}/{self.l0_max_chars:,} chars of the L0 pinned budget. "
                        f"Currently pinned: {breakdown}. Unpin or shorten a pinned note first, or save with "
                        "pinned=false to store it in L1."
                    )

            if existing is None:
                self._conn.execute(
                    "INSERT INTO notes(key, content, source_seqs, pinned, created_turn, updated_turn, updated_ts, "
                    "deleted_turn) VALUES (?, ?, ?, ?, ?, ?, ?, NULL)",
                    (key, content, target_seqs, int(target_pinned), turn, turn, now),
                )
                verb = "Created"
            else:
                created_turn = existing["created_turn"] if is_active else turn
                self._conn.execute(
                    "UPDATE notes SET content = ?, source_seqs = ?, pinned = ?, created_turn = ?, "
                    "updated_turn = ?, updated_ts = ?, deleted_turn = NULL WHERE key = ?",
                    (content, target_seqs, int(target_pinned), created_turn, turn, now, key),
                )
                verb = "Updated" if is_active else "Restored"
            self._conn.commit()
            l0_used = self._l0_used_chars()

        tier = f"L0 pinned ({l0_used:,}/{self.l0_max_chars:,} chars)" if target_pinned else "L1 indexed"
        return f"{verb} note '{key}' [{tier}] at turn {turn} ({len(content):,} chars)."

    def note_remove(self, key: str) -> str:
        """Soft-delete an active note (unpins it and sets `deleted_turn`, preserving audit history in SQLite)."""
        key = (key or "").strip()
        if not key:
            raise MemoryStoreError("Error: note 'key' is required.")
        now = time.time()
        turn = self.turn
        with self._lock:
            row = self._conn.execute(
                "SELECT deleted_turn FROM notes WHERE key = ?", (key,)
            ).fetchone()
            if row is None or row["deleted_turn"] is not None:
                raise MemoryStoreError(f"Error: no active note named '{key}'.")
            self._conn.execute(
                "UPDATE notes SET pinned = 0, deleted_turn = ?, updated_turn = ?, updated_ts = ? WHERE key = ?",
                (turn, turn, now, key),
            )
            self._conn.commit()
        return f"Removed note '{key}' at turn {turn} (soft-deleted; still queryable in `notes` where deleted_turn IS NOT NULL)."

    def _l0_used_chars(self) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(SUM(length(content)), 0) FROM notes WHERE pinned = 1 AND deleted_turn IS NULL"
        ).fetchone()
        return int(row[0])

    def build_fallback_episode_summary(self, end_turn: int | None = None) -> str:
        """Deterministic domain-agnostic episode digest used if LLM episode summarization fails."""
        with self._lock:
            prev = self._conn.execute(
                "SELECT end_turn, end_seq FROM episodes ORDER BY episode_id DESC LIMIT 1"
            ).fetchone()
            start_seq = (prev["end_seq"] + 1) if prev else 1
            rows = self._conn.execute(
                "SELECT kind, COALESCE(name, '') AS name, COUNT(*) AS n "
                "FROM events WHERE seq >= ? GROUP BY kind, name ORDER BY n DESC LIMIT 10",
                (start_seq,),
            ).fetchall()
            bounds = self._conn.execute(
                "SELECT MIN(turn), MAX(turn), COUNT(*) FROM events WHERE seq >= ?",
                (start_seq,),
            ).fetchone()
        min_t, max_t, total = bounds
        t0 = min_t or ((prev["end_turn"] + 1) if prev else 1)
        t1 = end_turn if end_turn is not None else (max_t or self.turn)
        breakdown = ", ".join(f"{(r['kind'] + '/' + r['name']) if r['name'] else r['kind']}={r['n']}" for r in rows)
        return f"Segment turns {t0}-{t1} ({total} events)\n- Event breakdown: {breakdown or 'none'}"

    # ----- L0 prompt rendering & observer views -------------------------------------------------------------------

    def render_l0(self, recent_episodes: int = 5, max_l1_notes: int = 10) -> str:
        """Render L0 pinned notes + high-scent L1 pointers (recent episodes & unpinned note keys) for each turn."""
        with self._lock:
            pinned = self._conn.execute(
                "SELECT key, content, source_seqs, updated_turn FROM notes "
                "WHERE pinned = 1 AND deleted_turn IS NULL ORDER BY key"
            ).fetchall()
            event_stats = self._conn.execute(
                "SELECT COUNT(*), MIN(turn), MAX(turn), MAX(seq) FROM events"
            ).fetchone()
            obs_row = self._conn.execute(
                "SELECT seq FROM events WHERE kind = 'observation' ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            l1_note_count = self._conn.execute(
                "SELECT COUNT(*) FROM notes WHERE pinned = 0 AND deleted_turn IS NULL"
            ).fetchone()[0]
            l1_notes = self._conn.execute(
                "SELECT key, updated_turn FROM notes "
                "WHERE pinned = 0 AND deleted_turn IS NULL ORDER BY updated_turn DESC LIMIT ?",
                (max_l1_notes,),
            ).fetchall()
            ep_count = self._conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
            episodes = self._conn.execute(
                "SELECT episode_id, start_turn, end_turn, start_seq, end_seq, title "
                "FROM episodes ORDER BY episode_id DESC LIMIT ?",
                (recent_episodes,),
            ).fetchall()

        used = sum(len(r["content"]) for r in pinned)
        lines = [f"Pinned working memory (L0 — {used:,}/{self.l0_max_chars:,} chars):"]
        if not pinned:
            lines.append("(empty — use note_set with pinned=true for active working context that survives context rotation)")
        else:
            for row in pinned:
                seqs = json.loads(row["source_seqs"] or "[]")
                refs = f", refs: {','.join(map(str, seqs))}" if seqs else ""
                lines.append(f"[{row['key']}] (turn {row['updated_turn']}{refs})")
                lines.append(row["content"])

        ev_count, min_t, max_t, max_seq = event_stats
        if ev_count:
            obs_seq = obs_row[0] if obs_row else None
            seq_info = (
                f"latest seq={max_seq}"
                if obs_seq is None or obs_seq == max_seq
                else f"latest seq={max_seq}, observation seq={obs_seq}"
            )
            span = f"turns {min_t}-{max_t}, {seq_info}"
        else:
            span = "empty"
        lines.append(
            f"Memory store index: {ev_count:,} events ({span}), {l1_note_count} unpinned notes, {ep_count} episodes."
        )
        if episodes:
            header = (
                f"Recent L1 episodes (showing {len(episodes)} of {ep_count}; full summaries in `episodes` table):"
                if ep_count > len(episodes)
                else "Recent L1 episodes (full summaries in `episodes` table):"
            )
            lines.append(header)
            for ep in episodes:
                lines.append(
                    f"  #{ep['episode_id']} (t{ep['start_turn']}-{ep['end_turn']}, seq {ep['start_seq']}-{ep['end_seq']}): "
                    f"{ep['title']}"
                )
        if l1_notes:
            note_list = ", ".join(f"{n['key']} (t{n['updated_turn']})" for n in l1_notes)
            more = f" (+{l1_note_count - len(l1_notes)} more)" if l1_note_count > len(l1_notes) else ""
            lines.append(f"Unpinned L1 notes: {note_list}{more}")
        lines.append("Query any tier with memory_describe / memory_search / memory_query / memory_view_asset.")
        return "\n".join(lines)

    def observer_snapshot(self) -> dict[str, Any]:
        """Structured snapshot of active/deleted notes, L1 episodes, and store counts for the observer UI."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT key, content, source_seqs, pinned, created_turn, updated_turn, updated_ts, deleted_turn "
                "FROM notes ORDER BY (deleted_turn IS NOT NULL) ASC, pinned DESC, key ASC"
            ).fetchall()
            ep_rows = self._conn.execute(
                "SELECT episode_id, start_turn, end_turn, start_seq, end_seq, title, length(summary) AS sz "
                "FROM episodes ORDER BY episode_id DESC LIMIT 100"
            ).fetchall()
            ev_count = self._conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            ep_count = self._conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
            as_count = self._conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0]
        notes = []
        deleted_notes = []
        l0_chars = 0
        for r in rows:
            size = len(r["content"])
            entry = {
                "key": r["key"],
                "pinned": bool(r["pinned"]),
                "source_seqs": json.loads(r["source_seqs"] or "[]"),
                "created_turn": r["created_turn"],
                "updated_turn": r["updated_turn"],
                "updated_ts": r["updated_ts"],
                "deleted_turn": r["deleted_turn"],
                "size": size,
            }
            if r["deleted_turn"] is None:
                if r["pinned"]:
                    l0_chars += size
                notes.append(entry)
            else:
                deleted_notes.append(entry)
        episodes = [
            {
                "episode_id": r["episode_id"],
                "start_turn": r["start_turn"],
                "end_turn": r["end_turn"],
                "start_seq": r["start_seq"],
                "end_seq": r["end_seq"],
                "title": r["title"],
                "size": r["sz"],
            }
            for r in ep_rows
        ]
        return {
            "notes": notes,
            "deleted_notes": deleted_notes,
            "episodes": episodes,
            "stats": {
                "events": ev_count,
                "episodes": ep_count,
                "assets": as_count,
                "l0_chars": l0_chars,
                "l0_max_chars": self.l0_max_chars,
            },
        }

    def render_episode_for_observer(self, episode_id: int) -> str:
        """Human-readable representation of one L1 episode for the observer HTTP endpoint."""
        with self._lock:
            row = self._conn.execute(
                "SELECT episode_id, start_turn, end_turn, start_seq, end_seq, title, summary "
                "FROM episodes WHERE episode_id = ?",
                (int(episode_id),),
            ).fetchone()
        if row is None:
            return f"Episode #{episode_id} not found."
        header = [
            f"# Episode #{row['episode_id']}: {row['title']}",
            f"turns {row['start_turn']}-{row['end_turn']} · seqs {row['start_seq']}-{row['end_seq']}",
            "",
        ]
        return "\n".join(header) + row["summary"]

    def render_note_for_observer(self, key: str) -> str:
        """Human-readable representation of one note (with provenance metadata) for the observer HTTP endpoint."""
        with self._lock:
            row = self._conn.execute(
                "SELECT key, content, source_seqs, pinned, created_turn, updated_turn, deleted_turn "
                "FROM notes WHERE key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return f"Note '{key}' not found."
        seqs = json.loads(row["source_seqs"] or "[]")
        status = "REMOVED" if row["deleted_turn"] is not None else ("L0 PINNED" if row["pinned"] else "L1 INDEXED")
        header = [
            f"# {row['key']}  [{status}]",
            f"created: turn {row['created_turn']} · updated: turn {row['updated_turn']}"
            + (f" · refs: {seqs}" if seqs else ""),
            "",
        ]
        return "\n".join(header) + row["content"]

    # ----- L1 / L2 read tools (describe, search, query) -----------------------------------------------------------

    def describe(self) -> str:
        """Inspect schemas, event counts, and auto-discovered `payload_json` paths across the store."""
        with self._lock:
            ev_count, min_t, max_t, min_seq, max_seq = self._conn.execute(
                "SELECT COUNT(*), MIN(turn), MAX(turn), MIN(seq), MAX(seq) FROM events"
            ).fetchone()
            kind_rows = self._conn.execute(
                "SELECT kind, COALESCE(name, '') AS name, COUNT(*) AS n, "
                "SUM(CASE WHEN ok = 0 THEN 1 ELSE 0 END) AS failed "
                "FROM events GROUP BY kind, name ORDER BY kind, n DESC"
            ).fetchall()
            kinds = [r[0] for r in self._conn.execute("SELECT DISTINCT kind FROM events ORDER BY kind").fetchall()]
            payload_samples: dict[str, list[str]] = {}
            for k in kinds:
                rows = self._conn.execute(
                    "SELECT payload_json FROM events WHERE kind = ? AND payload_json IS NOT NULL "
                    "ORDER BY seq DESC LIMIT 25",
                    (k,),
                ).fetchall()
                if rows:
                    payload_samples[k] = [r[0] for r in rows]
            asset_count = self._conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0]
            ep_count = self._conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
            notes_active = self._conn.execute(
                "SELECT key, pinned, updated_turn, length(content) AS sz "
                "FROM notes WHERE deleted_turn IS NULL ORDER BY pinned DESC, updated_turn DESC LIMIT 30"
            ).fetchall()
            notes_deleted = self._conn.execute(
                "SELECT COUNT(*) FROM notes WHERE deleted_turn IS NOT NULL"
            ).fetchone()[0]
            l0_used = self._l0_used_chars()

        lines = [
            "=== Memory Store Schema ===",
            f"events:   {ev_count:,} rows"
            + (f" (seq {min_seq}..{max_seq}, turns {min_t}..{max_t})" if ev_count else " (empty)")
            + "\n  columns: seq, turn, ts, kind, name, text, payload_json, ok  |  FTS5: events_fts(kind, name, text, payload_json)",
            f"assets:   {asset_count:,} rows"
            + "\n  columns: asset_id, event_seq, turn, ts, mime_type, meta_json, data (binary; use memory_view_asset)",
            f"episodes: {ep_count:,} rows"
            + "\n  columns: episode_id, start_turn, end_turn, start_seq, end_seq, ts, title, summary  |  FTS5: episodes_fts",
            f"notes:    {len(notes_active)} active ({l0_used:,}/{self.l0_max_chars:,} L0 pinned chars), {notes_deleted} soft-deleted"
            + "\n  columns: key, content, source_seqs, pinned, created_turn, updated_turn, updated_ts, deleted_turn  |  FTS5: notes_fts",
        ]

        if kind_rows:
            lines.append("\n=== Event Breakdown (kind / name) ===")
            for r in kind_rows:
                label = f"{r['kind']}/{r['name']}" if r["name"] else r["kind"]
                fail = f" ({r['failed']} failed)" if r["failed"] else ""
                lines.append(f"  {label}: {r['n']:,}{fail}")

        if payload_samples:
            lines.append("\n=== Observed payload_json Paths (query with json_extract(payload_json, '$.path')) ===")
            for k, samples in payload_samples.items():
                paths = _discover_json_paths(samples)
                if not paths:
                    continue
                lines.append(f"  [{k}]")
                for path, types, sample in paths[:30]:
                    lines.append(f"    {path} ({types}): e.g. {sample}")
                if len(paths) > 30:
                    lines.append(f"    ... ({len(paths) - 30} more keys)")

        if notes_active:
            lines.append("\n=== Active Notes ===")
            for n in notes_active:
                tag = "L0-PIN" if n["pinned"] else "L1"
                lines.append(f"  [{tag}] {n['key']} (turn {n['updated_turn']}, {n['sz']:,} chars)")

        return "\n".join(lines)

    def search(
        self,
        query: str,
        *,
        scope: str = "all",
        kind: str | None = None,
        from_turn: int | None = None,
        to_turn: int | None = None,
        limit: int = DEFAULT_SEARCH_LIMIT,
    ) -> str:
        """Run SQLite FTS5 BM25 search across events, notes, and/or episodes."""
        raw_query = (query or "").strip()
        if not raw_query:
            raise MemoryStoreError("Error: 'query' must be non-empty.")
        if scope not in ("all", "events", "notes", "episodes"):
            raise MemoryStoreError("Error: 'scope' must be one of 'all', 'events', 'notes', 'episodes'.")
        limit = max(1, min(int(limit or DEFAULT_SEARCH_LIMIT), MAX_SEARCH_LIMIT))

        def run_with_query(fts_expr: str) -> list[str]:
            sections: list[str] = []
            if scope in ("all", "notes"):
                rows = self._conn.execute(
                    "SELECT n.key, n.pinned, n.updated_turn, n.deleted_turn, n.source_seqs, "
                    "snippet(notes_fts, 1, '«', '»', '…', 20) AS snip, bm25(notes_fts) AS rank "
                    "FROM notes_fts JOIN notes n ON n.rowid = notes_fts.rowid "
                    "WHERE notes_fts MATCH ? "
                    "ORDER BY (n.deleted_turn IS NOT NULL) ASC, rank ASC LIMIT ?",
                    (fts_expr, limit),
                ).fetchall()
                if rows:
                    block = [f"--- Notes ({len(rows)}) ---"]
                    for r in rows:
                        tag = "REMOVED" if r["deleted_turn"] is not None else ("L0-PIN" if r["pinned"] else "L1")
                        seqs = json.loads(r["source_seqs"] or "[]")
                        ref_s = f" refs={seqs}" if seqs else ""
                        block.append(
                            f"[{tag}] {r['key']} (turn {r['updated_turn']}{ref_s}): {_one_line(r['snip'], 180)}"
                        )
                    sections.append("\n".join(block))

            if scope in ("all", "episodes"):
                ep_where = ["episodes_fts MATCH ?"]
                ep_params: list[Any] = [fts_expr]
                if from_turn is not None:
                    ep_where.append("ep.end_turn >= ?")
                    ep_params.append(int(from_turn))
                if to_turn is not None:
                    ep_where.append("ep.start_turn <= ?")
                    ep_params.append(int(to_turn))
                ep_params.append(limit)
                rows = self._conn.execute(
                    "SELECT ep.episode_id, ep.start_turn, ep.end_turn, ep.start_seq, ep.end_seq, ep.title, "
                    "snippet(episodes_fts, 1, '«', '»', '…', 24) AS snip, bm25(episodes_fts) AS rank "
                    "FROM episodes_fts JOIN episodes ep ON ep.episode_id = episodes_fts.rowid "
                    f"WHERE {' AND '.join(ep_where)} ORDER BY rank ASC LIMIT ?",
                    ep_params,
                ).fetchall()
                if rows:
                    block = [f"--- Episodes ({len(rows)}) ---"]
                    for r in rows:
                        block.append(
                            f"episode #{r['episode_id']} (turns {r['start_turn']}-{r['end_turn']}, "
                            f"seqs {r['start_seq']}-{r['end_seq']}) {r['title']}: {_one_line(r['snip'], 180)}"
                        )
                    sections.append("\n".join(block))

            if scope in ("all", "events"):
                ev_where = ["events_fts MATCH ?"]
                ev_params: list[Any] = [fts_expr]
                if kind:
                    ev_where.append("e.kind = ?")
                    ev_params.append(kind)
                if from_turn is not None:
                    ev_where.append("e.turn >= ?")
                    ev_params.append(int(from_turn))
                if to_turn is not None:
                    ev_where.append("e.turn <= ?")
                    ev_params.append(int(to_turn))
                ev_params.append(limit)
                rows = self._conn.execute(
                    "SELECT e.seq, e.turn, e.kind, e.name, e.ok, "
                    "COALESCE(NULLIF(snippet(events_fts, 2, '«', '»', '…', 20), ''), "
                    "snippet(events_fts, 3, '«', '»', '…', 20)) AS snip, "
                    "bm25(events_fts) AS rank "
                    "FROM events_fts JOIN events e ON e.seq = events_fts.rowid "
                    f"WHERE {' AND '.join(ev_where)} ORDER BY rank ASC LIMIT ?",
                    ev_params,
                ).fetchall()
                if rows:
                    block = [f"--- Events ({len(rows)}) ---"]
                    for r in rows:
                        label = f"{r['kind']}/{r['name']}" if r["name"] else r["kind"]
                        status = "" if r["ok"] is None else (" ✓" if r["ok"] else " ✗")
                        block.append(f"seq={r['seq']} turn={r['turn']} [{label}{status}]: {_one_line(r['snip'], 180)}")
                    sections.append("\n".join(block))
            return sections

        used_fallback = False
        with self._lock:
            try:
                sections = run_with_query(raw_query)
            except sqlite3.OperationalError:
                safe = _fallback_fts_query(raw_query)
                if not safe:
                    raise MemoryStoreError(f"Error: invalid search query {raw_query!r}.") from None
                used_fallback = True
                try:
                    sections = run_with_query(safe)
                except sqlite3.OperationalError as e:
                    raise MemoryStoreError(f"Error: search failed ({e}).") from None

        if not sections:
            note = " (parsed as literal tokens)" if used_fallback else ""
            return f"No matches for {raw_query!r}{note}."
        prefix = "(Query contained FTS5 syntax chars; matched as literal tokens.)\n" if used_fallback else ""
        result = prefix + "\n\n".join(sections)
        if len(result) > MAX_RESULT_CHARS:
            result = result[:MAX_RESULT_CHARS] + "\n… (truncated; narrow with kind/from_turn/to_turn/limit)"
        return result

    def query(self, sql: str, *, limit: int = DEFAULT_QUERY_LIMIT) -> str:
        """Execute a read-only SQL query against the memory store with authorizer, timeout, and output caps."""
        stmt = (sql or "").strip()
        if not stmt:
            raise MemoryStoreError("Error: 'sql' must be non-empty.")
        limit = max(1, min(int(limit or DEFAULT_QUERY_LIMIT), MAX_QUERY_LIMIT))
        deadline = time.monotonic() + QUERY_TIMEOUT_SECONDS

        def check_timeout() -> int:
            return 1 if time.monotonic() > deadline else 0

        if self.db_path == ":memory:":
            return self._query_in_memory(stmt, limit, check_timeout)

        uri = f"file:{quote(self.db_path, safe='/')}?mode=ro"
        ro_conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        try:
            ro_conn.execute("PRAGMA query_only = ON;")
            ro_conn.set_authorizer(_readonly_authorizer)
            ro_conn.set_progress_handler(check_timeout, 10_000)
            return self._execute_readonly(ro_conn, stmt, limit)
        finally:
            ro_conn.close()

    def _query_in_memory(self, stmt: str, limit: int, check_timeout) -> str:
        with self._lock:
            self._conn.execute("PRAGMA query_only = ON;")
            self._conn.set_authorizer(_readonly_authorizer)
            self._conn.set_progress_handler(check_timeout, 10_000)
            try:
                return self._execute_readonly(self._conn, stmt, limit)
            finally:
                self._conn.set_progress_handler(None, 0)
                self._conn.set_authorizer(None)
                self._conn.execute("PRAGMA query_only = OFF;")

    @staticmethod
    def _execute_readonly(conn: sqlite3.Connection, stmt: str, limit: int) -> str:
        try:
            cur = conn.execute(stmt)
        except sqlite3.DatabaseError as e:
            msg = str(e)
            if "interrupted" in msg.lower():
                raise MemoryStoreError(
                    f"Error: query timed out after {QUERY_TIMEOUT_SECONDS:.0f}s; add WHERE filters or LIMIT."
                ) from None
            if "not authorized" in msg.lower() or "readonly" in msg.lower():
                raise MemoryStoreError(
                    f"Error: read-only SQL only ({msg}). Use note_set/note_remove to write notes."
                ) from None
            raise MemoryStoreError(f"Error: SQL failed ({msg}).") from None

        if cur.description is None:
            return "(query returned no rows)"

        columns = [desc[0] for desc in cur.description]
        try:
            rows = cur.fetchmany(limit + 1)
        except sqlite3.OperationalError as e:
            if "interrupted" in str(e).lower():
                raise MemoryStoreError(
                    f"Error: query timed out after {QUERY_TIMEOUT_SECONDS:.0f}s; add WHERE filters or LIMIT."
                ) from None
            raise MemoryStoreError(f"Error: SQL failed ({e}).") from None

        more = len(rows) > limit
        rows = rows[:limit]
        if not rows:
            return f"0 rows (columns: {', '.join(columns)})"

        lines = [" | ".join(columns), "-" * min(120, max(12, sum(len(c) for c in columns) + 3 * len(columns)))]
        total_chars = sum(len(ln) + 1 for ln in lines)
        shown = 0
        char_truncated = False
        for row in rows:
            rendered = " | ".join(_format_cell(val) for val in row)
            if total_chars + len(rendered) + 1 > MAX_RESULT_CHARS and shown > 0:
                char_truncated = True
                break
            lines.append(rendered)
            total_chars += len(rendered) + 1
            shown += 1

        footer = f"\n({shown} row{'s' if shown != 1 else ''} shown"
        if char_truncated:
            footer += "; output truncated at 20,000 chars — select fewer columns or narrower rows"
        elif more:
            footer += f"; more rows exist beyond limit={limit} — refine WHERE/LIMIT/OFFSET"
        footer += ")"
        return "\n".join(lines) + footer

    # ----- helper for optional domain tools (e.g. stitched_map) ---------------------------------------------------

    def iter_events(
        self,
        *,
        kinds: tuple[str, ...] | None = None,
        from_turn: int | None = None,
        to_turn: int | None = None,
    ) -> list[dict[str, Any]]:
        """Read-only typed scan of L2 events for optional harness/environment consumers."""
        where: list[str] = []
        params: list[Any] = []
        if kinds:
            placeholders = ",".join("?" for _ in kinds)
            where.append(f"kind IN ({placeholders})")
            params.extend(kinds)
        if from_turn is not None:
            where.append("turn >= ?")
            params.append(int(from_turn))
        if to_turn is not None:
            where.append("turn <= ?")
            params.append(int(to_turn))
        clause = f" WHERE {' AND '.join(where)}" if where else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT seq, turn, ts, kind, name, text, payload_json, ok FROM events{clause} ORDER BY seq ASC",
                params,
            ).fetchall()
        return [dict(r) for r in rows]
