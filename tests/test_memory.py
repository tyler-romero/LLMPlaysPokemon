import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from PIL import Image

from pokemon_agent.agents.prompts import helper_system_prompt, system_prompt
from pokemon_agent.memory.store import MemoryStore, MemoryStoreError
from pokemon_agent.observer.hub import ObserverHub
from pokemon_agent.tools.base import ToolError, ToolOutput
from pokemon_agent.tools.factory import DEFAULT_TOOL_NAMES, HELPER_TOOL_NAMES, ToolFactory


def _sample_png_bytes() -> bytes:
    img = Image.new("RGB", (16, 16), color=(20, 120, 220))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestMemoryStore(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "memory.db"
        self.store = MemoryStore(self.db_path, l0_max_chars=120)

    def tearDown(self):
        self.store.close()
        self._tmp.cleanup()

    def test_l2_events_assets_and_auto_describe(self):
        self.store.turn = 1
        seq1 = self.store.append_event(
            "observation",
            name="state",
            text="pallet town start",
            payload={"state": {"location": "PALLET_TOWN", "map_coordinates": [5, 6]}, "text_map": None},
        )
        asset_id = self.store.add_asset(
            _sample_png_bytes(),
            mime_type="image/png",
            event_seq=seq1,
            meta={"role": "observation"},
        )
        self.store.turn = 2
        self.store.append_event(
            "tool",
            name="press_buttons",
            text="up: moved to (5, 5).",
            payload={"args": {"buttons": ["up"]}},
            ok=True,
        )

        desc = self.store.describe()
        self.assertIn("events:   2 rows", desc)
        self.assertIn("assets:   1 rows", desc)
        self.assertIn("$.state.location", desc)
        self.assertIn("$.args.buttons", desc)

        fetched_by_id = self.store.get_asset(asset_id=asset_id)
        fetched_by_seq = self.store.get_asset(event_seq=seq1)
        self.assertIsNotNone(fetched_by_id)
        self.assertEqual(fetched_by_id.asset_id, fetched_by_seq.asset_id)
        self.assertEqual(fetched_by_id.event_seq, seq1)

        # Ensure BLOB columns never dump raw binary in SQL query results.
        q_assets = self.store.query("SELECT asset_id, data FROM assets")
        self.assertIn("<blob ", q_assets)

    def test_fts_search_and_fallback(self):
        self.store.turn = 1
        self.store.append_event("observation", text="Professor Oak gave a Pokedex in Pallet Town")
        self.store.turn = 2
        self.store.append_event("tool", name="press_buttons", text="right: moved to (12, 4).", ok=True)
        self.store.note_set("plan/oak", "Deliver parcel back to Professor Oak", pinned=False, source_seqs=[1])

        res = self.store.search("Professor Oak")
        self.assertIn("--- Notes (1) ---", res)
        self.assertIn("--- Events (1) ---", res)
        self.assertIn("plan/oak", res)

        # Syntax characters like parentheses/colons should automatically fall back to literal token matching.
        res_punct = self.store.search("(12, 4): moved")
        self.assertIn("literal tokens", res_punct)
        self.assertIn("seq=2", res_punct)

        # Filters work.
        res_filtered = self.store.search("Oak", scope="events", from_turn=2)
        self.assertIn("No matches", res_filtered)

    def test_readonly_sql_joins_notes_and_events_and_blocks_writes(self):
        self.store.turn = 1
        seq1 = self.store.append_event(
            "observation", payload={"state": {"location": "ROUTE_1", "hp": 20}}
        )
        self.store.note_set("hyp/route1", "Grass has Pidgey", pinned=True, source_seqs=[seq1])
        self.store.turn = 5
        self.store.append_event(
            "observation", payload={"state": {"location": "VIRIDIAN_CITY", "hp": 18}}
        )

        # Join notes with subsequent events on file-backed DB.
        joined = self.store.query(
            "SELECT n.key, e.turn, json_extract(e.payload_json, '$.state.location') AS loc "
            "FROM notes n JOIN events e ON e.turn > n.updated_turn "
            "WHERE n.deleted_turn IS NULL AND e.kind = 'observation'"
        )
        self.assertIn("hyp/route1", joined)
        self.assertIn("VIRIDIAN_CITY", joined)

        # Also verify in-memory store supports read-only queries and blocks writes.
        mem = MemoryStore(":memory:")
        try:
            mem.turn = 1
            mem.append_event("observation", text="hello world")
            self.assertIn("hello world", mem.query("SELECT text FROM events"))
            for bad_sql in (
                "INSERT INTO notes(key, content, created_turn, updated_turn, updated_ts) VALUES ('x','y',1,1,0)",
                "DELETE FROM events",
                "DROP TABLE events",
                "PRAGMA journal_mode=DELETE",
            ):
                with self.assertRaises(MemoryStoreError):
                    self.store.query(bad_sql)
                with self.assertRaises(MemoryStoreError):
                    mem.query(bad_sql)
        finally:
            mem.close()

    def test_l0_pinning_budget_soft_delete_and_fts_sync(self):
        self.store.turn = 3
        self.store.note_set("goal", "Beat Brock", pinned=True, source_seqs=[1, 2])
        l0 = self.store.render_l0()
        self.assertIn("[goal] (turn 3, refs: 1,2)", l0)
        self.assertIn("Beat Brock", l0)

        # Updating without passing `pinned` or `source_seqs` preserves both.
        self.store.turn = 4
        self.store.note_set("goal", "Beat Brock with Bulbasaur")
        l0 = self.store.render_l0()
        self.assertIn("[goal] (turn 4, refs: 1,2)", l0)
        self.assertIn("Bulbasaur", l0)
        # FTS index reflects updated text and no longer matches removed word.
        self.assertIn("goal", self.store.search("Bulbasaur", scope="notes"))

        # Exceeding L0 char cap raises clear error listing existing pinned keys.
        with self.assertRaises(MemoryStoreError) as ctx:
            self.store.note_set("huge", "x" * 110, pinned=True)
        self.assertIn("L0 pinned budget", str(ctx.exception))
        self.assertIn("goal", str(ctx.exception))

        # Saving unpinned succeeds (L1).
        self.store.note_set("huge", "x" * 110, pinned=False)
        self.assertNotIn("[huge]", self.store.render_l0())

        # Soft-delete unpins and keeps row queryable in SQL.
        self.store.turn = 6
        self.store.note_remove("goal")
        self.assertNotIn("[goal]", self.store.render_l0())
        audit = self.store.query("SELECT key, deleted_turn FROM notes WHERE deleted_turn IS NOT NULL")
        self.assertIn("goal | 6", audit)

        # Reviving a soft-deleted note works cleanly.
        self.store.turn = 7
        self.store.note_set("goal", "Beat Misty", pinned=True)
        self.assertIn("Beat Misty", self.store.render_l0())

    def test_episodes_titles_dedup_and_checkpoint_snapshot_restore(self):
        self.store.turn = 1
        seq1 = self.store.append_event("observation", text="Entered Viridian Forest")
        self.assertIn(f"latest seq={seq1}", self.store.render_l0())

        self.store.turn = 10
        seq2 = self.store.append_event("observation", text="Reached Pewter City")
        self.store.append_event("tool", name="press_buttons", text="up", ok=True)
        l0 = self.store.render_l0()
        self.assertIn(f"observation seq={seq2}", l0)

        # XML wrapper lines like <overview> are skipped when extracting default episode titles.
        ep1 = self.store.record_episode("<overview>\nCleared Viridian Forest and reached Pewter City.\n</overview>")
        self.assertEqual(ep1, 1)
        ep1_title = self.store.query("SELECT title FROM episodes WHERE episode_id = 1")
        self.assertIn("Cleared Viridian Forest", ep1_title)
        self.assertNotIn("<overview>", ep1_title)

        # A back-to-back compaction with only a compaction event since ep1 updates ep1 in place (no duplicate).
        self.store.append_event("compaction", text="first compaction", ok=True)
        ep1_again = self.store.record_episode("<overview>\nUpdated Viridian Forest summary with Pewter Gym prep.\n</overview>")
        self.assertEqual(ep1_again, 1)
        self.assertIn("\n1\n", self.store.query("SELECT COUNT(*) FROM episodes"))
        self.assertIn("episode #1", self.store.search("Pewter Gym prep", scope="episodes"))

        self.store.turn = 15
        self.store.append_event("observation", text="Defeated Brock")
        ep2 = self.store.record_episode("Defeated Brock and earned Boulder Badge.")
        self.assertEqual(ep2, 2)

        ep_rows = self.store.query("SELECT episode_id, start_turn, end_turn FROM episodes ORDER BY episode_id")
        self.assertIn("1 | 1 | 10", ep_rows)
        self.assertIn("2 | 11 | 15", ep_rows)
        self.assertIn("episode #2", self.store.search("Boulder Badge", scope="episodes"))

        # Snapshot and restore into a new DB path.
        snap = Path(self._tmp.name) / "snap" / "memory.db"
        self.store.snapshot_to(snap)

        restored_path = Path(self._tmp.name) / "restored" / "memory.db"
        MemoryStore.restore_from(snap, restored_path)
        restored = MemoryStore(restored_path)
        try:
            self.assertIn("«Boulder»", restored.search("Boulder", scope="episodes"))
            self.assertIn("«Pewter»", restored.search("Pewter", scope="events"))
        finally:
            restored.close()


class TestToolsAndIntegration(unittest.TestCase):
    def test_default_tools_exclude_stitched_map_and_memory_tools_work(self):
        self.assertNotIn("stitched_map", DEFAULT_TOOL_NAMES)
        self.assertNotIn("stitched_map", HELPER_TOOL_NAMES)
        self.assertIn("memory_query", DEFAULT_TOOL_NAMES)
        self.assertIn("note_set", DEFAULT_TOOL_NAMES)

        emulator = MagicMock()
        store = MemoryStore(":memory:")
        try:
            factory = ToolFactory(emulator, DEFAULT_TOOL_NAMES, memory=store)
            store.turn = 1
            seq = store.append_event("observation", text="Viridian Mart", payload={"state": {"location": "MART"}})
            asset_id = store.add_asset(_sample_png_bytes(), event_seq=seq)

            self.assertIn("Created note", factory.execute_tool("note_set", {"key": "k1", "content": "buy pokeballs", "pinned": True, "source_seqs": [seq]}))
            self.assertIn("MART", factory.execute_tool("memory_describe", {}))
            self.assertIn("pokeballs", factory.execute_tool("memory_search", {"query": "pokeballs"}))
            self.assertIn("MART", factory.execute_tool("memory_query", {"sql": "SELECT json_extract(payload_json, '$.state.location') FROM events"}))

            img_out = factory.execute_tool("memory_view_asset", {"asset_id": asset_id})
            self.assertIsInstance(img_out, ToolOutput)
            self.assertEqual(len(img_out.images), 1)

            bad = factory.execute_tool("memory_query", {"sql": "DELETE FROM events"})
            self.assertIsInstance(bad, ToolError)

            self.assertIn("Removed note", factory.execute_tool("note_remove", {"key": "k1"}))
        finally:
            store.close()

    def test_optional_stitched_map_tool_reads_sqlite_events(self):
        emulator = MagicMock()
        emulator.get_state_from_memory.return_value = ({}, "PALLET_TOWN", (2, 2))
        store = MemoryStore(":memory:")
        try:
            store.turn = 1
            text_map = "y\\x   1   2   3\n  1   #   .   #\n  2   .   @   W\n  3   .   .   .\nLegend: . walkable"
            store.append_event(
                "observation",
                name="state",
                text=text_map,
                payload={"state": {"location": "PALLET_TOWN", "map_coordinates": [2, 2]}, "text_map": text_map},
            )
            store.append_event(
                "tool",
                name="press_buttons",
                text="Each press: right: you left PALLET_TOWN and are now in LAB at (4, 11).",
                payload={"args": {"buttons": ["right"]}},
                ok=True,
            )
            factory = ToolFactory(emulator, [*DEFAULT_TOOL_NAMES, "stitched_map"], memory=store)
            rendered = factory.execute_tool("stitched_map", {})
            self.assertIn("PALLET_TOWN", rendered)
            self.assertIn("LAB (4, 11)", rendered)
        finally:
            store.close()

    def test_prompts_and_observer_hub_integration(self):
        p_default = system_prompt("gpt-6", agent="copilot", stitched_map=False)
        self.assertNotIn("stitched_map", p_default)
        self.assertIn("memory_query", p_default)
        self.assertIn("note_set", p_default)

        p_with_map = system_prompt("gpt-6", agent="copilot", stitched_map=True)
        self.assertIn("stitched_map", p_with_map)

        p_simple = system_prompt("gpt-6", agent="simple", stitched_map=False)
        self.assertNotIn("<subagent>", p_simple)
        self.assertIn("memory_query", p_simple)

        h_default = helper_system_prompt("gpt-6", 50, stitched_map=False)
        self.assertNotIn("stitched_map", h_default)
        self.assertIn("stitched_map", helper_system_prompt("gpt-6", 50, stitched_map=True))

        # ObserverHub + ObserverServer serve notes and stats cleanly, and return 503 if the store is closed.
        from urllib.error import HTTPError
        from urllib.request import urlopen

        from pokemon_agent.observer.server import ObserverServer

        store = MemoryStore(":memory:")
        hub = ObserverHub()
        server = ObserverServer(hub, store, port=0).start()
        try:
            store.turn = 2
            store.note_set("active", "Explore Route 1", pinned=True)
            hub.publish("memory", **store.observer_snapshot())
            sub, snap = hub.subscribe()
            hub.unsubscribe(sub)
            self.assertEqual(len(snap["memoryNotes"]), 1)
            self.assertEqual(snap["memoryNotes"][0]["key"], "active")
            self.assertTrue(snap["memoryNotes"][0]["pinned"])
            with urlopen(f"{server.url}memory?key=active", timeout=3) as resp:
                body = resp.read().decode()
            self.assertIn("L0 PINNED", body)
            self.assertIn("Explore Route 1", body)

            store.close()
            with self.assertRaises(HTTPError) as ctx:
                urlopen(f"{server.url}memory?key=active", timeout=3)
            self.assertEqual(ctx.exception.code, 503)
        finally:
            server.stop()


if __name__ == "__main__":
    unittest.main()
