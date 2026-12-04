"""Optional Pokemon-specific environment tool: stitch per-turn text maps from recorded observations.

This tool is disabled by default (enable with `--stitched-map`) so the core memory architecture remains completely
domain-agnostic.
"""

import logging

from pokemon_agent.game.emulator import Emulator
from pokemon_agent.history_map import stitch_from_events
from pokemon_agent.memory.store import MemoryStore
from pokemon_agent.tools.base import Tool, ToolError

logger = logging.getLogger(__name__)


class StitchedMapTool(Tool):
    name = "stitched_map"
    description = (
        "Stitch together one map of a location from every text map you have seen there and every cell you stood on, "
        "plus the exits you used and W cells seen but never used. Cells never on screen (or too dark) appear as `?`. "
        "Defaults to your current location."
    )
    parameters = {
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": "Map name to stitch (defaults to your current location).",
            },
            "x_range": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Optional [min_x, max_x] crop.",
            },
            "y_range": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Optional [min_y, max_y] crop.",
            },
            "from_turn": {
                "type": "integer",
                "description": "Optional inclusive first turn to include.",
            },
            "to_turn": {
                "type": "integer",
                "description": "Optional inclusive last turn to include.",
            },
        },
        "additionalProperties": False,
    }

    def __init__(self, emulator: Emulator, memory: MemoryStore | None = None):
        super().__init__(emulator)
        self.store = memory or MemoryStore()

    def execute(self, tool_input: dict) -> str:
        location = (tool_input.get("location") or "").strip()
        if not location:
            _, current_loc, _ = self.emulator.get_state_from_memory()
            location = current_loc or ""
        if not location:
            return ToolError("Error: couldn't determine current location; pass 'location' explicitly.")

        x_range = self._parse_range(tool_input.get("x_range"), "x_range")
        if isinstance(x_range, ToolError):
            return x_range
        y_range = self._parse_range(tool_input.get("y_range"), "y_range")
        if isinstance(y_range, ToolError):
            return y_range

        from_turn = tool_input.get("from_turn")
        to_turn = tool_input.get("to_turn")
        events = self.store.iter_events(kinds=("observation", "tool"), from_turn=None, to_turn=to_turn)
        seen = stitch_from_events(events, location, to_turn=to_turn, from_turn=from_turn)
        return seen.render(x_range=x_range, y_range=y_range, as_of=to_turn)

    @staticmethod
    def _parse_range(value, name: str) -> tuple[int, int] | ToolError | None:
        if value is None:
            return None
        if (
            not isinstance(value, list)
            or len(value) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) for v in value)
            or value[0] > value[1]
        ):
            return ToolError(f"Error: '{name}' must be [min, max] with min <= max.")
        return (value[0], value[1])
