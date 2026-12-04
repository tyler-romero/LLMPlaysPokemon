"""The `trigger_compaction` tool: the model asks for its conversation to be condensed now (run by CopilotAgent)."""

from pokemon_agent.tools.base import Tool, ToolError


class TriggerCompactionTool(Tool):
    name = "trigger_compaction"
    description = (
        "Rotate to a fresh conversation window when this turn ends instead of waiting for the automatic threshold. "
        "Before resetting, a concise non-cumulative chapter summary of this segment is archived in the L1 `episodes` "
        "table (NOT injected into the fresh window). Your fresh window starts clean with only your L0 pinned notes, "
        "the L1 index scent, and the live observation—while lossless L2 `events` and `assets` remain fully queryable "
        "via `memory_search`, `memory_query`, and `memory_view_asset`. Update your L0 pinned notes first with "
        "anything you want immediately in view next turn. It doesn't end your turn."
    )
    parameters = {
        "type": "object",
        "properties": {
            "custom_instructions": {
                "type": "string",
                "description": "Optional focus for the L1 episode summary archived before rotating, e.g. "
                "'highlight the routes tested and which doors remain unexplored'.",
            },
        },
        "additionalProperties": False,
    }

    def __init__(self, emulator):
        super().__init__(emulator)
        # Set by the agent: called with the custom instructions (or None) to schedule a compaction after the turn.
        self.on_request = None

    def execute(self, tool_input: dict) -> str:
        if self.on_request is None:
            return ToolError("Error: compaction isn't available for this agent.")
        instructions = (tool_input.get("custom_instructions") or "").strip() or None
        self.on_request(instructions)
        focus = " following your instructions" if instructions else ""
        return f"Context rotation scheduled: this segment will be archived to L1 episodes{focus} and a fresh window will start when this turn ends."
