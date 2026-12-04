"""The `subagent` tool: ask a read-only helper (a fresh model session) to analyze something for the main agent."""

from pokemon_agent.tools.base import Tool, ToolError


class SubagentTool(Tool):
    name = "subagent"
    description = (
        "Ask a read-only helper to forage through the memory database for you; its answer comes back as this tool's "
        "result within your turn. The helper is the same kind of model as you but starts fresh: it gets your task, "
        "the current screenshot and game state, and your L0 pinned notes. It can inspect the database schema, run "
        "FTS5 searches and read-only SQL queries over `events`, `notes`, `episodes`, and `assets`, and view past "
        "screenshots, but it can't play or modify notes. It uses no game turns and keeps intermediate search output "
        "out of your context. Use it whenever you want multi-hop analysis, a fresh sanity check on your beliefs, or "
        "a grounded audit of past turns. Write the task as an open question or goal."
    )
    parameters = {
        "type": "object",
        "properties": {
            "task": {
                "type": "string",
                "description": "The question or goal for the helper.",
            },
        },
        "required": ["task"],
        "additionalProperties": False,
    }

    def execute(self, tool_input: dict) -> str:
        # Agents that support helpers (CopilotAgent) run this tool themselves, since the helper is a model session.
        return ToolError("Error: no helper is available for this agent.")
