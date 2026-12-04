import base64
import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path

from pokemon_agent.game.emulator import Emulator
from pokemon_agent.game.observation import GameObservation, get_screenshot_base64
from pokemon_agent.memory.store import DEFAULT_DB_NAME, MemoryStore
from pokemon_agent.observer.hub import ObserverHub
from pokemon_agent.runs import RunStore
from pokemon_agent.tools.base import ToolError, ToolOutput
from pokemon_agent.tools.factory import DEFAULT_TOOL_NAMES, ToolFactory
from pokemon_agent.tools.memory_tools import MEMORY_WRITE_TOOL_NAMES

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """Model-independent agent plumbing: emulator lifecycle, tools, observations, L0/L1/L2 memory, and saving.

    Subclasses implement `run` and choose their tools with `tool_names` (None selects DEFAULT_TOOL_NAMES).
    """

    tool_names: list[str] | None = None

    def __init__(
        self,
        rom_path,
        headless=True,
        sound=False,
        save_every=100,
        load_state=None,
        observer: ObserverHub | None = None,
        run: RunStore | None = None,
        resume: bool = False,
        text_map: bool = True,
        stitched_map: bool = False,
    ):
        """Initialize the emulator, SQLite memory store, and tools.

        Args:
            rom_path: Path to the ROM file
            headless: Whether to run without display
            sound: Whether to enable sound
            save_every: Number of steps between save_state() calls
            load_state: Path to a saved state file to load; its memory DB snapshot is restored if one exists
            observer: Hub that streams the run to the observer page, if enabled
            run: Run folder for durable checkpoints (game, memory.db, conversation); None saves to saved_games/
            resume: Restore the run's latest checkpoint instead of starting fresh
            text_map: Include the text-based map of the screen in each step's game state
            stitched_map: Enable the optional Pokemon-specific `stitched_map` tool (disabled by default)
        """
        self.observer = observer
        self.run_store = run
        self.text_map = text_map
        self.stitched_map = stitched_map
        self._tool_calls = 0
        self.steps_completed = 0
        self.resume_checkpoint: Path | None = None
        # Who is acting, added to observer events: None for the main agent, "helper" while a subagent helper works.
        self.actor: str | None = None
        self.emulator = Emulator(rom_path, headless, sound=sound)
        self.emulator.initialize()

        self.running = True
        self.save_every = save_every
        db_path = run.memory_db if run else Path(DEFAULT_DB_NAME)

        if resume:
            if not run or not (checkpoint := run.latest_checkpoint()):
                raise RuntimeError(f"Nothing to resume: {run.root if run else 'no run'} has no complete checkpoint")
            info = json.loads((checkpoint / "checkpoint.json").read_text())
            self.emulator.load_state(checkpoint / "game.state", validate=False)
            self._restore_memory_db(checkpoint / "memory.db", db_path)
            self.steps_completed = info["step"]
            self._tool_calls = info.get("tool_calls", 0)
            self.resume_checkpoint = checkpoint
            logger.info(f"Resumed {run.run_id} from step {self.steps_completed} ({checkpoint})")
        elif load_state:
            logger.warning(f"Loading saved state from {load_state}")
            try:
                self.emulator.load_state(load_state)
                logger.info(f"Successfully loaded state from {load_state}")
            except Exception as e:
                logger.error(f"Failed to load state from {load_state}: {e}")
                raise RuntimeError(f"Could not load saved state: {e}")

        if not resume:
            self._start_memory(load_state, db_path)
        self.memory = MemoryStore(db_path)
        self.memory.turn = self.steps_completed + 1

        effective_tools = list(DEFAULT_TOOL_NAMES if self.tool_names is None else self.tool_names)
        if self.stitched_map and "stitched_map" not in effective_tools:
            effective_tools.append("stitched_map")
        self.tool_factory = ToolFactory(self.emulator, effective_tools, memory=self.memory)
        for tool in self.tool_factory.tools.values():
            tool.emit = self.emit

        if observer:
            self.emulator.frame_listener = observer.on_frame

    def emit(self, kind: str, **data):
        """Publish an event to the observer page, if one is attached."""
        if self.observer:
            if self.actor:
                data.setdefault("actor", self.actor)
            self.observer.publish(kind, **data)

    def run_tool(self, name: str, tool_input: dict, factory: ToolFactory | None = None) -> str | ToolOutput:
        """Execute a tool (from the agent's own tools unless `factory` is given), reporting to observer and L2 log."""
        self._tool_calls += 1
        call_id = self._tool_calls
        shown = tool_input
        if isinstance(narration := tool_input.get("narration"), str):
            if narration.strip():
                self.emit("thought", text=narration.strip(), narration=True, step=self.steps_completed + 1)
            shown = {key: value for key, value in tool_input.items() if key != "narration"}
        self.emit("tool", id=call_id, name=name, args=shown)
        try:
            result = (factory or self.tool_factory).execute_tool(name, tool_input)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            self.emit("tool_result", id=call_id, result=err, ok=False)
            if self.actor is None:
                self.memory.append_event(
                    "tool",
                    name=name,
                    text=err,
                    payload={"call_id": call_id, "args": shown},
                    ok=False,
                )
            raise
        text = result.text if isinstance(result, ToolOutput) else result
        ok = not isinstance(result, ToolError)
        images = {"images": result.images} if isinstance(result, ToolOutput) and result.images else {}
        self.emit("tool_result", id=call_id, result=text, ok=ok, **images)
        if self.actor is None:
            seq = self.memory.append_event(
                "tool",
                name=name,
                text=str(text),
                payload={"call_id": call_id, "args": shown},
                ok=ok,
            )
            if isinstance(result, ToolOutput) and result.images:
                for idx, img_b64 in enumerate(result.images):
                    self.memory.add_asset(
                        base64.standard_b64decode(img_b64),
                        mime_type="image/png",
                        event_seq=seq,
                        meta={"role": "tool_output", "tool": name, "index": idx},
                    )
        if name in MEMORY_WRITE_TOOL_NAMES:
            self.publish_memory()
        return result

    def report_not_run(self, name: str, args, reason: str):
        """Show the observer (and log in L2) a tool call the agent refused to run."""
        self._tool_calls += 1
        call_id = self._tool_calls
        self.emit("tool", id=call_id, name=name, args=args or {})
        self.emit("tool_result", id=call_id, result=reason, ok=False)
        if self.actor is None:
            self.memory.append_event(
                "tool",
                name=name,
                text=reason,
                payload={"call_id": call_id, "args": args or {}, "not_run": True},
                ok=False,
            )
        logger.info(f"[Tool] Not run {name}: {reason}")

    @staticmethod
    def _restore_memory_db(snapshot: Path, db_path: Path):
        if snapshot.is_file():
            MemoryStore.restore_from(snapshot, db_path)
            logger.info(f"Restored memory database from {snapshot}")
        else:
            logger.warning(f"No memory.db snapshot at {snapshot}; starting with empty memory database")
            BaseAgent._clear_db_files(db_path)

    @staticmethod
    def _clear_db_files(db_path: Path):
        for target in (db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm")):
            if target.exists():
                target.unlink()

    @staticmethod
    def _start_memory(load_state: str | None, db_path: Path):
        snapshot = None
        if load_state:
            candidates = [Path(load_state).parent / "memory.db", Path(f"{load_state}.memory.db")]
            snapshot = next((c for c in candidates if c.is_file()), None)
            if not snapshot:
                logger.warning(f"No memory.db snapshot for {load_state}; starting with empty memory database")
        if snapshot:
            MemoryStore.restore_from(snapshot, db_path)
            logger.info(f"Restored memory database from {snapshot}")
        else:
            BaseAgent._clear_db_files(db_path)

    def save_state(self):
        """Checkpoint the run (game, memory.db, conversation, counters), or save to saved_games/ without a run."""
        if not self.run_store:
            for state_path in self.emulator.save_state():
                self.memory.snapshot_to(f"{state_path}.memory.db")
            return

        def write(directory: Path) -> dict:
            self.emulator.save_state_to(directory / "game.state")
            self.memory.snapshot_to(directory / "memory.db")
            (directory / "agent").mkdir()
            self.write_agent_state(directory / "agent")
            return {
                "tool_calls": self._tool_calls,
                "observer_seq": self.observer.seq if self.observer else None,
            }

        self.run_store.checkpoint(self.steps_completed, write)
        self.emit("checkpoint", step=self.steps_completed)

    def save_state_after_failure(self):
        """Best-effort checkpoint after a crash, so a durable run can resume from the last completed step.

        A clean checkpoint already taken at that step is kept rather than replaced by a mid-step one.
        """
        if self.run_store and (self.run_store.checkpoints / f"{self.steps_completed:06d}").is_dir():
            logger.info(f"Keeping the existing checkpoint for step {self.steps_completed}")
            return
        try:
            self.save_state()
        except Exception:
            logger.error("Could not save a checkpoint after the failure", exc_info=True)

    def write_agent_state(self, directory: Path):
        """Write the agent's conversation state into a checkpoint; subclasses override."""

    def restore_agent_state(self, directory: Path):
        """Restore the agent's conversation state from a checkpoint; subclasses override."""

    def publish_memory(self):
        """Show the observer the current L0/L1 notes and memory store stats."""
        snapshot = self.memory.observer_snapshot()
        self.emit("memory", **snapshot)

    @staticmethod
    def game_state_sections(observation: GameObservation, l0_memory: str | None = None) -> list[str]:
        """Text describing L0 working memory and the current observation, shared by every agent's step message."""
        sections = []
        if l0_memory is not None:
            sections.append(f"\n{l0_memory}")
        if observation.memory_info:
            sections.append(f"\nGame state information from memory:\n{json.dumps(observation.memory_info, indent=2)}")
        if observation.collision_map:
            sections.append(f"\nText-based map:\n{observation.collision_map}")
        return sections

    @abstractmethod
    def run(self, num_steps=1) -> int:
        """Run the agent for up to num_steps steps and return the number of steps completed."""

    def observe(self) -> GameObservation:
        """Get the annotated screenshot and game state after an action, and append the observation to L2."""
        self.memory.turn = self.steps_completed + 1
        self.emulator.wait_for_screen_wipe()
        collision_map = self.emulator.get_collision_map() if self.text_map else None
        screenshot = self.emulator.get_screenshot()
        screenshot_b64 = get_screenshot_base64(self.emulator, screenshot)
        memory_info, location, coords = self.emulator.get_state_from_memory()
        self.emit("state", state=memory_info)

        seq = self.memory.append_event(
            "observation",
            name="state",
            text=collision_map or "",
            payload={"state": memory_info, "text_map": collision_map},
        )
        self.memory.add_asset(
            base64.standard_b64decode(screenshot_b64),
            mime_type="image/png",
            event_seq=seq,
            meta={"role": "observation", "location": location, "coords": list(coords) if coords else None},
        )
        self.publish_memory()

        logger.info("[Memory State after action]")
        logger.info(memory_info)
        if collision_map:
            logger.info(f"[Collision Map after action]\n{collision_map}")
        return GameObservation(screenshot_b64=screenshot_b64, memory_info=memory_info, collision_map=collision_map)

    def _on_step_complete(self, steps_completed: int, num_steps: int):
        """Log progress and periodically save emulator state and memory."""
        self.steps_completed = steps_completed
        logger.info(f"Completed step {steps_completed}/{num_steps}")
        self.emit("step", step=steps_completed, total=num_steps)
        if self.save_every and steps_completed % self.save_every == 0 and steps_completed > 0:
            self.save_state()

    def stop(self, *, close_memory: bool = True):
        """Stop the agent and optionally close the memory database (keep open while an observer still serves it)."""
        self.running = False
        self.emulator.stop()
        if close_memory:
            self.memory.close()
