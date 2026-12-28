"""CrewAI + Gemini multi-agent decision makers for ParkWise.

Every agent explicitly defines:
- Role, goal, and backstory
- Task description & expected output
- Centralized communication via the Python experiment controller
- Memory / knowledge base (`LotMemory` for the Lot Manager, `DriverProfile` for Drivers)
- Registered CrewAI tools (`lot_view_tool`, `distance_lookup_tool`, `assignment_history_tool`)

Note on API quota:
During batch experiment runs (`use_tool_calls=False`, the default), the controller invokes
`lot_view_tool` and `assignment_history_tool` deterministically and supplies their outputs
in the task prompt so each car costs exactly 1 Gemini API call (staying within free-tier
rate limits). Set `use_tool_calls=True` (or run the live demo) to let CrewAI execute the
registered tools autonomously inside the agent loop.
"""
from dataclasses import dataclass, field
import os
import random
import time
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool
from pydantic import Field
import config
from decide import QuotaStop
from lot import (
    BY_ID,
    DESTINATIONS,
    BUILDING,
    GATE,
    SECTIONS,
    SPACES_PER_SECTION,
    walk_distance,
    entrance_distance,
    drive_distance,
)

PREFERENCE_TEXT = {
    "destination": "park as close as possible to my destination door",
    "entrance": "park as close as possible to the main building entrance",
    "quiet": "park in the quietest section (the section with the fewest parked cars)",
    "any": "I have no preference, I just want a free space quickly",
}

STRATEGY_BACKSTORIES = {
    "nearest": (
        "You are a destination-focused driver who dislikes long walks. You always aim to park "
        "in the available space closest to your destination door, even if it means driving farther "
        "into a crowded section."
    ),
    "first_available": (
        "You are an impatient driver who wants to stop cruising as soon as possible. You prefer "
        "the very first free space you encounter along the aisle search path starting from section A."
    ),
    "entrance": (
        "You are a visitor unfamiliar with the side doors who prefers parking near the main "
        "building entrance for convenience and visibility."
    ),
}


@dataclass
class LotMemory:
    """Explicit Python-backed memory for the Lot Manager Agent during a simulation run."""

    assignments: list = field(default_factory=list)
    preferences_served: list = field(default_factory=list)
    section_history: list = field(default_factory=list)

    def record(self, space_id, section, preference):
        self.assignments.append(space_id)
        self.preferences_served.append(preference)
        self.section_history.append(section)

    def summary(self):
        if not self.assignments:
            return "No spaces assigned yet in this run."
        counts = {sec: self.section_history.count(sec) for sec in SECTIONS}
        counts_str = ", ".join(f"{k}={v}" for k, v in counts.items())
        return (
            f"Assigned spaces ({len(self.assignments)}): {', '.join(self.assignments)} | "
            f"Manager assignments per section: {counts_str}"
        )


def format_lot_view(lot, car):
    """Build a structured text snapshot of the current lot state for a vehicle."""
    load = lot.section_load()
    lines = [
        f"Driver destination door: {car['destination']} {DESTINATIONS[car['destination']]}",
        f"Main building entrance: {BUILDING}   Lot gate: {GATE}",
        (
            f"Parked cars per section (capacity {SPACES_PER_SECTION} each): "
            + ", ".join(f"{k}={v}" for k, v in load.items())
        ),
        "Free spaces (id | section | walk to destination | distance to main entrance | drive from gate):",
    ]
    for s in lot.free():
        lines.append(
            f"{s.id} | {s.section} | {walk_distance(s, car)} | {entrance_distance(s):.1f} | {drive_distance(s)}"
        )
    return "\n".join(lines)


# Keep backwards-compatible alias used in existing code/docs
lot_view = format_lot_view


class LotViewTool(BaseTool):
    name: str = "lot_view_tool"
    description: str = (
        "Inspect the current parking lot occupancy by section and list every free space "
        "with its walking distance to the destination door, distance to the main entrance, "
        "and driving distance from the gate."
    )
    current_state: str = Field(default="Lot state not loaded.")

    def _run(self, query: str = "") -> str:
        return self.current_state


class AssignmentHistoryTool(BaseTool):
    name: str = "assignment_history_tool"
    description: str = (
        "Retrieve the Lot Manager's run-level memory of previously assigned spaces "
        "and section counts in the current simulation run."
    )
    history_text: str = Field(default="No spaces assigned yet in this run.")

    def _run(self, query: str = "") -> str:
        return self.history_text


class SpaceDistanceTool(BaseTool):
    name: str = "space_distance_tool"
    description: str = (
        "Compute exact Manhattan distances (gate drive distance, main entrance walk distance, "
        "and west/east destination door walk distances) for a specific space ID like B07."
    )

    def _run(self, space_id: str) -> str:
        sid = str(space_id).strip().upper()
        if sid not in BY_ID:
            return f"Invalid space id '{space_id}'. Valid range is A01-D15."
        s = BY_ID[sid]
        return (
            f"{sid} (section {s.section}): drive_from_gate={drive_distance(s)}, "
            f"main_entrance={entrance_distance(s):.1f}, "
            f"walk_west={walk_distance(s, {'destination': 'west'})}, "
            f"walk_east={walk_distance(s, {'destination': 'east'})}"
        )


def get_llm(fake=False):
    if fake:
        from fake_llm import FakeLLM
        return FakeLLM(model="fake")
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise SystemExit("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
    return LLM(model=f"gemini/{config.MODEL}", api_key=key, temperature=config.TEMPERATURE)


class LLMDecisionMakers:
    """Centralized wrapper coordinating Driver and Lot Manager CrewAI agents."""

    def __init__(self, fake=False, use_tool_calls=False):
        self.fake = fake
        self.use_tool_calls = use_tool_calls
        llm = get_llm(fake)
        self.calls = 0
        self._last_call_ts = 0.0
        self._prev_tokens = {}  # agent role -> last seen cumulative usage_metrics.total_tokens

        # Instantiate genuine CrewAI tools
        self.lot_view_tool = LotViewTool()
        self.history_tool = AssignmentHistoryTool()
        self.distance_tool = SpaceDistanceTool()

        self.driver = Agent(
            role="Driver",
            goal="Choose the single best free parking space for my own parking preference.",
            backstory=(
                "You are a driver arriving at a busy car park. You know what you want "
                "and you want to park quickly with minimal personal inconvenience."
            ),
            tools=[self.lot_view_tool, self.distance_tool] if use_tool_calls else [],
            llm=llm,
            allow_delegation=False,
            verbose=False,
        )
        self.manager = Agent(
            role="Lot Manager",
            goal=(
                "Assign each arriving car a free space so the whole lot is used evenly "
                "across all four sections while respecting the driver's preference as far as possible."
            ),
            backstory=(
                "You are an experienced parking supervisor. You oversee the whole lot and "
                "have seen how crowded sections slow everyone down."
            ),
            tools=[self.lot_view_tool, self.history_tool, self.distance_tool] if use_tool_calls else [],
            llm=llm,
            allow_delegation=False,
            verbose=False,
        )

    def _respect_rate_limit(self):
        if self.fake or config.CALL_DELAY <= 0:
            return
        elapsed = time.monotonic() - self._last_call_ts
        wait = config.CALL_DELAY - elapsed
        if self._last_call_ts > 0 and wait > 0:
            time.sleep(wait)

    def _extract_delta_tokens(self, role, crew):
        """Compute per-call delta tokens rather than cumulative CrewAI session totals."""
        try:
            total = crew.usage_metrics.total_tokens
            if total is None:
                return None
            total = int(total)
            prev = self._prev_tokens.get(role, 0)
            self._prev_tokens[role] = total
            delta = total - prev
            return delta if delta >= 0 else total
        except Exception:
            return None

    def _ask(self, agent, description):
        task = Task(
            description=(
                description
                + '\nAnswer ONLY with JSON like {"space": "B07"} using one id from the free list.'
            ),
            expected_output='JSON with one key "space"',
            agent=agent,
        )
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
        for attempt in range(config.API_RETRIES + 1):
            self._respect_rate_limit()
            try:
                t0 = time.monotonic()
                out = crew.kickoff()
                latency = time.monotonic() - t0
                self._last_call_ts = time.monotonic()
                self.calls += 1
                delta_tokens = self._extract_delta_tokens(agent.role, crew)
                if latency > config.LATENCY_OUTLIER_THRESHOLD_S:
                    print(
                        f"  [warn] Slow API response: {latency:.2f}s (agent={agent.role})",
                        flush=True,
                    )
                return out.raw, latency, delta_tokens
            except Exception as e:
                self._last_call_ts = time.monotonic()
                msg = str(e).lower()
                if "per day" in msg or "perday" in msg or "daily" in msg:
                    raise QuotaStop(f"Daily quota reached: {e}") from e
                if attempt == config.API_RETRIES:
                    raise QuotaStop(f"API failed after {config.API_RETRIES + 1} attempts: {e}") from e
                backoff = min(120.0, 15.0 * (2 ** attempt) + random.uniform(0.0, 3.0))
                print(
                    f"  [retry {attempt + 1}/{config.API_RETRIES}] Transient API error; waiting {backoff:.1f}s...",
                    flush=True,
                )
                time.sleep(backoff)

    def driver_choice(self, lot, car, feedback="", strategy_hint=None):
        """Ask the Driver Agent to pick a free space using its profile and lot view."""
        snapshot = format_lot_view(lot, car)
        self.lot_view_tool.current_state = snapshot
        if strategy_hint and strategy_hint in STRATEGY_BACKSTORIES:
            persona_note = f"Strategy profile: {STRATEGY_BACKSTORIES[strategy_hint]}\n"
        else:
            persona_note = ""
        d = (
            f"{persona_note}"
            f"My preference: {PREFERENCE_TEXT[car['preference']]}.\n\n"
            f"{snapshot}\n\n"
            f"Choose the one free space that best matches my preference.{feedback}"
        )
        return self._ask(self.driver, d)

    def manager_choice(self, lot, car, history, feedback="", memory=None):
        """Ask the Lot Manager Agent to assign a free space using its run memory and lot view."""
        snapshot = format_lot_view(lot, car)
        self.lot_view_tool.current_state = snapshot
        if memory is not None:
            hist_text = memory.summary()
        else:
            hist_text = (
                f"Spaces already assigned in this run: {', '.join(history) if history else 'none yet'}."
            )
        self.history_tool.history_text = hist_text
        d = (
            f"A new car has arrived. The driver's preference: {PREFERENCE_TEXT[car['preference']]}.\n"
            f"Manager memory: {hist_text}\n\n"
            f"{snapshot}\n\n"
            f"Assign the one free space that is best for the whole lot while respecting the driver.{feedback}"
        )
        return self._ask(self.manager, d)
