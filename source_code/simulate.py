"""One interactive parking simulation (rule-based or Gemini; never writes files).

Kept separate from run_experiments.py so dashboard runs never touch research data.
"""
import os

from config import OCCUPANCY_LEVELS, STRATEGY_NAMES, CARS_PER_RUN
from decide import choose_by_strategy, parse_space, QuotaStop
from lot import SPACES, BY_ID, SECTIONS, make_scenario, make_composition_scenario, walk_distance

MIN_CARS, MAX_CARS = 1, len(SPACES)


# Dashboard-only mapping; the research lists in config.py are deliberately left unchanged.
INTERACTIVE_STRATEGIES = {
    "nearest": "Nearest to Destination",
    "first_available": "First Available",
    "entrance": "Closest to Entrance",
    "llm_selfish": "LLM Selfish (Gemini)",
    "llm_manager": "LLM Manager (Gemini)",
}
LLM_STRATEGIES = ("llm_selfish", "llm_manager")
COMPOSITION_LABELS = {
    "comp_100_nearest": "100% Nearest",
    "comp_100_first": "100% First",
    "comp_100_entrance": "100% Entrance",
    "comp_50N_50F": "50% Nearest / 50% First",
    "comp_50N_50E": "50% Nearest / 50% Entrance",
    "comp_50F_50E": "50% First / 50% Entrance",
    "comp_33N_33F_33E": "Balanced 33/33/33",
}
MAX_ANSWERS = 2  # same as run_experiments.py: one answer plus one retry with feedback


class SimulationError(Exception):
    """The run could not be completed; no partial results are returned."""


def _start_llm():
    if not os.getenv("GEMINI_API_KEY"):
        raise SimulationError("GEMINI_API_KEY is not set. Add it to the .env file and restart the dashboard.")
    try:
        from llm_agents import LLMDecisionMakers, LotMemory  # imported late: rules need no CrewAI
        return LLMDecisionMakers(fake=False), LotMemory()
    except Exception as exc:
        raise SimulationError(f"Could not start the Gemini agents: {_safe(exc)}") from exc


def _safe(exc):
    """Short error text with the API key removed."""
    text, key = str(exc), os.getenv("GEMINI_API_KEY")
    return (text.replace(key, "***") if key else text)[:300]


def _llm_decision(llm, strategy, lot, car, history, memory):
    """Return (space_id, latency_s, attempts) with a space that is verified free."""
    free_ids = {s.id for s in lot.free()}
    feedback, total = "", 0.0
    for attempt in range(1, MAX_ANSWERS + 1):
        try:
            if strategy == "llm_selfish":
                text, latency, _ = llm.driver_choice(lot, car, feedback)
            else:
                text, latency, _ = llm.manager_choice(lot, car, history, feedback, memory=memory)
        except QuotaStop as exc:  # the wrapper has already retried API errors
            raise SimulationError(f"Gemini API or quota failure at vehicle {car['car_id']}: {_safe(exc)}") from exc
        except Exception as exc:
            raise SimulationError(f"CrewAI error at vehicle {car['car_id']}: {_safe(exc)}") from exc
        total += latency
        pick = parse_space(text)
        if pick in free_ids:
            return pick, total, attempt
        feedback = (f"\nYour previous answer ({pick}) was not a free space. "
                    f"Choose an id from the free list.")
    raise SimulationError(f"Vehicle {car['car_id']}: Gemini gave no free space in {MAX_ANSWERS} answers.")


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def run_simulation(occupancy, strategy, n_cars, seed, on_progress=None):
    """Park n_cars one at a time, all using one strategy, and return decisions and metrics."""
    if occupancy not in OCCUPANCY_LEVELS:
        raise ValueError(f"Occupancy must be one of {OCCUPANCY_LEVELS}, got {occupancy}")
    if strategy not in STRATEGY_NAMES and strategy not in LLM_STRATEGIES:
        raise ValueError(f"Unknown parking strategy: {strategy}")
    if not _is_int(n_cars) or not MIN_CARS <= n_cars <= MAX_CARS:
        raise ValueError(f"Number of vehicles must be a whole number from {MIN_CARS} to {MAX_CARS}")
    if not _is_int(seed) or seed < 0:
        raise ValueError("Seed must be a non-negative whole number")

    # repeat=0 gives the same starting lot as the first research repeat for this seed.
    # Rules ignore each car's random 'preference'; LLM agents use it, as in Dimension 1.
    lot, cars = make_scenario(occupancy, 0, n_cars, seed)
    initial_occupied = sorted(lot.occupied)
    initial_load = lot.section_load()

    decisions = []
    is_llm = strategy in LLM_STRATEGIES
    llm, memory = _start_llm() if is_llm else (None, None)
    history = []
    for car in cars:
        latency, attempts = None, 0
        if not is_llm:
            space_id = choose_by_strategy(strategy, lot, car)  # None when the lot is full
        elif lot.free():
            space_id, latency, attempts = _llm_decision(llm, strategy, lot, car, history, memory)
        else:
            space_id = None  # full lot: no Gemini call
        if space_id is not None:
            lot.park(space_id)  # raises if the space is already taken
            history.append(space_id)
            if strategy == "llm_manager":
                memory.record(space_id, BY_ID[space_id].section, car["preference"])
        decisions.append(_decision(car, strategy, space_id,
                                   car["preference"] if is_llm else None, attempts, latency))
        if on_progress:
            on_progress(car["car_id"], n_cars)

    llm_stats = None
    if is_llm:
        times = [d["latency_s"] for d in decisions if d["latency_s"] is not None]
        llm_stats = {
            "calls": llm.calls,
            "total_latency": sum(times),
            "avg_latency": sum(times) / len(times) if times else 0.0,
        }
    inputs = {"occupancy": occupancy, "strategy": strategy, "n_cars": n_cars, "seed": seed}
    return _result(inputs, lot, initial_occupied, initial_load, decisions, llm_stats)


def run_composition(occupancy, composition, seed):
    """Dimension 2: one rule-based mixed population, using the research scenario builder."""
    if occupancy not in OCCUPANCY_LEVELS:
        raise ValueError(f"Occupancy must be one of {OCCUPANCY_LEVELS}, got {occupancy}")
    if not _is_int(seed) or seed < 0:
        raise ValueError("Seed must be a non-negative whole number")
    # Fixed at CARS_PER_RUN so the research proportions are never altered.
    lot, cars = make_composition_scenario(occupancy, 0, CARS_PER_RUN, composition, seed)
    initial_occupied = sorted(lot.occupied)
    initial_load = lot.section_load()
    decisions = []
    for car in cars:  # generated arrival order
        space_id = choose_by_strategy(car["strategy"], lot, car)
        if space_id is not None:
            lot.park(space_id)
        decisions.append(_decision(car, car["strategy"], space_id))
    inputs = {"occupancy": occupancy, "composition": composition, "n_cars": len(cars), "seed": seed}
    return _result(inputs, lot, initial_occupied, initial_load, decisions)


def _decision(car, strategy, space_id, preference=None, attempts=0, latency=None):
    parked = space_id is not None
    return {
        "car_id": car["car_id"],
        "destination": car["destination"],
        "strategy": strategy,
        "space": space_id,
        "section": BY_ID[space_id].section if parked else None,
        "walk_dist": walk_distance(BY_ID[space_id], car) if parked else None,
        "parked": parked,
        "preference": preference,
        "attempts": attempts,
        "latency_s": latency,
    }


def _result(inputs, lot, initial_occupied, initial_load, decisions, llm_stats=None):
    walks = [d["walk_dist"] for d in decisions if d["parked"]]
    final_load = lot.section_load()
    return {
        "llm": llm_stats,
        "inputs": inputs,
        "initial_occupied": initial_occupied,
        "initial_available": len(SPACES) - len(initial_occupied),
        "decisions": decisions,
        "parked": len(walks),
        "unable": len(decisions) - len(walks),
        "final_occupancy": lot.utilisation(),
        "mean_walk": sum(walks) / len(walks) if walks else None,
        "section_imbalance": lot.section_imbalance(),
        "initial_load": initial_load,
        "arrival_load": {s: final_load[s] - initial_load[s] for s in SECTIONS},
        "final_load": final_load,
    }


def summarize(result):
    """Plain-language description of this one run only (no strategy ranking)."""
    n = result["inputs"]["n_cars"]
    text = (f"{result['parked']} of {n} arriving vehicles found a space; "
            f"{result['initial_available']} spaces were free at the start. ")
    if result["unable"]:
        text += f"The lot became full, so {result['unable']} could not park. "
    elif result["final_occupancy"] == 1:
        text += "The last free space was taken, so the lot is now full. "
    else:
        text += f"The lot finished {result['final_occupancy']:.1%} occupied. "
    spread = ", ".join(f"{s}: {c}" for s, c in result["arrival_load"].items())
    return text + f"Arrivals by section were {spread}. This describes a single scenario."
