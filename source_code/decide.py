"""Rule-based decision makers (no LLM), mock decision makers, and response parser."""
import re
from lot import walk_distance, entrance_distance, best_spaces


def rule_nearest(lot, car):
    """Select the free space closest to the driver's destination door."""
    free = lot.free()
    if not free:
        return None
    return min(free, key=lambda s: (walk_distance(s, car), s.index)).id


def rule_first_available(lot, car):
    """Select the first free space along the aisle search path (A01 -> D15)."""
    free = lot.free()
    if not free:
        return None
    return min(free, key=lambda s: s.index).id


def rule_entrance(lot, car):
    """Select the free space closest to the main building entrance."""
    free = lot.free()
    if not free:
        return None
    return min(free, key=lambda s: (entrance_distance(s), s.index)).id


def choose_by_strategy(strategy, lot, car):
    """Dispatch a deterministic parking strategy by name."""
    if strategy == "nearest":
        return rule_nearest(lot, car)
    if strategy == "first_available":
        return rule_first_available(lot, car)
    if strategy == "entrance":
        return rule_entrance(lot, car)
    raise ValueError(f"Unknown parking strategy: {strategy}")


# ---- Practice versions used strictly with --mock (NEVER real research results) ----
def mock_driver(lot, car, rng):
    free = lot.free()
    if not free:
        return None
    if rng.random() < 0.1:  # Occasional suboptimal choice to mimic imperfect compliance
        return str(rng.choice([s.id for s in free]))
    return str(rng.choice([s.id for s in best_spaces(car["preference"], lot, car)]))


def mock_manager(lot, car, rng):
    free = lot.free()
    if not free:
        return None
    load = lot.section_load()
    m = min(load[s.section] for s in free)
    cands = [s for s in free if load[s.section] == m]
    return min(cands, key=lambda s: (walk_distance(s, car), s.index)).id


class QuotaStop(Exception):
    """Raised when the API quota or --max-calls cap is reached. Completed runs are preserved."""


_JSON_SPACE_RE = re.compile(r'"space"\s*:\s*"([A-Da-d]\d{2})"', re.IGNORECASE)
_PLAIN_SPACE_RE = re.compile(r"\b([A-Da-d]\d{2})\b")


def parse_space(text):
    """Extract a valid-format parking space id (e.g. B07) from an LLM response."""
    if not text or not isinstance(text, str):
        return None
    m = _JSON_SPACE_RE.search(text) or _PLAIN_SPACE_RE.search(text)
    if not m:
        return None
    cand = m.group(1).upper()
    # Validate numeric suffix range 01..15 (exact section bounds)
    num = int(cand[1:])
    if 1 <= num <= 15:
        return cand
    return None
