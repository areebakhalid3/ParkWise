"""Parking lot geometry, scenario generator, and distance/imbalance helpers (no AI here)."""
from dataclasses import dataclass
import hashlib
import numpy as np
from config import PREFERENCES, STRATEGY_COMPOSITIONS

SECTIONS = "ABCD"
ROWS, COLS = 3, 5                                         # 15 spaces per section -> 60 spaces total
SPACES_PER_SECTION = ROWS * COLS
GATE = (0, 5)                                             # Vehicle entry gate
BUILDING = (12.5, -2)                                     # Main building entrance
DESTINATIONS = {"west": (2, -2), "east": (23, -2)}       # Two building destination doors


def dist(a, b):
    """Manhattan (grid) distance between two (x, y) coordinates."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


@dataclass(frozen=True)
class Space:
    id: str
    section: str
    x: float
    y: float
    index: int      # Search-path order: section A -> D, row by row

    @property
    def pos(self):
        return (self.x, self.y)


def _build_spaces():
    spaces, i = [], 0
    for s, sec in enumerate(SECTIONS):
        n = 0
        for r in range(ROWS):
            for c in range(COLS):
                n += 1
                spaces.append(Space(f"{sec}{n:02d}", sec, s * 7 + c, r, i))
                i += 1
    return spaces


SPACES = _build_spaces()
BY_ID = {s.id: s for s in SPACES}


class Lot:
    def __init__(self, occupied=()):
        self.occupied = set(occupied)

    def copy(self):
        return Lot(self.occupied)

    def free(self):
        return [s for s in SPACES if s.id not in self.occupied]

    def park(self, space_id):
        if space_id not in BY_ID:
            raise ValueError(f"Unknown parking space id: {space_id}")
        if space_id in self.occupied:
            raise ValueError(f"Parking space already occupied: {space_id}")
        self.occupied.add(space_id)

    def section_load(self):
        return {sec: sum(1 for s in SPACES if s.section == sec and s.id in self.occupied) for sec in SECTIONS}

    def section_fill_rates(self):
        load = self.section_load()
        return {sec: load[sec] / SPACES_PER_SECTION for sec in SECTIONS}

    def section_imbalance(self):
        """Population standard deviation of section fill rates (0 = perfectly balanced)."""
        rates = np.array([self.section_load()[sec] / SPACES_PER_SECTION for sec in SECTIONS], dtype=float)
        return float(rates.std())

    def utilisation(self):
        return len(self.occupied) / len(SPACES)


def walk_distance(space, car):
    return dist(space.pos, DESTINATIONS[car["destination"]])


def drive_distance(space):
    return dist(GATE, space.pos)


def entrance_distance(space):
    return dist(space.pos, BUILDING)


def make_scenario(occupancy, repeat, n_cars, base_seed):
    """Return a reproducible (Lot, cars) pair for a given (occupancy, repeat).

    The exact RNG seeding formula is preserved from the original project so all
    existing real Gemini runs remain paired and verifiable.
    """
    if not (0.0 <= occupancy <= 1.0):
        raise ValueError(f"Occupancy must be between 0 and 1, got {occupancy}")
    if n_cars < 0:
        raise ValueError(f"n_cars must be non-negative, got {n_cars}")
    rng = np.random.default_rng(base_seed + repeat * 1000 + int(round(occupancy * 100)))
    n_occ = int(round(occupancy * len(SPACES)))
    occupied = rng.choice([s.id for s in SPACES], size=n_occ, replace=False)
    cars = [
        {
            "car_id": i + 1,
            "preference": str(rng.choice(PREFERENCES)),
            "destination": str(rng.choice(list(DESTINATIONS))),
        }
        for i in range(n_cars)
    ]
    return Lot(occupied), cars


def make_composition_scenario(occupancy, repeat, n_cars, composition_name, base_seed):
    """Return a paired (Lot, cars) scenario with a controlled, reproducibly shuffled strategy mix.

    Initial occupied spaces and vehicle destinations match `make_scenario()` for the same
    (occupancy, repeat). Strategy assignments are deterministically shuffled using a separate
    seed derived from (base_seed, repeat, occupancy) so all compositions share identical
    slot geometry, initial congestion, and arrival destinations.
    """
    if composition_name not in STRATEGY_COMPOSITIONS:
        raise ValueError(f"Unknown composition: {composition_name}")
    counts = STRATEGY_COMPOSITIONS[composition_name]
    if sum(counts.values()) != n_cars:
        raise ValueError(
            f"Composition {composition_name} sums to {sum(counts.values())}, expected {n_cars}"
        )

    lot0, base_cars = make_scenario(occupancy, repeat, n_cars, base_seed)
    # Use identical permutation order for the same (occupancy, repeat) across mixes
    perm_seed = base_seed + 50000 + repeat * 1000 + int(round(occupancy * 100))
    # Stable slot assignment order ensures fair pairing across compositions
    order_rng = np.random.default_rng(perm_seed)
    slots = np.arange(n_cars)
    order_rng.shuffle(slots)

    pool = []
    for strat, cnt in counts.items():
        pool.extend([strat] * cnt)
    assigned = [""] * n_cars
    for pos, strat in zip(slots, pool):
        assigned[int(pos)] = strat

    # Deterministic composition seed hash for traceability
    comp_hash = int(hashlib.md5(f"{base_seed}:{occupancy}:{repeat}:{composition_name}".encode()).hexdigest()[:8], 16)
    cars = []
    for i, base_car in enumerate(base_cars):
        strat = assigned[i]
        # Map strategy cleanly onto the corresponding preference for pref_met evaluation
        pref_map = {
            "nearest": "destination",
            "entrance": "entrance",
            "first_available": "any",
        }
        cars.append({
            "car_id": base_car["car_id"],
            "destination": base_car["destination"],
            "strategy": strat,
            "preference": pref_map[strat],
            "orig_preference": base_car["preference"],
            "composition": composition_name,
            "composition_seed": comp_hash,
        })
    return lot0, cars


def best_spaces(preference, lot, car):
    """All free spaces that optimally satisfy the given preference."""
    free = lot.free()
    if not free:
        return []
    if preference == "destination":
        m = min(walk_distance(s, car) for s in free)
        return [s for s in free if walk_distance(s, car) == m]
    if preference == "entrance":
        m = min(entrance_distance(s) for s in free)
        return [s for s in free if entrance_distance(s) == m]
    if preference == "quiet":
        load = lot.section_load()
        have_free = {s.section for s in free}
        m = min(load[sec] for sec in have_free)
        return [s for s in free if load[s.section] == m]
    return free  # "any"
