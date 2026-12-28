"""Comprehensive unit and integration tests for ParkWise."""
import csv
import os
import sys
import numpy as np
import pandas as pd
import pytest

SOURCE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = os.path.dirname(SOURCE_DIR)
if SOURCE_DIR not in sys.path:
    sys.path.insert(0, SOURCE_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import config
from lot import (
    SPACES,
    BY_ID,
    SECTIONS,
    SPACES_PER_SECTION,
    GATE,
    BUILDING,
    DESTINATIONS,
    Lot,
    dist,
    walk_distance,
    drive_distance,
    entrance_distance,
    make_scenario,
    make_composition_scenario,
    best_spaces,
)
from decide import (
    rule_nearest,
    rule_first_available,
    rule_entrance,
    choose_by_strategy,
    parse_space,
)
from run_experiments import load_done, BASE_FIELDS
import analyze


class TestLotGeometry:
    def test_total_spaces_and_sections(self):
        assert len(SPACES) == 60
        for sec in SECTIONS:
            sec_spaces = [s for s in SPACES if s.section == sec]
            assert len(sec_spaces) == SPACES_PER_SECTION == 15

    def test_manhattan_distance(self):
        assert dist((0, 0), (3, 4)) == 7
        assert dist(GATE, BY_ID["A01"].pos) == 5
        assert dist(DESTINATIONS["west"], (2, -2)) == 0
        assert entrance_distance(BY_ID["B05"]) == abs(11 - 12.5) + abs(0 - (-2))

    def test_park_availability_and_errors(self):
        lot = Lot()
        assert len(lot.free()) == 60
        lot.park("A01")
        assert len(lot.free()) == 59
        assert "A01" not in {s.id for s in lot.free()}
        with pytest.raises(ValueError):
            lot.park("A01")  # already occupied
        with pytest.raises(ValueError):
            lot.park("Z99")  # unknown id

    def test_section_imbalance_bounds(self):
        lot = Lot()
        assert lot.section_imbalance() == 0.0
        for i in range(1, 16):
            lot.park(f"A{i:02d}")
        assert lot.section_imbalance() > 0.4
        # Full lot has 0 imbalance across sections
        for s in lot.free():
            lot.park(s.id)
        assert lot.section_imbalance() == 0.0
        assert lot.utilisation() == 1.0


class TestScenariosAndStrategies:
    def test_scenario_reproducible_and_paired(self):
        lot1, cars1 = make_scenario(0.6, 2, 12, config.BASE_SEED)
        lot2, cars2 = make_scenario(0.6, 2, 12, config.BASE_SEED)
        assert lot1.occupied == lot2.occupied
        assert cars1 == cars2
        assert len(lot1.occupied) == 36
        assert len(cars1) == 12

    def test_scenario_invalid_inputs(self):
        with pytest.raises(ValueError):
            make_scenario(1.5, 0, 12, config.BASE_SEED)
        with pytest.raises(ValueError):
            make_scenario(0.3, 0, -1, config.BASE_SEED)

    def test_composition_exact_quotas_and_reproducibility(self):
        for comp_name, quotas in config.STRATEGY_COMPOSITIONS.items():
            lot1, cars1 = make_composition_scenario(0.3, 1, 12, comp_name, config.BASE_SEED)
            lot2, cars2 = make_composition_scenario(0.3, 1, 12, comp_name, config.BASE_SEED)
            assert lot1.occupied == lot2.occupied
            assert cars1 == cars2
            counts = {st: sum(1 for c in cars1 if c["strategy"] == st) for st in config.STRATEGY_NAMES}
            assert counts == quotas

    def test_composition_unknown_name(self):
        with pytest.raises(ValueError):
            make_composition_scenario(0.3, 0, 12, "not_a_mix", config.BASE_SEED)

    def test_rule_strategies_and_empty_lot(self):
        lot, cars = make_scenario(0.3, 0, 12, config.BASE_SEED)
        car = cars[0]
        p_near = rule_nearest(lot, car)
        p_first = rule_first_available(lot, car)
        p_ent = rule_entrance(lot, car)
        free_ids = {s.id for s in lot.free()}
        assert p_near in free_ids
        assert p_first in free_ids
        assert p_ent in free_ids
        assert p_near == choose_by_strategy("nearest", lot, car)
        assert p_first == choose_by_strategy("first_available", lot, car)
        assert p_ent == choose_by_strategy("entrance", lot, car)
        assert p_near in {s.id for s in best_spaces("destination", lot, car)}
        assert p_ent in {s.id for s in best_spaces("entrance", lot, car)}

        # Full lot returns None cleanly
        full_lot = Lot([s.id for s in SPACES])
        assert rule_nearest(full_lot, car) is None
        assert rule_first_available(full_lot, car) is None
        assert rule_entrance(full_lot, car) is None

    def test_best_spaces_quiet_and_any(self):
        lot = Lot([f"A{i:02d}" for i in range(1, 16)])
        car = {"destination": "west"}
        quiet = best_spaces("quiet", lot, car)
        assert all(s.section != "A" for s in quiet)
        assert len(best_spaces("any", lot, car)) == len(lot.free())


class TestParsingAndAgents:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ('{"space": "B07"}', "B07"),
            ('{"space": "c12"}', "C12"),
            ("I choose D03 because it is close.", "D03"),
            ("A01", "A01"),
            ("A15", "A15"),
            ("A00", None),
            ("A16", None),
            ("E01", None),
            ("", None),
            (None, None),
            ("No space available", None),
        ],
    )
    def test_parse_space(self, raw, expected):
        assert parse_space(raw) == expected

    def test_lot_memory_and_tools(self):
        from llm_agents import LotMemory, LotViewTool, AssignmentHistoryTool, SpaceDistanceTool, format_lot_view

        mem = LotMemory()
        assert "No spaces assigned" in mem.summary()
        mem.record("B04", "B", "entrance")
        mem.record("C02", "C", "quiet")
        assert "B04" in mem.summary() and "B=1" in mem.summary() and "C=1" in mem.summary()

        lot, cars = make_scenario(0.3, 0, 12, config.BASE_SEED)
        snap = format_lot_view(lot, cars[0])
        assert "Parked cars per section" in snap
        assert LotViewTool(current_state=snap).run("") == snap
        assert "B04" in AssignmentHistoryTool(history_text=mem.summary()).run("")
        dist_out = SpaceDistanceTool().run("B07")
        assert "drive_from_gate=" in dist_out
        assert "Invalid space id" in SpaceDistanceTool().run("Z99")


class TestResumability:
    def test_load_done_trims_partial_runs_and_preserves_schema(self, tmp_path):
        csv_path = tmp_path / "decisions.csv"
        rows = []
        # One complete run (12 rows)
        for i in range(1, 13):
            r = {f: "" for f in BASE_FIELDS}
            r.update(condition="nearest", occupancy="0.3", repeat="0", car_id=str(i), parked="True", reason="ok")
            rows.append(r)
        # One incomplete run (4 rows)
        for i in range(1, 5):
            r = {f: "" for f in BASE_FIELDS}
            r.update(condition="llm_selfish", occupancy="0.3", repeat="0", car_id=str(i), parked="True", reason="ok")
            rows.append(r)

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=BASE_FIELDS)
            w.writeheader()
            w.writerows(rows)

        done, keep, active_fields = load_done(str(csv_path), ("condition", "occupancy", "repeat"), BASE_FIELDS)
        assert done == {("nearest", "0.3", "0")}
        assert len(keep) == 12
        assert active_fields == BASE_FIELDS
        # Re-read trimmed file
        with open(csv_path, newline="", encoding="utf-8") as f:
            saved = list(csv.DictReader(f))
        assert len(saved) == 12


class TestStatisticalAnalysis:
    def test_ci95_and_holm_bonferroni(self):
        assert np.isnan(analyze.ci95([1.0]))
        assert analyze.ci95([5.0, 5.0, 5.0]) == 0.0
        assert analyze.ci95([1.0, 2.0, 3.0, 4.0, 5.0]) > 0

        adj = analyze.holm_bonferroni([0.01, 0.04, 0.20, np.nan])
        assert np.isclose(adj[0], 0.03)
        assert np.isclose(adj[1], 0.08)
        assert np.isclose(adj[2], 0.20)
        assert np.isnan(adj[3])

    def test_real_dataset_integrity(self):
        real_path = os.path.join(PROJECT_ROOT, config.RESULTS_DIR, "decisions.csv")
        if not os.path.exists(real_path):
            pytest.skip("Real decisions.csv not present")
        df = pd.read_csv(real_path)
        assert len(df) == 1440
        assert set(df["mock"].astype(str)) == {"False"}
        assert df.duplicated(subset=["condition", "occupancy", "repeat", "car_id"]).sum() == 0
        # Verify 0 mismatches against deterministic scenario reconstruction
        for (cond, occ, rep), g in df.groupby(["condition", "occupancy", "repeat"]):
            lot0, cars = make_scenario(float(occ), int(rep), config.CARS_PER_RUN, config.BASE_SEED)
            lot = lot0.copy()
            for _, row in g.sort_values("car_id").iterrows():
                car = cars[int(row["car_id"]) - 1]
                assert row["preference"] == car["preference"]
                assert row["destination"] == car["destination"]
                if bool(row["parked"]):
                    chosen = str(row["chosen"])
                    assert chosen in {s.id for s in lot.free()}
                    s = BY_ID[chosen]
                    assert int(row["walk_dist"]) == walk_distance(s, car)
                    assert int(row["drive_dist"]) == drive_distance(s)
                    assert str(row["pref_met"]) == str(chosen in {x.id for x in best_spaces(car["preference"], lot, car)})
                    lot.park(chosen)
                else:
                    assert row["reason"] == "lot_full"
                    assert len(lot.free()) == 0

