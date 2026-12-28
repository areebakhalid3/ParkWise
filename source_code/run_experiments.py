"""Centralized ParkWise experiment runner.

Supports two clearly separated experimental dimensions:
1. Dimension 1 (default): Core 4 conditions (nearest, first_available, llm_selfish, llm_manager)
   -> saves to `results/decisions.csv` (or `results_mock/decisions.csv` with --mock / --fake-crew).
2. Dimension 2 (--composition): 7 homogeneous and mixed strategy compositions
   (nearest / first-available / entrance-oriented) across occupancy levels
   -> saves to `results/strategy_composition_decisions.csv` (clearly marked deterministic).

Examples:
  python run_experiments.py --mock --repeats 3               # Practice Dim 1 (no API)
  python run_experiments.py --fake-crew --repeats 1          # Test CrewAI wiring (fake LLM)
  python run_experiments.py --repeats 3 --max-calls 20       # Small real Gemini test
  python run_experiments.py --repeats 3                      # Full real Dim 1 (resumable)
  python run_experiments.py --composition --comp-repeats 30  # Run Dim 2 mixed-strategy study
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
import tempfile
import uuid
import numpy as np
import config
from lot import (
    BY_ID,
    make_scenario,
    make_composition_scenario,
    walk_distance,
    drive_distance,
    entrance_distance,
    best_spaces,
)
from decide import (
    rule_nearest,
    rule_first_available,
    choose_by_strategy,
    mock_driver,
    mock_manager,
    QuotaStop,
    parse_space,
)

# Original 17 columns are preserved first so existing real results/decisions.csv stays fully compatible.
BASE_FIELDS = [
    "condition", "occupancy", "repeat", "car_id", "preference", "destination",
    "chosen", "parked", "reason", "section", "walk_dist", "drive_dist",
    "pref_met", "attempts", "latency_s", "tokens", "mock",
]
EXTRA_FIELDS = [
    "entrance_dist", "step_imbalance", "free_before", "decision_source",
    "model", "experiment_id", "timestamp_utc",
]
COMP_FIELDS = [
    "composition", "occupancy", "repeat", "car_id", "strategy", "preference",
    "destination", "chosen", "parked", "reason", "section", "walk_dist",
    "drive_dist", "entrance_dist", "pref_met", "step_imbalance", "free_before",
    "composition_seed", "decision_source", "experiment_id", "timestamp_utc",
]


def _atomic_write_csv(path, fieldnames, rows):
    """Write CSV atomically via a temporary file in the same directory."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_parkwise_", suffix=".csv", dir=d)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def load_done(path, key_cols, default_fields, expected_cars=None):
    """Keep only complete runs from an existing CSV so interrupted runs resume safely.

    Preserves all existing columns if the file already uses a narrower schema (e.g. the
    original 17-column real Gemini CSV), avoiding crashes or data loss.
    """
    if expected_cars is None:
        expected_cars = config.CARS_PER_RUN
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return set(), [], list(default_fields)

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        existing_fields = list(reader.fieldnames or default_fields)
        rows = list(reader)

    counts = {}
    for r in rows:
        k = tuple(str(r.get(c, "")) for c in key_cols)
        counts[k] = counts.get(k, 0) + 1

    done = {k for k, v in counts.items() if v == expected_cars}
    keep = [r for r in rows if tuple(str(r.get(c, "")) for c in key_cols) in done]

    # Only rewrite if partial/corrupted runs had to be trimmed
    if len(keep) != len(rows):
        print(f"Trimming {len(rows) - len(keep)} incomplete row(s) from {path}", flush=True)
        _atomic_write_csv(path, existing_fields, keep)

    # Preserve existing schema when continuing an older file; append new columns only on fresh files
    return done, keep, existing_fields


def _write_meta(out_dir, filename, payload):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def run_core_experiments(args):
    """Dimension 1: rule baselines vs CrewAI Driver and Lot Manager agents."""
    is_mock = bool(args.mock or args.fake_crew)
    out_dir = config.MOCK_RESULTS_DIR if is_mock else config.RESULTS_DIR
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "decisions.csv")
    key_cols = ("condition", "occupancy", "repeat")

    desired_fields = BASE_FIELDS + EXTRA_FIELDS
    done, existing_rows, active_fields = load_done(path, key_cols, desired_fields)
    exp_id = f"dim1_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    now_iso = datetime.now(timezone.utc).isoformat()

    # Check whether we need to open cleanly (header written if new)
    new_file = not os.path.exists(path) or os.path.getsize(path) == 0

    llm = None
    memory_cls = None
    if not args.mock:
        from llm_agents import LLMDecisionMakers, LotMemory
        llm = LLMDecisionMakers(fake=args.fake_crew, use_tool_calls=args.demo_tools)
        memory_cls = LotMemory

    rng = np.random.default_rng(config.BASE_SEED + 777)
    added_rows = 0
    stopped_reason = None
    model_used = "mock" if args.mock else ("fake_llm" if args.fake_crew else config.MODEL)

    try:
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=active_fields, extrasaction="ignore")
            if new_file:
                writer.writeheader()

            for rep in range(args.repeats):
                for occ in config.OCCUPANCY_LEVELS:
                    for cond in config.CONDITIONS:
                        key = (cond, str(occ), str(rep))
                        if key in done:
                            continue
                        lot0, cars = make_scenario(occ, rep, config.CARS_PER_RUN, config.BASE_SEED)
                        lot = lot0.copy()
                        history = []
                        memory = memory_cls() if (memory_cls and cond == "llm_manager") else None
                        print(f"run: {cond:16s} occupancy={occ} repeat={rep}", flush=True)
                        rows = []
                        for car in cars:
                            free = lot.free()
                            free_before = len(free)
                            row = {
                                "condition": cond,
                                "occupancy": occ,
                                "repeat": rep,
                                "car_id": car["car_id"],
                                "preference": car["preference"],
                                "destination": car["destination"],
                                "chosen": "",
                                "parked": False,
                                "reason": "",
                                "section": "",
                                "walk_dist": "",
                                "drive_dist": "",
                                "entrance_dist": "",
                                "pref_met": "",
                                "attempts": 0,
                                "latency_s": "",
                                "tokens": "",
                                "mock": is_mock,
                                "step_imbalance": round(lot.section_imbalance(), 6),
                                "free_before": free_before,
                                "decision_source": "",
                                "model": model_used if cond.startswith("llm") else "deterministic_rule",
                                "experiment_id": exp_id,
                                "timestamp_utc": now_iso,
                            }
                            if not free:
                                row["reason"] = "lot_full"
                                row["decision_source"] = "lot_full"
                                rows.append(row)
                                continue

                            free_ids = {s.id for s in free}
                            chosen, latency, tokens, attempts = None, 0.0, None, 0
                            if cond == "nearest":
                                chosen = rule_nearest(lot, car)
                                row["decision_source"] = "rule_baseline"
                            elif cond == "first_available":
                                chosen = rule_first_available(lot, car)
                                row["decision_source"] = "rule_baseline"
                            elif args.mock:
                                chosen = mock_driver(lot, car, rng) if cond == "llm_selfish" else mock_manager(lot, car, rng)
                                row["decision_source"] = "mock_driver" if cond == "llm_selfish" else "mock_manager"
                            else:
                                if args.max_calls is not None and llm.calls >= args.max_calls:
                                    raise QuotaStop("--max-calls reached")
                                row["decision_source"] = "fake_crew" if args.fake_crew else "llm_gemini"
                                feedback = ""
                                total_lat = 0.0
                                total_tok = 0
                                has_tok = False
                                for attempts in (1, 2):
                                    if cond == "llm_selfish":
                                        text, lat, tok = llm.driver_choice(lot, car, feedback)
                                    else:
                                        text, lat, tok = llm.manager_choice(
                                            lot, car, history, feedback, memory=memory
                                        )
                                    total_lat += lat
                                    if tok is not None:
                                        total_tok += tok
                                        has_tok = True
                                    pick = parse_space(text)
                                    if pick in free_ids:
                                        chosen = pick
                                        break
                                    feedback = (
                                        f"\nYour previous answer ({pick}) was not a free space. "
                                        f"Choose an id from the free list."
                                    )
                                latency = total_lat
                                tokens = total_tok if has_tok else None

                            if chosen is None:
                                row.update(
                                    reason="invalid",
                                    attempts=attempts,
                                    latency_s=round(latency, 3),
                                    tokens=tokens if tokens is not None else "",
                                )
                            else:
                                s = BY_ID[chosen]
                                is_pref_met = chosen in {x.id for x in best_spaces(car["preference"], lot, car)}
                                lot.park(chosen)
                                history.append(chosen)
                                if memory is not None:
                                    memory.record(chosen, s.section, car["preference"])
                                row.update(
                                    chosen=chosen,
                                    parked=True,
                                    reason="ok",
                                    section=s.section,
                                    walk_dist=walk_distance(s, car),
                                    drive_dist=drive_distance(s),
                                    entrance_dist=entrance_distance(s),
                                    pref_met=is_pref_met,
                                    attempts=attempts or 1,
                                    latency_s=round(latency, 3) if latency else "",
                                    tokens=tokens if tokens is not None else "",
                                    step_imbalance=round(lot.section_imbalance(), 6),
                                )
                            rows.append(row)
                        writer.writerows(rows)
                        f.flush()
                        added_rows += len(rows)
    except (QuotaStop, KeyboardInterrupt) as e:
        stopped_reason = str(e)
        print(f"\nStopped: {e}\nCompleted runs are saved in {path}. Re-run to resume.")

    meta = {
        "dimension": "dim1_core_conditions",
        "experiment_id": exp_id,
        "timestamp_utc": now_iso,
        "is_mock": is_mock,
        "model": config.MODEL if not is_mock else model_used,
        "base_seed": config.BASE_SEED,
        "occupancy_levels": config.OCCUPANCY_LEVELS,
        "cars_per_run": config.CARS_PER_RUN,
        "requested_repeats": args.repeats,
        "conditions": config.CONDITIONS,
        "rows_existing_before": len(existing_rows),
        "rows_added_this_run": added_rows,
        "llm_calls_this_run": llm.calls if llm else 0,
        "stopped_reason": stopped_reason,
    }
    _write_meta(out_dir, "dim1_metadata.json", meta)
    print(f"Dimension 1 complete (added {added_rows} rows, total saved runs={len(done) + added_rows // config.CARS_PER_RUN}).")


def run_composition_experiments(args):
    """Dimension 2: Controlled homogeneous and mixed strategy compositions (deterministic)."""
    out_dir = config.MOCK_RESULTS_DIR if args.mock else config.RESULTS_DIR
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "strategy_composition_decisions.csv")
    key_cols = ("composition", "occupancy", "repeat")

    done, existing_rows, active_fields = load_done(path, key_cols, COMP_FIELDS)
    exp_id = f"dim2_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    now_iso = datetime.now(timezone.utc).isoformat()
    new_file = not os.path.exists(path) or os.path.getsize(path) == 0

    added_rows = 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=active_fields, extrasaction="ignore")
        if new_file:
            writer.writeheader()

        for rep in range(args.comp_repeats):
            for occ in config.OCCUPANCY_LEVELS:
                for comp_name in config.STRATEGY_COMPOSITIONS:
                    key = (comp_name, str(occ), str(rep))
                    if key in done:
                        continue
                    lot0, cars = make_composition_scenario(
                        occ, rep, config.CARS_PER_RUN, comp_name, config.BASE_SEED
                    )
                    lot = lot0.copy()
                    rows = []
                    for car in cars:
                        free = lot.free()
                        free_before = len(free)
                        row = {
                            "composition": comp_name,
                            "occupancy": occ,
                            "repeat": rep,
                            "car_id": car["car_id"],
                            "strategy": car["strategy"],
                            "preference": car["preference"],
                            "destination": car["destination"],
                            "chosen": "",
                            "parked": False,
                            "reason": "",
                            "section": "",
                            "walk_dist": "",
                            "drive_dist": "",
                            "entrance_dist": "",
                            "pref_met": "",
                            "step_imbalance": round(lot.section_imbalance(), 6),
                            "free_before": free_before,
                            "composition_seed": car["composition_seed"],
                            "decision_source": "strategy_composition_rule",
                            "experiment_id": exp_id,
                            "timestamp_utc": now_iso,
                        }
                        if not free:
                            row["reason"] = "lot_full"
                            rows.append(row)
                            continue
                        chosen = choose_by_strategy(car["strategy"], lot, car)
                        s = BY_ID[chosen]
                        is_pref_met = chosen in {x.id for x in best_spaces(car["preference"], lot, car)}
                        lot.park(chosen)
                        row.update(
                            chosen=chosen,
                            parked=True,
                            reason="ok",
                            section=s.section,
                            walk_dist=walk_distance(s, car),
                            drive_dist=drive_distance(s),
                            entrance_dist=entrance_distance(s),
                            pref_met=is_pref_met,
                            step_imbalance=round(lot.section_imbalance(), 6),
                        )
                        rows.append(row)
                    writer.writerows(rows)
                    f.flush()
                    added_rows += len(rows)

    meta = {
        "dimension": "dim2_strategy_composition",
        "experiment_id": exp_id,
        "timestamp_utc": now_iso,
        "is_mock": bool(args.mock),
        "decision_source": "deterministic_rule",
        "base_seed": config.BASE_SEED,
        "occupancy_levels": config.OCCUPANCY_LEVELS,
        "cars_per_run": config.CARS_PER_RUN,
        "requested_repeats": args.comp_repeats,
        "compositions": config.STRATEGY_COMPOSITIONS,
        "rows_existing_before": len(existing_rows),
        "rows_added_this_run": added_rows,
    }
    _write_meta(out_dir, "dim2_metadata.json", meta)
    print(
        f"Dimension 2 complete (added {added_rows} rows to {path}; "
        f"total runs={len(done) + added_rows // config.CARS_PER_RUN})."
    )


def main():
    ap = argparse.ArgumentParser(description="Run ParkWise parking experiments.")
    ap.add_argument("--mock", action="store_true", help="Practice run without API (saved to results_mock/).")
    ap.add_argument("--fake-crew", action="store_true", help="Test CrewAI wiring with a fake model (saved to results_mock/).")
    ap.add_argument("--demo-tools", action="store_true", help="Enable autonomous CrewAI tool calls (uses extra API calls).")
    ap.add_argument("--repeats", type=int, default=config.REPEATS, help="Repeats per occupancy for Dimension 1.")
    ap.add_argument("--max-calls", type=int, default=None, help="Stop Dimension 1 after this many LLM calls.")
    ap.add_argument("--composition", action="store_true", help="Run Dimension 2 (mixed strategy-composition experiments).")
    ap.add_argument("--comp-repeats", type=int, default=config.COMPOSITION_REPEATS, help="Repeats per occupancy for Dimension 2.")
    args = ap.parse_args()

    if args.composition:
        run_composition_experiments(args)
    else:
        run_core_experiments(args)


if __name__ == "__main__":
    main()
