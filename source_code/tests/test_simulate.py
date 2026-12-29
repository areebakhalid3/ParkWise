"""Tests for the interactive single-run simulation."""
import csv
import hashlib
import os
import statistics
import sys

import pytest

SOURCE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(SOURCE_DIR)
sys.path.insert(0, SOURCE_DIR)

import config
from decide import QuotaStop
from lot import BY_ID, walk_distance, make_scenario
from simulate import run_simulation, SimulationError, INTERACTIVE_STRATEGIES, run_composition, COMPOSITION_LABELS

STRATEGIES = ["nearest", "first_available", "entrance"]


def test_reproducible():
    assert run_simulation(0.6, "nearest", 12, 2026) == run_simulation(0.6, "nearest", 12, 2026)
    assert run_simulation(0.6, "nearest", 12, 1)["initial_occupied"] != \
        run_simulation(0.6, "nearest", 12, 2)["initial_occupied"]


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("occupancy,free", [(0.3, 42), (0.6, 24), (0.9, 6)])
@pytest.mark.parametrize("n_cars", [12, 60])
def test_run_is_valid(strategy, occupancy, free, n_cars):
    r = run_simulation(occupancy, strategy, n_cars, 2026)
    used = [d["space"] for d in r["decisions"] if d["parked"]]
    assert r["initial_available"] == free and len(r["initial_occupied"]) == 60 - free
    assert len(used) == len(set(used)) == r["parked"] == min(n_cars, free)
    assert not set(used) & set(r["initial_occupied"])
    assert r["unable"] == n_cars - r["parked"] == sum(d["space"] is None for d in r["decisions"])
    assert r["final_occupancy"] == pytest.approx((60 - free + len(used)) / 60)

    _, cars = make_scenario(occupancy, 0, n_cars, 2026)
    walks = [walk_distance(BY_ID[d["space"]], c) for d, c in zip(r["decisions"], cars) if d["parked"]]
    assert r["mean_walk"] == pytest.approx(statistics.mean(walks))
    occupied = set(used) | set(r["initial_occupied"])
    loads = {s: sum(x.startswith(s) for x in occupied) for s in "ABCD"}
    assert r["final_load"] == loads
    assert r["section_imbalance"] == pytest.approx(statistics.pstdev(v / 15 for v in loads.values()))


@pytest.mark.parametrize("args", [
    (0.5, "nearest", 12, 1), (0.3, "random", 12, 1), (0.3, "nearest", 0, 1),
    (0.3, "nearest", 61, 1), (0.3, "nearest", 1.5, 1), (0.3, "nearest", 12, -1),
])
def test_invalid_input(args):
    with pytest.raises(ValueError):
        run_simulation(*args)


def _hashes():
    out = {}
    for folder, _, files in os.walk(os.path.join(ROOT, "experiment_results")):
        for name in files:
            with open(os.path.join(folder, name), "rb") as f:
                out[os.path.join(folder, name)] = hashlib.sha256(f.read()).hexdigest()
    return out


def test_dashboard_page_runs_and_leaves_results_unchanged():
    from streamlit.testing.v1 import AppTest

    before = _hashes()
    app = AppTest.from_file(os.path.join(ROOT, "dashboard", "app.py"), default_timeout=60).run()
    app.sidebar.radio[0].set_value("03  Run Simulation").run()
    app.selectbox[0].set_value(0.9).run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Parked"] == "6" and metrics["Unable to park"] == "6"
    assert before and _hashes() == before


class FakeWrapper:
    """Stands in for LLMDecisionMakers: replays answers, else picks the first free space."""
    def __init__(self, answers=(), error=None):
        self.answers, self.error = list(answers), error
        self.calls, self.log = 0, []

    def _answer(self, lot, feedback, memory):
        if self.error:
            raise self.error
        self.calls += 1
        self.log.append((set(lot.occupied), feedback, memory, list(memory.assignments) if memory else None))
        text = self.answers.pop(0) if self.answers else '{"space": "%s"}' % lot.free()[0].id
        return text, 0.5, None

    def driver_choice(self, lot, car, feedback=""):
        return self._answer(lot, feedback, None)

    def manager_choice(self, lot, car, history, feedback="", memory=None):
        return self._answer(lot, feedback, memory)


def use_fake(monkeypatch, fake):
    import llm_agents
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(llm_agents, "LLMDecisionMakers", lambda **kwargs: fake)
    return fake


@pytest.mark.parametrize("strategy", ["llm_selfish", "llm_manager"])
def test_llm_sequential_and_full_lot(monkeypatch, strategy):
    fake = use_fake(monkeypatch, FakeWrapper())
    before = _hashes()
    r = run_simulation(0.9, strategy, 12, 2026)
    assert r["parked"] == 6 and r["unable"] == 6 and fake.calls == 6
    assert r["llm"] == {"calls": 6, "total_latency": 3.0, "avg_latency": 0.5}
    spaces = [d["space"] for d in r["decisions"][:6]]
    assert len(set(spaces)) == 6 and not set(spaces) & set(r["initial_occupied"])
    for i, (occupied, _, memory, remembered) in enumerate(fake.log):
        assert occupied == set(r["initial_occupied"]) | set(spaces[:i])
        if strategy == "llm_manager":
            assert memory is fake.log[0][2] and remembered == spaces[:i]
    if strategy == "llm_manager":
        assert fake.log[0][2].assignments == spaces
    assert _hashes() == before


@pytest.mark.parametrize("bad", ["no idea", '{"space": "Z99"}', "occupied"])
def test_retry_then_success_or_failure(monkeypatch, bad):
    if bad == "occupied":
        bad = sorted(make_scenario(0.6, 0, 1, 2026)[0].occupied)[0]
    fake = use_fake(monkeypatch, FakeWrapper([bad]))
    r = run_simulation(0.6, "llm_selfish", 1, 2026)
    assert r["decisions"][0]["attempts"] == 2 and "not a free space" in fake.log[1][1]
    fake = use_fake(monkeypatch, FakeWrapper([bad, bad]))
    with pytest.raises(SimulationError):
        run_simulation(0.6, "llm_selfish", 3, 2026)
    assert fake.calls == 2


@pytest.mark.parametrize("error", [QuotaStop("Daily quota reached"), QuotaStop("API failed"),
                                   RuntimeError("crew broke test-key")])
def test_api_failures(monkeypatch, error):
    use_fake(monkeypatch, FakeWrapper(error=error))
    with pytest.raises(SimulationError) as info:
        run_simulation(0.3, "llm_manager", 3, 2026)
    assert "test-key" not in str(info.value)


def test_missing_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(SimulationError, match="GEMINI_API_KEY"):
        run_simulation(0.3, "llm_selfish", 1, 2026)
    assert run_simulation(0.3, "nearest", 1, 2026)["parked"] == 1


@pytest.mark.parametrize("strategy", ["llm_selfish", "llm_manager"])
def test_real_crewai_wiring_with_fake_model(monkeypatch, strategy):
    import llm_agents
    real = llm_agents.LLMDecisionMakers
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(llm_agents, "LLMDecisionMakers", lambda **kwargs: real(fake=True))
    assert run_simulation(0.9, strategy, 7, 2026)["parked"] == 6


@pytest.mark.parametrize("strategy", list(INTERACTIVE_STRATEGIES))
def test_dashboard_offers_all_strategies(monkeypatch, strategy):
    from streamlit.testing.v1 import AppTest

    use_fake(monkeypatch, FakeWrapper())
    app = AppTest.from_file(os.path.join(ROOT, "dashboard", "app.py"), default_timeout=60).run()
    app.sidebar.radio[0].set_value("03  Run Simulation").run()
    assert len(app.selectbox[1].options) == 5
    app.selectbox[1].set_value(strategy).run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert {m.label: m.value for m in app.metric}["Parked"] == "12"


@pytest.mark.parametrize("composition", list(COMPOSITION_LABELS))
@pytest.mark.parametrize("occupancy", [0.3, 0.6, 0.9])
def test_composition_matches_research_data(composition, occupancy):
    path = os.path.join(ROOT, "experiment_results", "real", "strategy_composition_decisions.csv")
    with open(path, newline="", encoding="utf-8") as f:
        saved = [r for r in csv.DictReader(f) if r["composition"] == composition
                 and float(r["occupancy"]) == occupancy and r["repeat"] == "0"]
    r = run_composition(occupancy, composition, 2026)
    assert [(d["strategy"], d["space"] or "") for d in r["decisions"]] == \
        [(x["strategy"], x["chosen"]) for x in saved]
    counts = {k: sum(d["strategy"] == k for d in r["decisions"]) for k in STRATEGIES}
    assert counts == config.STRATEGY_COMPOSITIONS[composition]
    assert r["unable"] == (6 if occupancy == 0.9 else 0)


def test_animation_follows_decisions():
    sys.path.insert(0, os.path.join(ROOT, "dashboard"))
    from animation import build_animation

    r = run_composition(0.9, "comp_33N_33F_33E", 7)
    fig = build_animation(r)
    assert len(fig.frames) == 1 + 2 * len(r["decisions"])
    final = dict(zip(fig.frames[-1].data[0].hovertext, fig.frames[-1].data[0].text))
    assert {k: v for k, v in final.items() if v} == \
        {d["space"]: str(d["car_id"]) for d in r["decisions"] if d["parked"]}


@pytest.mark.parametrize("args", [(0.5, "comp_100_first", 1), (0.3, "bad", 1), (0.3, "comp_100_first", -1)])
def test_invalid_composition_input(args):
    with pytest.raises(ValueError):
        run_composition(*args)


def test_dashboard_composition_mode():
    from streamlit.testing.v1 import AppTest

    before = _hashes()
    app = AppTest.from_file(os.path.join(ROOT, "dashboard", "app.py"), default_timeout=60).run()
    for page in app.sidebar.radio[0].options:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, page
    app.sidebar.radio[0].set_value("03  Run Simulation").run()
    next(r for r in app.radio if r.label == "Simulation mode").set_value("Dimension 2 · Strategy composition").run()
    for composition in COMPOSITION_LABELS:
        app.selectbox[1].set_value(composition).run()
        app.button[0].click().run()
        assert not app.exception and not app.error
        assert {m.label: m.value for m in app.metric}["Parked"] == "12"
    assert _hashes() == before


@pytest.mark.parametrize("occupancy", [0.3, 0.6, 0.9])
def test_view_states_match_simulation(occupancy):
    sys.path.insert(0, os.path.join(ROOT, "dashboard"))
    from parking_view import payload

    r = run_simulation(occupancy, "entrance", 12, 2026)
    data = payload(r["initial_occupied"], r["decisions"])
    assert [c["space"] for c in data["cars"]] == [d["space"] for d in r["decisions"]]
    last = data["states"][-1]
    assert last["parked"] == r["parked"] and last["loads"] == r["final_load"]
    assert last["pct"] == pytest.approx(r["final_occupancy"])
    assert last["imbalance"] == pytest.approx(r["section_imbalance"])


def test_comparison_averages_match_saved_summary():
    sys.path.insert(0, os.path.join(ROOT, "dashboard"))
    import pandas as pd
    from views import saved_runs

    summary = pd.read_csv(os.path.join(str(config.RESULTS_DIR), "summary.csv"))
    for key, run in saved_runs(1, 0.6).items():
        row = summary[(summary.condition == key) & (summary.occupancy == 0.6)].iloc[0]
        assert run["walk"] == pytest.approx(row.mean_walk, abs=1e-3)
        assert run["imb"] == pytest.approx(row.section_imbalance, abs=1e-3)
