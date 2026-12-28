# ParkWise — Testing Evidence & Verification Log

**Date:** December 28, 2026  
**Environment:** Linux VM, Python 3.12.16, `crewai 1.15.56`, `google-genai 1.65.0`, `pandas 3.1.2`, `scipy 1.18.1`, `streamlit 1.69.0`, `plotly 7.3.0`, `pytest 9.2.0`.

---

## Stage A — Environment Validation
- Virtual environment created at `/home/antigravity/.venv_parkwise`.
- All required packages (`crewai[google-genai]`, `python-dotenv`, `numpy`, `pandas`, `scipy`, `matplotlib`, `streamlit`, `plotly`, `pytest`, `pillow`) installed cleanly.
- Verified import: `crewai ok: 1.15.56`.
- `GEMINI_API_KEY` is NOT stored inside this repository or VM environment (`GEMINI_API_KEY set: False`). No secrets were exposed or committed.

---

## Stage B — Unit & Integrity Testing (`pytest`)
Command: `pytest -v tests/test_parkwise.py`  
Result: **25 passed in 2.74s (0 failed)**

Covered behaviors:
- Lot geometry: 60 total spaces, 15 per section (A–D), Manhattan distance exactness.
- Availability & error checks: occupied-space rejection, unknown ID rejection, imbalance bounds (`0.0` empty/full).
- Scenario reproducibility: paired equality for `(occupancy, repeat, base_seed)`, invalid input exceptions.
- Strategy compositions: exact quotas (`12/0/0`, `6/6/0`, `4/4/4`), deterministic shuffle reproducibility.
- Rule strategies: `rule_nearest`, `rule_first_available`, `rule_entrance`, empty-lot `None` safety.
- Response parser: JSON, lowercase, prose, boundary (`A01`, `A15`), out-of-range (`A00`, `A16`, `E01`), empty/`None`.
- Agent memory & tools: `LotMemory`, `LotViewTool`, `AssignmentHistoryTool`, `SpaceDistanceTool`.
- Resumability: atomic `load_done()` partial-run trimming & legacy 17-column schema preservation.
- Statistics: `ci95`, `holm_bonferroni`.
- Real dataset integrity: all **432 real Gemini rows** in `results/decisions.csv` verified with **0 mismatches**, 0 duplicates, `mock=False`.

---

## Stage C — Mock Integration & CrewAI Wiring Tests
1. **Mock Dimension 1 (`--mock --repeats 3`):** Passed idempotently (36 complete runs already in `results_mock/decisions.csv`, 0 rows duplicated).
2. **Mock Dimension 2 (`--mock --composition --comp-repeats 5`):** Added 1,260 rows (105 runs) cleanly to `results_mock/strategy_composition_decisions.csv`.
3. **CrewAI FakeLLM Wiring Test (`LLMDecisionMakers(fake=True)`):** Executed 8 sequential CrewAI calls (4 Driver + 4 Lot Manager with `LotMemory`) — all returned valid free space IDs, memory tracked `Assigned spaces (4): A02, A03, A04, A05 | Manager assignments per section: A=4, B=0, C=0, D=0`.
4. **Mock Analysis (`analyze.py --mock`):** Generated `run_level.csv`, `summary.csv`, `paired_tests.csv`, `strategy_*.csv`, `analysis_meta.json`, and 6 PNG figures in `results_mock/`.
5. **Report Agents Wiring (`report_agents.py --fake`):** Executed sequential Research Analyst → Report Writer CrewAI pipeline and saved `results_mock/report.md` and `report_verification.json` cleanly.

---

## Stage D — Real Gemini Integration Evidence
- **Previously executed real Gemini dataset (preserved untouched from Drive):** `results/decisions.csv`
  - Model: `gemini-3.5-flash-lite`
  - Scope: 3 repeats × 3 occupancies (30%, 60%, 90%) × 4 conditions × 12 cars = **432 rows** (216 LLM rows: 180 parkable, 36 `lot_full` at 90% occupancy).
  - Valid-answer rate: **100.0% (180/180)** on attempt 1 (`reason=ok`, `attempts=1`).
  - SHA-256 unchanged before and after all upgrades: `c846b416eeb504c5cadf0c944d4f71589fa66ec2a9f98aba15fbccfef215f947`.
- **Latency outlier disclosed transparently:** 1 call (`llm_manager`, `occ=0.3`, `rep=2`, `car=4`) recorded `757.653 s`. Median latencies remain fast (`0.891–1.767 s`).
- **Live Gemini API re-execution in this VM:** Not executed here because no `GEMINI_API_KEY` is configured in the remote sandbox. To extend to 5 repeats or run `report_agents.py` with live Gemini prose, set `GEMINI_API_KEY` locally in `.env` and run `python run_experiments.py --repeats 5` followed by `python analyze.py` and `python report_agents.py`.

---

## Stage E — Dimension 2 Strategy-Composition Execution
- Command: `python run_experiments.py --composition --comp-repeats 30`
- Completed: **630 paired runs (7,560 decisions)** across 7 compositions × 3 occupancies × 30 repeats.
- Output: `results/strategy_composition_decisions.csv` (`decision_source=strategy_composition_rule`).

---

## Stage F — Real Statistical Analysis & Figures
- Command: `python analyze.py`
- Generated in `results/`: `run_level.csv`, `step_trajectory.csv`, `summary.csv`, `paired_tests.csv`, `strategy_run_level.csv`, `strategy_trajectory.csv`, `strategy_summary.csv`, `strategy_paired_tests.csv`, `strategy_within_mix.csv`, `analysis_meta.json`, and 6 visually inspected PNG figures (`comparison.png`, `llm_reliability.png`, `occupancy_dynamics.png`, `strategy_composition.png`, `individual_vs_collective.png`, `within_mix_equity.png`).
- **Dimension 1 summary:** 36 runs analyzed; 78 valid paired tests, **30 raw `p < 0.05`**, **0 Holm-Bonferroni `p < 0.05`**, **0 Bonferroni `p < 0.05`** (smallest raw `p = 0.0009`: `first_available` vs `llm_selfish` on `total_drive` at 30%, `p_bonf = 0.0704`, `p_holm = 0.0704`; second smallest `p = 0.0012`: `nearest` vs `first_available` on `mean_walk` at 60%, `p_bonf = 0.0897`, `p_holm = 0.0886`).
- **Dimension 2 summary:** 630 runs analyzed; 108 valid paired tests, **79 raw `p < 0.05`**, **69 Holm-Bonferroni `p < 0.05`**, **68 Bonferroni `p < 0.05`**.

---

## Stage G — Web Dashboard Verification
- Launched with `streamlit run dashboard/app.py --server.port 8501 --server.headless true`.
- Tested across all 7 sections (`Overview`, `Strategy Comparison`, `Occupancy Analysis`, `Individual vs Collective`, `Statistical Results`, `Experiment Details`, `Data Access`) and both data sources (`results/` vs `results_mock/`).
- Confirmed exact KPI parity with CSVs: Real (`36` Dim 1 runs, `630` Dim 2 runs, `100.0%` valid LLM rate, `78` valid Dim 1 tests / `108` valid Dim 2 tests, `69` Holm significant in Dim 2) vs Mock (`36` Dim 1 runs, `105` Dim 2 runs).
- **Bugs found & fixed during QA:**
  - Top padding clipped `REAL EXPERIMENT DATA` / `MOCK PRACTICE DATA` badge → increased `padding-top` to `3.4rem`.
  - Plotly horizontal legends overlapped chart titles → moved legends below x-axis (`y=-0.20`) with generous margins.
  - Narrow 60-space parking lot map overlapped labels → expanded map to full width with staggered West/Main/East door labels.
  - Shortened Overview bar chart title and x-axis label to eliminate right-edge truncation.
  - Replaced deprecated `use_container_width=True` with `width="stretch"`.
- **Environment note:** In the remote browser sandbox, Streamlit 1.69 lazy-loaded `/static/js/*.js` widget chunks (`Multiselect`, `Selectbox`, `Slider`, `DownloadButton`) returned HTTP 403 due to sandbox proxy restrictions on dynamic ES imports. Those widgets render normally on local desktop browsers via `streamlit run dashboard/app.py`, and an additional self-contained HTML interactive report (`dashboard/ParkWise_Interactive_Report.html`) is included as a zero-server alternative.
