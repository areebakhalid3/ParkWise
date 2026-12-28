# ParkWise — Technical Audit Report

**Audit Date:** December 28, 2026  
**Original Backup Location:** `parkwise_backup_original/` (untouched copy of the Google Drive folder)

---

## 1. Original Project Status (Before Modifications)

Contrary to the earlier handoff note stating that the real Gemini run had stopped partway through, inspection of the downloaded Google Drive folder revealed:

| Component | Original Status | Evidence |
|---|---|---|
| Core simulation (`config.py`, `lot.py`, `decide.py`) | Working | 60-space lot (A–D, 3×5), Manhattan distances, deterministic `make_scenario()` |
| CrewAI + Gemini agents (`llm_agents.py`) | Working | Driver and Lot Manager agents defined using `gemini-3.5-flash-lite` |
| Experiment runner (`run_experiments.py`) | Working | Saved `results/decisions.csv` with **432 real Gemini-backed rows** (`mock=False`, 3 repeats × 3 occupancies × 4 conditions × 12 cars) |
| Real Gemini data integrity | Verified (0 mismatches) | All 360 parkable cars parked on attempt 1 (`reason=ok`), 72 overflow cars marked `lot_full`, 0 duplicate spaces, 0 geometry/distance mismatches |
| Statistical analysis (`analyze.py`) | Working (basic) | Computed means, 95% CI, paired t-test, Wilcoxon, Bonferroni on Dim 1 |
| Mock pipeline (`results_mock/`) | Working | 432 mock rows, summary/paired CSVs, 2 figures |
| Report writer (`report_agents.py`) | Implemented, not run on real data | No `results/report.md` existed |
| Mixed strategy-composition experiments | **Missing** | Critical research-gap mismatch against the literature review |
| Genuine CrewAI `@tool` / `BaseTool` & memory classes | **Prompt-only** | Lot view & history were concatenated strings, not registered tools or structured memory |
| Web results dashboard | **Missing** | No interactive dashboard existed |
| Architecture diagram & paper docs | **Outdated** | Still referenced dropped NetLogo + n8n architecture |

---

## 2. Problems, Bugs & Data Anomalies Identified

1. **Research-gap mismatch (Major):** The literature review frames the gap around *mixing different space-selection strategies (nearest, first-available, entrance-oriented) within one parking lot across occupancy levels*. The original code only compared 4 standalone conditions (`nearest`, `first_available`, `llm_selfish`, `llm_manager`) and lacked homogeneous vs mixed population compositions.
2. **90% occupancy floor effect (Methodological):** With 54 of 60 spaces occupied initially and 12 arriving cars, the lot fills completely at car 6 in every condition. Final `section_imbalance` collapses to `0.000` and `total_drive` becomes identical (`111.333` in Dim 1; `102.167` in Dim 2).
3. **Real CSV latency outlier (Data quality):** In `results/decisions.csv`, one single API call recorded `latency_s = 757.653` s (`llm_manager`, `occupancy=0.3`, `repeat=2`, `car_id=4`)—likely a transient retry backoff or host sleep event. This inflates raw mean latency at 30% occupancy from ~1.5 s to `22.542 s`. **Preserved transparently; never silently deleted.**
4. **Cumulative `tokens` column (Instrumentation bug):** Original `llm_agents.py` saved CrewAI's cumulative `crew.usage_metrics.total_tokens` across an agent's lifetime, resetting whenever the script was restarted. Raw token values in the original 432 rows should not be averaged as per-call token usage.
5. **Non-atomic CSV rewrite & schema rigidity (Reliability bug):** `load_done()` rewrote `decisions.csv` directly in place with fixed `FIELDS`. A crash mid-write could corrupt saved results, and adding columns would raise `ValueError`.
6. **Missing statistical depth:** `analyze.py` lacked effect sizes (Cohen's `d_z`), Holm-Bonferroni correction, paired-difference CIs, Shapiro-Wilk normality checks, small-sample Wilcoxon minimum p-value annotation (`p_min = 0.25` for `n = 3`), and arrival-step imbalance metrics.
7. **Tools & memory only described in prompts:** `lot_view()` was described as a "lot view tool" in comments, not implemented as a CrewAI `BaseTool`, and assignment history was a plain Python list rather than a structured `LotMemory` object.
8. **Missing `.env.example` safety knobs:** Original `.env.example` omitted `CALL_DELAY`, `API_RETRIES`, and `CREWAI_TRACING_ENABLED=false`.

---

## 3. Changes Made & Files Modified

| File | Changes Made | Why |
|---|---|---|
| `config.py` | Added `STRATEGY_COMPOSITIONS` (7 mixes), `COMPOSITION_REPEATS=30`, `CALL_DELAY=4.0`, `LATENCY_OUTLIER_THRESHOLD_S=30.0`, `CREWAI_TRACING_ENABLED=false`, readable labels | Addresses research gap; aligns rate limiting with 15 RPM free tier |
| `lot.py` | Added `park()` validation, `section_fill_rates()`, `section_imbalance()`, `utilisation()`, `make_composition_scenario()` (paired, deterministic shuffle) | Eliminates silent double-parking; enables reproducible mixed-strategy experiments |
| `decide.py` | Added `rule_entrance()`, `choose_by_strategy()`, empty-lot `None` guards, strict case-insensitive `parse_space()` (`01–15` bounds) | Supports entrance-oriented strategy and catches malformed space IDs |
| `llm_agents.py` | Added `LotMemory`, `LotViewTool`, `AssignmentHistoryTool`, `SpaceDistanceTool`, `STRATEGY_BACKSTORIES`, per-call delta token tracking, monotonic rate-limit spacer, jittered exponential backoff | Genuine CrewAI tools/memory; fixes cumulative token bug; hardens API reliability |
| `run_experiments.py` | Atomic `_atomic_write_csv()`, schema-safe `load_done()`, Dim 2 `--composition` mode saving to `strategy_composition_decisions.csv`, metadata JSON sidecars, `step_imbalance` logging | Protects existing 432 real Gemini rows (verified untouched via SHA-256) |
| `analyze.py` | Added `mean_step_imbalance`, `pre_full_imbalance`, `success_rate`, `mean_entrance_dist`, `median_latency`, outlier flagging, Cohen's `d_z`, Holm-Bonferroni, within-mix equity breakdown, 6 publication figures | Recovers signal at 90% occupancy; delivers rigorous reproducible statistics |
| `report_agents.py` | Added `NumberLookupTool`, Dim 2 table context, `report_verification.json` audit output, `--fake`/`--mock` isolation | Prevents unverified numbers in LLM-generated prose |
| `tests/test_parkwise.py` | Added 25 pytest unit and real-data integrity tests | Verifies geometry, parsing, memory/tools, resume safety, stats, and real CSV |
| `dashboard/app.py` | Built minimal 7-section Streamlit + Plotly results dashboard with strict real/mock separation and interactive 60-space lot map | Enables visual inspection and demonstration without reading raw CSVs |
| `architecture/` | Generated `ParkWise_Architecture_v5.png` & `.svg` reflecting actual CrewAI + Gemini + Python architecture | Replaces outdated NetLogo + n8n diagram |
| `requirements.txt`, `.env.example` | Added `python-dotenv`, `streamlit`, `plotly`, `pytest`, `pillow`; documented safe rate-limit env vars | Complete reproducible environment without exposing secrets |

---

## 4. Verification of Original Real Gemini Data Preservation

- Original `results/decisions.csv` SHA-256: `c846b416eeb504c5cadf0c944d4f71589fa66ec2a9f98aba15fbccfef215f947`
- Post-upgrade `results/decisions.csv` SHA-256: `c846b416eeb504c5cadf0c944d4f71589fa66ec2a9f98aba15fbccfef215f947` (**byte-for-byte identical**, 432 real rows preserved).
- Deterministic strategy-composition dataset (`results/strategy_composition_decisions.csv`) is stored separately (7,560 rows, `decision_source=strategy_composition_rule`).
