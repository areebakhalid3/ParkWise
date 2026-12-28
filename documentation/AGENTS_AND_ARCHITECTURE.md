# ParkWise — Multi-Agent System & Architecture Documentation

## 1. Architecture Style: Centralized

ParkWise uses a **centralized** multi-agent architecture. A single Python Experiment Controller (`run_experiments.py`) owns:
- Scenario generation and parking-lot state (`lot.py`)
- Sequential vehicle arrivals
- Dispatch to either deterministic rules (`decide.py`) or CrewAI + Gemini agents (`llm_agents.py`)
- Output validation (free-space verification, one retry, `invalid` / `lot_full` accounting)
- Atomic persistence to CSV (`results/` vs isolated `results_mock/`)
- Statistical computation (`analyze.py`) and report-agent invocation (`report_agents.py`)

Agents never mutate the parking lot directly and never communicate peer-to-peer; all interactions flow through the centralized controller. This guarantees deterministic pairing, prevents race conditions or double-parking, and enables fair experimental comparison across conditions.

See `architecture/ParkWise_Architecture_v5.png` (and `.svg`).

---

## 2. CrewAI Agent Audit (Honest Capability Matrix)

Every agent explicitly defines its **role**, **goal**, **backstory**, **task**, **communication channel**, **memory/knowledge base**, and **tools**.

### 2.1 Driver Agent (`llm_agents.py` → `self.driver`)
- **Role / Goal:** `Driver` — choose the single best free parking space for the driver's own preference (`destination`, `entrance`, `quiet`, or `any`).
- **Backstory:** Arriving driver at a busy car park seeking minimal personal inconvenience. Also supports `STRATEGY_BACKSTORIES` for `nearest`, `first_available`, and `entrance` personas.
- **Task:** Select one free space ID and return JSON `{"space": "B07"}` (`expected_output='JSON with one key "space"'`).
- **Communication:** Receives structured task prompt from the Python controller; returns raw JSON response string parsed by `parse_space()`.
- **Memory / Knowledge Base:** Stateless across cars (models independent selfish drivers); receives its own preference, destination door, and live lot snapshot per arrival.
- **Tools:** Registered CrewAI `BaseTool` instances: `LotViewTool` and `SpaceDistanceTool`.
- **Invalid-answer handling:** If the returned ID is unparseable or occupied, the controller sends feedback and performs **one retry**. A second invalid response marks the car `reason="invalid"` (not parked).
- **Important Quota Note:** In batch experiments (`use_tool_calls=False`, default), the controller runs `format_lot_view()` deterministically and injects the snapshot into the prompt so each car uses **1 Gemini API call** instead of 2–3 ReAct tool calls. Autonomous CrewAI tool invocation is enabled with `--demo-tools` for live demonstrations.

### 2.2 Lot Manager Agent (`llm_agents.py` → `self.manager`)
- **Role / Goal:** `Lot Manager` — assign each arriving car a free space to keep all four sections balanced while respecting the driver's preference as far as possible.
- **Backstory:** Experienced parking supervisor who sees the entire lot and understands how crowding slows everyone down.
- **Task:** Assign one free space ID as JSON `{"space": "B07"}` considering both the driver preference and prior assignments in the run.
- **Communication:** Receives arriving car preference, current lot snapshot, and memory summary from the controller; returns JSON assignment validated by the controller.
- **Memory / Knowledge Base:** Genuine Python-backed `LotMemory` dataclass storing every assigned space ID, section, and preference served during the current simulation run (formatted via `memory.summary()`).
- **Tools:** Registered CrewAI `BaseTool` instances: `LotViewTool`, `AssignmentHistoryTool`, and `SpaceDistanceTool`.
- **Avoiding occupied spaces:** Only free spaces are listed in the lot snapshot, and the controller enforces `pick in free_ids` before calling `lot.park(pick)`.

### 2.3 Research Analyst Agent (`report_agents.py` → `analyst`)
- **Role / Goal:** `Research Analyst` — interpret computed statistics across Dimension 1 and Dimension 2 accurately without inventing numbers.
- **Backstory:** Rigorous quantitative researcher reporting effect sizes, CIs, and multiple-comparison corrections honestly.
- **Task:** Produce 8–12 verified bullet findings from the exact CSV tables emitted by `analyze.py`.
- **Communication:** Runs first in a `Process.sequential` CrewAI crew; passes its output to the Report Writer task via `context=[t1]`.
- **Memory / Knowledge Base:** Grounded solely in the computed CSV tables (`summary.csv`, `paired_tests.csv`, `strategy_summary.csv`, `strategy_paired_tests.csv`).
- **Tools:** `NumberLookupTool` (`verify_number_tool`) defined alongside a programmatic post-generation guard (`verify_report_numbers()`), which checks every decimal claim in the final report against the CSV source text and writes `report_verification.json`.

### 2.4 Report Writer Agent (`report_agents.py` → `writer`)
- **Role / Goal:** `Report Writer` — draft a ~500-word academic Markdown Results section strictly from verified findings.
- **Backstory:** Technical writer who separates deterministic strategy-composition findings from LLM agent findings and discloses limitations transparently.
- **Task:** Transform the Analyst's bullet findings into clean Markdown prose, explicitly stating the synthetic lot design and single LLM model (`gemini-3.5-flash-lite`).
- **Communication:** Consumes Research Analyst output via CrewAI task context (`context=[t1]`).
- **Verification:** Programmatically checked by `verify_report_numbers()`, emitting `unknown_numbers` if any decimal cannot be traced to the source CSVs.

---

## 3. Experimental Methodology (Two Distinct Dimensions)

| Dimension | Conditions / Compositions | Decision Mechanism | Repeats | Output File |
|---|---|---|---|---|
| **Dimension 1: AI vs Rule Baselines** | `nearest`, `first_available`, `llm_selfish`, `llm_manager` | Deterministic rules + CrewAI (`gemini-3.5-flash-lite`) | 3 (real, 432 rows) | `results/decisions.csv` |
| **Dimension 2: Strategy Composition (Literature Gap)** | 3 homogeneous (`100% N`, `100% F`, `100% E`), 3 pairwise (`50/50`), 1 balanced (`33/33/33`) | Deterministic rule strategies (shuffled paired order) | 30 (7,560 rows) | `results/strategy_composition_decisions.csv` |

Both dimensions reuse the same base seed (`2026`), 60-space lot geometry, occupancy levels (`30%`, `60%`, `90%`), and 12 arriving vehicles per run.
