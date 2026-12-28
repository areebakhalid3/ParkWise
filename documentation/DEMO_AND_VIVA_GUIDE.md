# ParkWise — Live Demonstration & Viva Guide (Two-Student Team)

## 1. Quick Setup Before Class
```bash
# Activate virtual environment
source .venv/bin/activate          # Windows: venv\Scripts\activate

# Verify dependencies & run unit tests (takes ~3 seconds)
pytest -v tests/test_parkwise.py

# Launch the interactive results dashboard
streamlit run dashboard/app.py
```

---

## 2. Five-Minute Instructor Demo Script

1. **Open the Architecture Diagram (`architecture/ParkWise_Architecture_v5.png`)**
   - Point out that ParkWise uses a **centralized** architecture: `run_experiments.py` coordinates everything so no two agents can double-book a space.
   - Highlight the **two experimental dimensions**:
     - Dimension 1: Deterministic baselines vs **CrewAI + Gemini** (`Driver Agent`, `Lot Manager Agent`).
     - Dimension 2: 7 **homogeneous & mixed strategy compositions** (directly answering the literature gap).
2. **Show Agent Implementation (`llm_agents.py`)**
   - Walk through `Driver` and `Lot Manager` definitions: `role`, `goal`, `backstory`, `Task`, `LotMemory` (assignment history), and CrewAI `BaseTool`s (`LotViewTool`, `AssignmentHistoryTool`, `SpaceDistanceTool`).
   - Show `parse_space()` and the 1-retry validation gate inside `run_experiments.py`.
3. **Run a Safe Live Practice Test (No Quota Risk)**
   ```bash
   python run_experiments.py --mock --repeats 3
   python analyze.py --mock
   ```
   - Explain why `results_mock/` is strictly isolated from `results/` so mock data can never contaminate real research claims.
   - *(Optional if internet + Gemini quota available)*: show 1–2 real calls with `python run_experiments.py --repeats 1 --max-calls 4`.
4. **Show Real Results in the Dashboard (`dashboard/app.py`)**
   - Start at **Overview**: show `REAL EXPERIMENT DATA` badge, 36 Dim 1 runs (`gemini-3.5-flash-lite`, 100% valid answers) + 630 Dim 2 runs.
   - Open **Occupancy Analysis** at **90%**: show the arrival-step trajectory chart explaining why final imbalance hits `0.000` at car 6 while step imbalance preserves dynamics.
   - Open **Individual vs Collective**: show how mixed populations including entrance-oriented drivers (`50% Nearest / 50% Entrance` = `0.103` imbalance; `33/33/33` = `0.121`) outperform ALL three homogeneous strategies (`100% First` = `0.210`, `100% Nearest` = `0.161`, `100% Entrance` = `0.142`) at 30% occupancy!
   - Open **Statistical Results**: point out Holm-Bonferroni (`69/108` significant in Dim 2) and honestly note the `n = 3` small-sample caveat in Dim 1.
   - Switch sidebar to **Mock Practice** briefly to prove real and mock datasets are never mixed.

---

## 3. Likely Viva Questions & Strong Technical Answers

**Q1: Why did you drop NetLogo and n8n?**  
The instructor requested a working multi-agent AI system with genuine LLM API integration. Replacing NetLogo + n8n with Python + CrewAI + Gemini kept the simulation reproducible and paired while giving real LLM agents distinct roles, memory, tasks, and tools in one clean codebase.

**Q2: What type of multi-agent architecture is this, and why?**  
**Centralized.** One Python controller (`run_experiments.py`) owns the lot state, enforces free-space validation, logs decisions atomically, and dispatches tasks to CrewAI agents. This prevents race conditions, ensures fair pairing across runs, and makes the system easy to reproduce and debug.

**Q3: Do the agents really use Gemini, or are decisions hardcoded?**  
In Dimension 1 (`llm_selfish`, `llm_manager`), every decision calls `gemini-3.5-flash-lite` through CrewAI (180 valid parked decisions recorded in `results/decisions.csv`, 0 invalid). Notably, the selfish Driver Agent achieved 97.2%–100% preference satisfaction—far above fixed rules (38.9%–88.9%)—confirming real preference reasoning. Dimension 2 explicitly uses deterministic rules so we can run 30 paired repeats per mix cleanly within free-tier API limits.

**Q4: How do your agents demonstrate tools and memory?**  
We implemented `LotViewTool`, `AssignmentHistoryTool`, and `SpaceDistanceTool` as genuine CrewAI `BaseTool` classes, and `LotMemory` as the Lot Manager's run-level assignment history. During batch runs, the controller injects those tool outputs deterministically to keep cost at 1 API call per car (respecting Gemini's 15 RPM free-tier limit). Autonomous ReAct tool calls can be enabled with `--demo-tools`.

**Q5: Why is final section imbalance 0.000 at 90% occupancy?**  
At 90% occupancy, 54 of 60 spaces are already occupied, leaving only 6 free spaces for 12 arriving cars. Every condition fills all remaining spaces by car 6, so final fill rate is 100% across all four sections (`std = 0.0`). To keep 90% scientifically informative, we added **mean step-by-step section imbalance** and arrival trajectories tracking imbalance before the lot fills.

**Q6: Why didn't Dimension 1 tests survive Bonferroni correction?**  
Dimension 1 has `n = 3` paired repeats per occupancy level. With `n = 3`, statistical power is low (the smallest possible two-sided Wilcoxon p-value is `2 / 2^3 = 0.25`), and Bonferroni multiplies raw p-values by 60–75 tests. We report raw p-values, corrected p-values, CIs, and effect sizes honestly rather than claiming unsupported significance—and complement Dimension 1 with `n = 30` paired repeats in Dimension 2 (where 69/108 tests survive Holm-Bonferroni).

**Q7: Why was there a 757.65 s latency spike in `results/decisions.csv`?**  
One single call (`llm_manager`, `occ=0.3`, `rep=2`, `car=4`) took `757.653 s`, likely due to host sleep or retry backoff. We never deleted it; instead we report both raw mean latency and robust median latency (`0.891–1.767 s`).
