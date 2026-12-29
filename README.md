# ParkWise

### An Agent-Based Study of Individual Parking Decisions and Collective Parking Efficiency

ParkWise is an agent-based parking simulation that investigates how individual vehicle parking decisions and combinations of decision-making strategies influence parking outcomes under different parking-lot occupancy conditions.

The project combines rule-based parking strategies with LLM-powered agents and evaluates their effects through controlled, reproducible experiments.

## 1. Research Objective

The project investigates how parking decision strategies influence individual parking choices and collective parking-lot outcomes, and how different combinations of driver strategies affect overall parking efficiency.

## 2. Research Dimensions

### Dimension 1 - Core Parking Decision Conditions

This dimension compares four parking decision conditions:

- `nearest` - Selects a parking space closest to the vehicle's destination.
- `first_available` - Selects the first available parking space.
- `llm_selfish` - Uses an LLM-powered driver agent that prioritizes its individual parking objective when selecting a space.
- `llm_manager` - Uses an LLM-powered management-oriented agent to make parking decisions with consideration for broader parking-lot outcomes.

**Experimental configuration:**

- Occupancy levels: 30%, 60%, and 90%.
- Arriving vehicles per simulation run: 12.
- Requested repetitions: 10.
- LLM model recorded in the verified experiment metadata: Gemini 3.5 Flash Lite.

### Dimension 2 - Strategy Composition Experiment

This dimension investigates how homogeneous and mixed populations of drivers influence parking outcomes.

Three deterministic parking strategies are studied:

- Nearest
- First Available
- Entrance-Oriented

Seven population compositions are evaluated:

| Composition | Nearest | First Available | Entrance |
|---|---:|---:|---:|
| 100% Nearest | 12 | 0 | 0 |
| 100% First Available | 0 | 12 | 0 |
| 100% Entrance | 0 | 0 | 12 |
| 50% Nearest + 50% First | 6 | 6 | 0 |
| 50% Nearest + 50% Entrance | 6 | 0 | 6 |
| 50% First + 50% Entrance | 0 | 6 | 6 |
| Approximately 33% each | 4 | 4 | 4 |

**Experimental configuration:**

- Occupancy levels: 30%, 60%, and 90%.
- Arriving vehicles per simulation run: 12.
- Repetitions: 30 per composition and occupancy combination.
- Decision source: deterministic rule-based strategies.

## 3. Technology Stack

- Python - Simulation and experiment implementation.
- CrewAI - Agent orchestration.
- Google Gemini - LLM-powered parking decisions.
- NumPy and Pandas - Data processing.
- SciPy - Statistical analysis.
- Matplotlib and Plotly - Data visualization.
- Streamlit - Interactive research dashboard.
- Pytest - Automated testing.

## 4. Project Structure

```text
ParkWise/
|
|-- dashboard/
|   |-- app.py
|   |-- build_interactive_html.py
|   |-- ParkWise_Interactive_Report.html
|   |-- .streamlit/
|
|-- documentation/
|   |-- AGENTS_AND_ARCHITECTURE.md
|   |-- DEMO_AND_VIVA_GUIDE.md
|   |-- TECHNICAL_AUDIT.md
|   |-- TESTING_EVIDENCE.md
|
|-- experiment_results/
|   |-- gemini_verified/
|   |-- real/
|   |-- mock/                 # Excluded from Git
|
|-- source_code/
|   |-- tests/
|   |-- config.py
|   |-- lot.py
|   |-- decide.py
|   |-- llm_agents.py
|   |-- run_experiments.py
|   |-- analyze.py
|   |-- report_agents.py
|
|-- statistical_analysis/
|-- testing_evidence/
|-- requirements.txt
|-- .gitignore
|-- README.md
```

## 5. Installation and Setup

### Step 1 - Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd ParkWise
```

### Step 2 - Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Activate on Linux/macOS:

```bash
source .venv/bin/activate
```

### Step 3 - Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 - Configure Gemini credentials

Configure the Google Gemini API credentials required by the CrewAI Google GenAI integration before running real LLM experiments.

Keep API credentials in a local `.env` file. Never commit this file or publish API keys.

## 6. Running the Project

Run all commands from the project root.

### Launch the interactive dashboard

```bash
streamlit run dashboard/app.py
```

#### Run a Simulation (interactive page)

Open **03 Run Simulation**, choose occupancy (30/60/90%), strategy, vehicles (1-60, default 12) and seed (default 2026), then select **Run Simulation**.

| Strategy | Type | How a space is chosen |
|---|---|---|
| Nearest to Destination | Rule | Shortest walk to the driver's destination door |
| First Available | Rule | First free space from A01 to D15 |
| Closest to Entrance | Rule | Closest to the main building entrance |
| LLM Selfish (Gemini) | AI | Driver agent follows the driver's own preference |
| LLM Manager (Gemini) | AI | Manager agent balances the lot, using run memory |

Rule strategies are reproducible and need no API key. For LLM strategies the seed fixes the scenario and driver preferences, but Gemini's answers can vary.

**Gemini setup:** install `requirements.txt`, put `GEMINI_API_KEY=your_key` in a `.env` file in the project root (never commit it), then restart the dashboard. Each vehicle costs at least one API call. Calls are spaced by `CALL_DELAY`, and API errors are retried per `API_RETRIES`, so a failing run can take several minutes to report. Each answer is checked against the free spaces and retried once; if it is still invalid, or the API fails, the whole run is reported as failed.

**Not research data:** an interactive run is a single scenario held in the browser session, with optional CSV download. It is not a statistical experiment (no repetitions or significance tests) and never writes to `experiment_results/`. LLM strategies are not part of Dimension 2's compositions. ParkWise is a simulation prototype, not connected to sensors or a real parking facility.

**Modes and animation.** *Dimension 1* runs one strategy (rule or Gemini). *Dimension 2* runs any of the seven research compositions, rule-based only, fixed at 12 vehicles so proportions stay exact. Both show an SVG car park (Play, Pause, Step, Reset, section heatmap) drawn from that run's actual decisions; the path from the gate is illustrative.

### Run Dimension 1 experiments

Run a mock experiment without real API calls:

```bash
python source_code/run_experiments.py --mock --repeats 3
```

Test CrewAI integration using a fake LLM:

```bash
python source_code/run_experiments.py --fake-crew --repeats 1
```

Run a small real Gemini experiment:

```bash
python source_code/run_experiments.py --repeats 3 --max-calls 20
```

Run Dimension 1 with 10 requested repetitions:

```bash
python source_code/run_experiments.py --repeats 10
```

### Run Dimension 2 experiments

```bash
python source_code/run_experiments.py --composition --comp-repeats 30
```

The experiment runner supports resuming interrupted experiments.

**Note:** Real LLM experiments require valid API credentials and may incur API usage.

## 7. Experiment Results

ParkWise maintains separate result directories:

- `experiment_results/gemini_verified/` - Verified Gemini Dimension 1 experiment outputs.
- `experiment_results/real/` - Real experiment outputs, including Dimension 2 strategy-composition results.
- `experiment_results/mock/` - Mock experiment outputs, retained locally but excluded from the public repository.

The verified Dimension 1 metadata records 1,440 decision rows, while Dimension 2 records 7,560 decision rows.

The repository preserves experiment metadata, CSV datasets, statistical summaries, paired-test outputs, and generated figures where available.

## 8. Testing

Run the automated test suite from the project root:

```bash
pytest source_code/tests -v
```

The saved testing evidence records 25 tests passed.

The test suite covers:

- Parking-lot geometry and availability.
- Parking strategy selection.
- Scenario reproducibility.
- Strategy composition quotas.
- Agent tools and response parsing.
- Experiment resumability.
- Statistical calculations.
- Real dataset integrity.

## 9. Reproducibility

ParkWise uses a configured base random seed of `2026` to support reproducible simulation scenarios.

Experiment metadata records relevant settings, including occupancy levels, repetitions, model information, and experiment identifiers.

## 10. Academic Project

**ParkWise - Agent-Based Modeling Research Project**

Department of Computer Science  
University of Engineering and Technology (UET)  
Lahore, Pakistan

