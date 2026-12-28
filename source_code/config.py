"""Central configuration for the ParkWise multi-agent parking experiment.

Values can be overridden via environment variables or a local `.env` file
(never commit or share `.env`).
"""
import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Disable CrewAI telemetry/tracing by default unless explicitly enabled.
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

# LLM configuration (Gemini via CrewAI)
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))

# Dimension 1: Core experiment design (rule baselines vs CrewAI + Gemini agents)
OCCUPANCY_LEVELS = [0.3, 0.6, 0.9]          # Initial occupancy before arriving cars
CARS_PER_RUN = 12                            # Arriving vehicles per simulation run
REPEATS = int(os.getenv("REPEATS", "3"))     # Default matches verified real dataset (3 repeats)
BASE_SEED = 2026
CONDITIONS = ["nearest", "first_available", "llm_selfish", "llm_manager"]
PREFERENCES = ["destination", "entrance", "quiet", "any"]

# Dimension 2: Strategy-composition experiment (addresses mixed-strategy literature gap)
# Each composition maps strategy -> integer vehicle count per run (must sum to CARS_PER_RUN = 12).
COMPOSITION_REPEATS = int(os.getenv("COMPOSITION_REPEATS", "30"))
STRATEGY_NAMES = ["nearest", "first_available", "entrance"]
STRATEGY_COMPOSITIONS = {
    "comp_100_nearest": {"nearest": 12, "first_available": 0, "entrance": 0},
    "comp_100_first": {"nearest": 0, "first_available": 12, "entrance": 0},
    "comp_100_entrance": {"nearest": 0, "first_available": 0, "entrance": 12},
    "comp_50N_50F": {"nearest": 6, "first_available": 6, "entrance": 0},
    "comp_50N_50E": {"nearest": 6, "first_available": 0, "entrance": 6},
    "comp_50F_50E": {"nearest": 0, "first_available": 6, "entrance": 6},
    "comp_33N_33F_33E": {"nearest": 4, "first_available": 4, "entrance": 4},
}

# API rate-limit safety (free tier ~15 RPM -> >= 4.0 s spacing between calls)
CALL_DELAY = float(os.getenv("CALL_DELAY", "4.0"))
API_RETRIES = int(os.getenv("API_RETRIES", "4"))
LATENCY_OUTLIER_THRESHOLD_S = 30.0  # Threshold to flag extreme API/sleep outliers transparently

# Output directories (real and mock results are strictly separated)
RESULTS_DIR = os.getenv(
    "PARKWISE_RESULTS_DIR",
    os.path.join("experiment_results", "real")
)
MOCK_RESULTS_DIR = os.path.join("experiment_results", "mock")

LABELS = {
    # Dimension 1: Core conditions
    "nearest": "Nearest-space",
    "first_available": "First-available",
    "llm_selfish": "Selfish LLM drivers",
    "llm_manager": "Managed lot (LLM)",
    # Individual strategy labels
    "entrance": "Entrance-oriented",
    # Dimension 2: Strategy compositions
    "comp_100_nearest": "100% Nearest",
    "comp_100_first": "100% First-available",
    "comp_100_entrance": "100% Entrance",
    "comp_50N_50F": "50% Nearest / 50% First",
    "comp_50N_50E": "50% Nearest / 50% Entrance",
    "comp_50F_50E": "50% First / 50% Entrance",
    "comp_33N_33F_33E": "Balanced (33/33/33)",
}

# Short academic descriptions for dashboard/documentation
COMPOSITION_DESCRIPTIONS = {
    "comp_100_nearest": "Homogeneous: all 12 vehicles select the closest free space to their destination door.",
    "comp_100_first": "Homogeneous: all 12 vehicles select the first free space along the aisle search path.",
    "comp_100_entrance": "Homogeneous: all 12 vehicles select the closest free space to the main building entrance.",
    "comp_50N_50F": "Mixed (2-way): 6 nearest-destination + 6 first-available vehicles in shuffled arrival order.",
    "comp_50N_50E": "Mixed (2-way): 6 nearest-destination + 6 entrance-oriented vehicles in shuffled arrival order.",
    "comp_50F_50E": "Mixed (2-way): 6 first-available + 6 entrance-oriented vehicles in shuffled arrival order.",
    "comp_33N_33F_33E": "Mixed (3-way): 4 nearest + 4 first-available + 4 entrance-oriented vehicles in shuffled arrival order.",
}
