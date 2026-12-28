"""Safe, minimal Gemini API smoke test for ParkWise.

Uses the project's actual CrewAI + Gemini configuration (`config.py` and
`llm_agents.get_llm`) to send one tiny prompt without running any experiments
or modifying any datasets.

Usage (from project root):
    python source_code/gemini_smoke_test.py
"""
import os
import sys

SOURCE_DIR = os.path.dirname(os.path.abspath(__file__))
if SOURCE_DIR not in sys.path:
    sys.path.insert(0, SOURCE_DIR)

import config
from llm_agents import get_llm


def main():
    print(f"Configured model: gemini/{config.MODEL}")
    try:
        llm = get_llm(fake=False)
        response = llm.call([{"role": "user", "content": "Reply with exactly: OK"}])
        print(f"Gemini response: {str(response).strip()}")
        print("SUCCESS: Gemini API integration is working.")
    except SystemExit as exc:
        print(f"CONFIGURATION ERROR: {exc}")
        sys.exit(1)
    except Exception as exc:
        print(f"API ERROR: {type(exc).__name__}: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()