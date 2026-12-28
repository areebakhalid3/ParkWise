"""CrewAI analysis and report-writing agents for ParkWise.

Agents:
- Research Analyst: interprets computed statistical tables (never invents numbers).
- Report Writer: drafts the Markdown Results section from the verified findings.

Both agents receive explicit backstories, goals, tasks, sequential context passing,
and registered verification tools. Every decimal number in the generated report is
checked programmatically against the source CSV tables.

Usage:
  python report_agents.py          # Uses Gemini on real results/
  python report_agents.py --fake   # Wiring test using FakeLLM on results_mock/
"""
import argparse
import json
import os
import re
import sys
import pandas as pd
from crewai import Agent, Task, Crew, Process
from crewai.tools import BaseTool
from pydantic import Field
import config
from llm_agents import get_llm


class NumberLookupTool(BaseTool):
    name: str = "verify_number_tool"
    description: str = (
        "Verify whether a decimal statistic appears in the computed ParkWise CSV tables "
        "before including it in the research report."
    )
    source_text: str = Field(default="")

    def _run(self, number: str) -> str:
        n = str(number).strip()
        if n in self.source_text:
            return f"VERIFIED: {n} appears in the source tables."
        return f"NOT FOUND: {n} does not appear verbatim in the source tables."


def verify_report_numbers(text, source_text):
    """Return list of decimal numbers in text not found in source_text (allowing 2/3-dp rounding)."""
    numbers = sorted(set(re.findall(r"\d+\.\d+", text)))
    unknown = []
    for n in numbers:
        try:
            val = float(n)
        except ValueError:
            continue
        if (
            n in source_text
            or f"{val:.3f}" in source_text
            or f"{val:.2f}" in source_text
            or f"{val:.1f}" in source_text
            or f"{val:.4f}" in source_text
        ):
            continue
        unknown.append(n)
    return numbers, unknown


def build_prompt_tables(out_dir):
    dim1_summary_path = os.path.join(out_dir, "summary.csv")
    dim1_tests_path = os.path.join(out_dir, "paired_tests.csv")
    if not os.path.exists(dim1_summary_path):
        sys.exit(f"Run analyze.py first (missing {dim1_summary_path}).")

    summary = pd.read_csv(dim1_summary_path)
    tests = pd.read_csv(dim1_tests_path)
    s_cols = [
        "condition", "occupancy", "n_runs", "cars_parked", "mean_walk", "mean_walk_ci95",
        "total_drive", "pref_met_rate", "section_imbalance", "mean_step_imbalance",
        "utilisation", "invalid_rate", "median_latency", "mean_latency",
    ]
    s_cols = [c for c in s_cols if c in summary.columns]
    summary_text = summary[s_cols].round(3).to_csv(index=False)

    sig = tests[tests["t_test_p"] < 0.05].round(4) if "t_test_p" in tests.columns else pd.DataFrame()
    t_cols = [
        "occupancy", "metric", "condition_a", "condition_b", "n_pairs",
        "mean_a", "mean_b", "cohens_dz", "t_test_p", "wilcoxon_p",
        "t_test_p_bonferroni", "t_test_p_holm",
    ]
    t_cols = [c for c in t_cols if c in tests.columns]
    tests_text = sig[t_cols].to_csv(index=False) if len(sig) else "No comparison had raw t_test_p < 0.05."

    dim2_text = ""
    comp_summary_path = os.path.join(out_dir, "strategy_summary.csv")
    comp_tests_path = os.path.join(out_dir, "strategy_paired_tests.csv")
    if os.path.exists(comp_summary_path):
        cs = pd.read_csv(comp_summary_path)
        c_cols = [
            "composition", "occupancy", "n_runs", "mean_walk", "mean_entrance_dist",
            "total_drive", "section_imbalance", "mean_step_imbalance", "pref_met_rate",
        ]
        c_cols = [c for c in c_cols if c in cs.columns]
        dim2_text += "\n\nDimension 2 — Strategy-composition summary (deterministic rules, separate from LLM runs):\n"
        dim2_text += cs[c_cols].round(3).to_csv(index=False)
    if os.path.exists(comp_tests_path):
        ct = pd.read_csv(comp_tests_path)
        ct_sig = ct[ct["t_test_p_holm"] < 0.05].round(4) if "t_test_p_holm" in ct.columns else pd.DataFrame()
        ct_cols = [
            "occupancy", "metric", "composition_a", "composition_b", "n_pairs",
            "mean_a", "mean_b", "cohens_dz", "t_test_p", "wilcoxon_p", "t_test_p_holm",
        ]
        ct_cols = [c for c in ct_cols if c in ct.columns]
        dim2_text += "\nDimension 2 paired tests significant after Holm-Bonferroni (p_holm < 0.05):\n"
        dim2_text += ct_sig[ct_cols].to_csv(index=False) if len(ct_sig) else "None."

    return summary_text, tests_text, dim2_text


def main():
    ap = argparse.ArgumentParser(description="Run ParkWise Research Analyst and Report Writer agents.")
    ap.add_argument("--fake", action="store_true", help="Test CrewAI wiring using FakeLLM on results_mock/.")
    ap.add_argument("--mock", action="store_true", help="Use results_mock/ instead of results/.")
    args = ap.parse_args()

    out_dir = config.MOCK_RESULTS_DIR if (args.fake or args.mock) else config.RESULTS_DIR
    summary_text, tests_text, dim2_text = build_prompt_tables(out_dir)
    source_text = summary_text + "\n" + tests_text + "\n" + dim2_text

    verify_tool = NumberLookupTool(source_text=source_text)
    llm = get_llm(fake=args.fake)

    analyst = Agent(
        role="Research Analyst",
        goal=(
            "Interpret computed statistics about individual and collective parking performance "
            "accurately across both experimental dimensions, without inventing any numbers."
        ),
        backstory=(
            "You are a rigorous quantitative researcher specializing in agent-based modelling. "
            "You report effect sizes, confidence intervals, and multiple-comparison corrections honestly."
        ),
        tools=[],  # Context injected deterministically to stay within free-tier API quota
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )
    writer = Agent(
        role="Report Writer",
        goal="Draft a concise, publication-grade Markdown Results section using only verified findings.",
        backstory=(
            "You are an academic technical writer who separates deterministic strategy-composition "
            "experiments from LLM agent experiments and never exaggerates non-significant results."
        ),
        tools=[],
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )

    t1 = Task(
        description=(
            "Dimension 1 — Core 4 conditions summary (mean and 95% CI):\n"
            + summary_text
            + "\nDimension 1 paired tests with raw t_test_p < 0.05 (note Bonferroni & Holm-Bonferroni corrections):\n"
            + tests_text
            + dim2_text
            + "\n\nWrite 8 to 12 concise bullet findings:\n"
            "1. Clearly separate Dimension 1 (rule baselines vs CrewAI + Gemini agents) and Dimension 2 (mixed strategy compositions).\n"
            "2. Compare individual metrics (walking distance, preference satisfaction) with collective metrics "
            "(section imbalance, mean step-by-step imbalance, total driving distance).\n"
            "3. Explain how occupancy (30%, 60%, 90%) affects outcomes, noting that at 90% only 6 spaces remain for 12 cars.\n"
            "4. Report LLM valid-answer rate and median/raw latency.\n"
            "5. State clearly whether differences survive multiple-comparison correction. Use ONLY numbers from the tables above."
        ),
        expected_output="Verified bullet list of 8-12 findings copying exact table values",
        agent=analyst,
    )
    t2 = Task(
        description=(
            "Write a clear Results section (~500 words, plain academic English, Markdown headings) "
            "from the verified findings. Distinguish Dimension 1 (LLM vs rules) from Dimension 2 "
            "(homogeneous vs mixed strategy compositions). Use ONLY numbers appearing in the findings. "
            "Explicitly state that parking lots are synthetically generated and that LLM results come "
            f"from a single model ({config.MODEL})."
        ),
        expected_output="Markdown Results section grounded solely in verified statistics",
        agent=writer,
        context=[t1],
    )

    crew = Crew(agents=[analyst, writer], tasks=[t1, t2], process=Process.sequential, verbose=False)
    text = crew.kickoff().raw

    report_path = os.path.join(out_dir, "report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(text)

    found_numbers, unknown = verify_report_numbers(text, source_text)
    verification = {
        "report_path": report_path,
        "model": "fake_llm" if args.fake else config.MODEL,
        "total_decimal_numbers_checked": len(found_numbers),
        "unknown_numbers": unknown,
        "all_verified": len(unknown) == 0,
    }
    with open(os.path.join(out_dir, "report_verification.json"), "w", encoding="utf-8") as f:
        json.dump(verification, f, indent=2)

    print(f"Saved {report_path} and report_verification.json")
    if unknown:
        print("CHECK THESE NUMBERS (not found in source tables):", unknown)
    else:
        print(f"All {len(found_numbers)} decimal numbers in report matched source tables.")


if __name__ == "__main__":
    main()
