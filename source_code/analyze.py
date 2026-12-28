"""Statistical analysis and figure generation for ParkWise.

All numerical results in the paper, reports, and web dashboard are computed here
deterministically from the saved CSV files — never invented by an LLM.

Usage:
  python analyze.py           # Analyze real results in results/
  python analyze.py --mock    # Analyze practice results in results_mock/
"""
import argparse
from datetime import datetime, timezone
import json
import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config
from lot import (
    BY_ID,
    SECTIONS,
    SPACES_PER_SECTION,
    make_scenario,
    make_composition_scenario,
    entrance_distance,
)

METRICS = {
    "mean_walk": "Mean walking distance to destination",
    "mean_entrance_dist": "Mean walking distance to main entrance",
    "total_drive": "Total driving distance from gate (all parked cars)",
    "pref_met_rate": "Share of drivers whose preference was met",
    "section_imbalance": "Final section imbalance (std of fill rates)",
    "mean_step_imbalance": "Mean step-by-step section imbalance",
    "pre_full_imbalance": "Pre-full section imbalance (before lot fills)",
    "success_rate": "Parking success rate (parked / arriving)",
    "invalid_rate": "Invalid answer rate",
    "mean_latency": "Mean LLM response time (s, raw)",
    "median_latency": "Median LLM response time (s)",
    "mean_latency_clean": "Mean LLM response time (s, excl. >30s outliers)",
}

DIM1_PAIRS = [
    ("llm_selfish", "llm_manager"),
    ("nearest", "llm_selfish"),
    ("nearest", "llm_manager"),
    ("first_available", "llm_manager"),
    ("nearest", "first_available"),
    ("first_available", "llm_selfish"),
]
DIM1_TEST_METRICS = ["mean_walk", "total_drive", "pref_met_rate", "section_imbalance", "mean_step_imbalance"]

DIM2_PAIRS = [
    ("comp_100_nearest", "comp_100_first"),
    ("comp_100_nearest", "comp_100_entrance"),
    ("comp_100_first", "comp_100_entrance"),
    ("comp_100_nearest", "comp_50N_50F"),
    ("comp_100_nearest", "comp_50N_50E"),
    ("comp_100_first", "comp_50F_50E"),
    ("comp_100_nearest", "comp_33N_33F_33E"),
    ("comp_100_first", "comp_33N_33F_33E"),
    ("comp_100_entrance", "comp_33N_33F_33E"),
]
DIM2_TEST_METRICS = ["mean_walk", "mean_entrance_dist", "total_drive", "section_imbalance", "mean_step_imbalance"]

# Clean publication-ready colour palette (colorblind-safe Okabe-Ito inspired)
PALETTE = {
    "nearest": "#1f4e79",
    "first_available": "#8f5b28",
    "llm_selfish": "#2e7d6b",
    "llm_manager": "#6c3f8b",
    "entrance": "#b55a5a",
    "comp_100_nearest": "#1f4e79",
    "comp_100_first": "#8f5b28",
    "comp_100_entrance": "#b55a5a",
    "comp_50N_50F": "#4d7ea8",
    "comp_50N_50E": "#5c7a89",
    "comp_50F_50E": "#a87c4f",
    "comp_33N_33F_33E": "#2e7d6b",
}


def ci95(x):
    """Two-sided 95% t-interval half-width."""
    x = pd.Series(x).dropna().astype(float)
    if len(x) < 2:
        return np.nan
    s = x.std(ddof=1)
    if s == 0:
        return 0.0
    return float(stats.t.ppf(0.975, len(x) - 1) * s / np.sqrt(len(x)))


def holm_bonferroni(pvals):
    """Compute Holm-Bonferroni step-down adjusted p-values preserving original order."""
    arr = np.asarray(pvals, dtype=float)
    out = np.full(len(arr), np.nan)
    valid_idx = np.where(~np.isnan(arr))[0]
    m = len(valid_idx)
    if m == 0:
        return out
    order = valid_idx[np.argsort(arr[valid_idx])]
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, arr[idx] * (m - rank))
        running_max = max(running_max, adj)
        out[idx] = running_max
    return out


def _reconstruct_steps(g, lot0):
    """Reconstruct arrival-step section imbalance trajectory from decisions."""
    lot = lot0.copy()
    step_imbalances = []
    pre_full_imb = np.nan
    filled_step = None
    traj_rows = []
    for _, row in g.sort_values("car_id").iterrows():
        free_before = len(lot.free())
        if bool(row["parked"]) and str(row["chosen"]) in BY_ID:
            chosen = str(row["chosen"])
            lot.park(chosen)
            imb = lot.section_imbalance()
            step_imbalances.append(imb)
            if free_before == 2 or (free_before == 1 and np.isnan(pre_full_imb)):
                # Record imbalance right before the very last free space eliminates all variation
                if free_before == 2:
                    pre_full_imb = imb
            if len(lot.free()) == 0 and filled_step is None:
                filled_step = int(row["car_id"])
        else:
            imb = lot.section_imbalance()
            if len(lot.free()) == 0 and filled_step is None:
                filled_step = int(row["car_id"]) - 1
        traj_rows.append({
            "car_id": int(row["car_id"]),
            "step_imbalance": imb,
            "utilisation_step": lot.utilisation(),
            "free_after": len(lot.free()),
            "parked": bool(row["parked"]),
        })
    if np.isnan(pre_full_imb) and step_imbalances:
        pre_full_imb = step_imbalances[-1]
    return step_imbalances, pre_full_imb, filled_step, traj_rows


def run_level(df, group_col="condition"):
    """Aggregate car-level decisions into one row per run + step trajectory DataFrame."""
    rows = []
    traj = []
    for (label, occ, rep), g in df.groupby([group_col, "occupancy", "repeat"]):
        g = g.sort_values("car_id")
        if group_col == "condition":
            lot0, _ = make_scenario(float(occ), int(rep), config.CARS_PER_RUN, config.BASE_SEED)
        else:
            lot0, _ = make_composition_scenario(
                float(occ), int(rep), config.CARS_PER_RUN, str(label), config.BASE_SEED
            )
        step_imbs, pre_full_imb, filled_step, traj_rows = _reconstruct_steps(g, lot0)
        for tr in traj_rows:
            tr[group_col] = label
            tr["occupancy"] = float(occ)
            tr["repeat"] = int(rep)
            traj.append(tr)

        parked = g[g["parked"].astype(str).str.lower() == "true"]
        attempted = g[g["reason"] != "lot_full"]

        # Final section loads
        load = lot0.section_load()
        for sec in parked["section"]:
            if sec in load:
                load[sec] += 1
        rates = np.array([load[s] / SPACES_PER_SECTION for s in SECTIONS], dtype=float)

        # Entrance distances (recomputed cleanly if missing in legacy CSV)
        ent_dists = []
        for ch in parked["chosen"]:
            if str(ch) in BY_ID:
                ent_dists.append(entrance_distance(BY_ID[str(ch)]))

        lats = pd.to_numeric(g["latency_s"], errors="coerce").dropna() if "latency_s" in g.columns else pd.Series(dtype=float)
        lats_clean = lats[lats <= config.LATENCY_OUTLIER_THRESHOLD_S]

        rec = {
            group_col: label,
            "occupancy": float(occ),
            "repeat": int(rep),
            "cars_arriving": len(g),
            "cars_parked": len(parked),
            "lot_filled": int(filled_step is not None),
            "filled_at_car": filled_step if filled_step is not None else np.nan,
            "success_rate": len(parked) / max(len(g), 1),
            "mean_walk": pd.to_numeric(parked["walk_dist"], errors="coerce").mean() if len(parked) else np.nan,
            "mean_entrance_dist": float(np.mean(ent_dists)) if ent_dists else np.nan,
            "total_drive": pd.to_numeric(parked["drive_dist"], errors="coerce").sum() if len(parked) else 0.0,
            "pref_met_rate": parked["pref_met"].astype(str).str.lower().eq("true").mean() if len(parked) else np.nan,
            "section_imbalance": float(rates.std()),
            "mean_step_imbalance": float(np.mean(step_imbs)) if step_imbs else np.nan,
            "pre_full_imbalance": float(pre_full_imb) if not np.isnan(pre_full_imb) else np.nan,
            "utilisation": float(sum(load.values()) / 60.0),
            "invalid_rate": (attempted["reason"] == "invalid").mean() if len(attempted) else np.nan,
            "mean_latency": float(lats.mean()) if len(lats) else np.nan,
            "median_latency": float(lats.median()) if len(lats) else np.nan,
            "mean_latency_clean": float(lats_clean.mean()) if len(lats_clean) else np.nan,
            "n_latency_outliers": int((lats > config.LATENCY_OUTLIER_THRESHOLD_S).sum()),
        }
        rows.append(rec)
    return pd.DataFrame(rows), pd.DataFrame(traj)


def summarize(runs, group_col="condition"):
    """Compute mean and 95% CI per (group, occupancy)."""
    metric_cols = list(METRICS.keys()) + ["utilisation", "cars_parked", "lot_filled"]
    out = []
    for (label, occ), g in runs.groupby([group_col, "occupancy"]):
        r = {group_col: label, "occupancy": float(occ), "n_runs": int(len(g))}
        for m in metric_cols:
            if m in g.columns:
                r[m] = g[m].mean()
                r[m + "_ci95"] = ci95(g[m])
        if "n_latency_outliers" in g.columns:
            r["n_latency_outliers"] = int(g["n_latency_outliers"].sum())
        out.append(r)
    return pd.DataFrame(out)


def paired_tests(runs, pairs, test_metrics, group_col="condition"):
    """Run paired t-test, Wilcoxon signed-rank, Cohen's dz, Bonferroni, and Holm-Bonferroni."""
    rows = []
    for occ in sorted(runs["occupancy"].unique()):
        for a, b in pairs:
            for m in test_metrics:
                sub_a = runs[(runs[group_col] == a) & (runs["occupancy"] == occ)].set_index("repeat")[m]
                sub_b = runs[(runs[group_col] == b) & (runs["occupancy"] == occ)].set_index("repeat")[m]
                j = pd.concat([sub_a, sub_b], axis=1, keys=["a", "b"]).dropna()
                n = len(j)
                diffs = j["a"] - j["b"]
                rec = {
                    "occupancy": float(occ),
                    "metric": m,
                    "group_a": a,
                    "group_b": b,
                    "n_pairs": int(n),
                    "mean_a": float(j["a"].mean()) if n else np.nan,
                    "mean_b": float(j["b"].mean()) if n else np.nan,
                    "diff_mean": float(diffs.mean()) if n else np.nan,
                    "diff_ci95": ci95(diffs) if n >= 2 else np.nan,
                    "cohens_dz": np.nan,
                    "t_stat": np.nan,
                    "t_test_p": np.nan,
                    "wilcoxon_stat": np.nan,
                    "wilcoxon_p": np.nan,
                    "shapiro_p": np.nan,
                    "min_possible_wilcoxon_p": (2.0 / (2 ** n)) if n >= 1 else np.nan,
                }
                if n >= 3:
                    sd = float(diffs.std(ddof=1))
                    if sd > 0:
                        rec["cohens_dz"] = float(diffs.mean() / sd)
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            t_res = stats.ttest_rel(j["a"], j["b"])
                            rec["t_stat"] = float(t_res.statistic)
                            rec["t_test_p"] = float(t_res.pvalue)
                            try:
                                w_res = stats.wilcoxon(j["a"], j["b"])
                                rec["wilcoxon_stat"] = float(w_res.statistic)
                                rec["wilcoxon_p"] = float(w_res.pvalue)
                            except ValueError:
                                pass
                            try:
                                rec["shapiro_p"] = float(stats.shapiro(diffs).pvalue)
                            except ValueError:
                                pass
                rows.append(rec)

    t = pd.DataFrame(rows)
    n_valid = int(t["t_test_p"].notna().sum())
    t["n_tests_family"] = n_valid
    t["t_test_p_bonferroni"] = (t["t_test_p"] * max(n_valid, 1)).clip(upper=1.0)
    t["t_test_p_holm"] = holm_bonferroni(t["t_test_p"].values)
    t["significant_raw_005"] = t["t_test_p"] < 0.05
    t["significant_bonferroni_005"] = t["t_test_p_bonferroni"] < 0.05
    t["significant_holm_005"] = t["t_test_p_holm"] < 0.05
    return t


def within_mix_breakdown(comp_df):
    """Compare individual strategy outcomes INSIDE mixed populations (equity analysis)."""
    parked = comp_df[comp_df["parked"].astype(str).str.lower() == "true"].copy()
    parked["walk_dist"] = pd.to_numeric(parked["walk_dist"], errors="coerce")
    parked["drive_dist"] = pd.to_numeric(parked["drive_dist"], errors="coerce")
    parked["entrance_dist"] = pd.to_numeric(parked["entrance_dist"], errors="coerce")
    parked["pref_met_num"] = parked["pref_met"].astype(str).str.lower().eq("true").astype(float)

    rows = []
    for (comp, occ, strat), g in parked.groupby(["composition", "occupancy", "strategy"]):
        rows.append({
            "composition": comp,
            "occupancy": float(occ),
            "strategy": strat,
            "n_vehicles": int(len(g)),
            "mean_walk": float(g["walk_dist"].mean()),
            "walk_ci95": ci95(g["walk_dist"]),
            "mean_drive": float(g["drive_dist"].mean()),
            "drive_ci95": ci95(g["drive_dist"]),
            "mean_entrance_dist": float(g["entrance_dist"].mean()),
            "pref_met_rate": float(g["pref_met_num"].mean()),
        })
    return pd.DataFrame(rows)


def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#9aa5b1")
    ax.set_axisbelow(True)


def plot_dim1(summ, traj, raw_df, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    conds = [c for c in config.CONDITIONS if c in set(summ["condition"])]
    occs = sorted(summ["occupancy"].unique())

    # 1. Main 2x2 comparison figure (uses mean_step_imbalance in bottom-right so 90% stays informative!)
    plot_metrics = [
        ("mean_walk", "Mean walking distance to destination (units)"),
        ("total_drive", "Total driving distance from gate (units)"),
        ("pref_met_rate", "Driver preference satisfaction rate"),
        ("mean_step_imbalance", "Mean step-by-step section imbalance (std)"),
    ]
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.2))
    width = 0.8 / max(len(conds), 1)
    for ax, (m, title) in zip(axs.flat, plot_metrics):
        for i, c in enumerate(conds):
            g = summ[summ["condition"] == c].set_index("occupancy").reindex(occs)
            ax.bar(
                np.arange(len(occs)) + i * width,
                g[m],
                width,
                yerr=g[m + "_ci95"],
                capsize=3,
                color=PALETTE.get(c, "#555555"),
                label=config.LABELS.get(c, c),
                edgecolor="white",
                linewidth=0.5,
            )
        ax.set_xticks(np.arange(len(occs)) + 0.4 - width / 2)
        ax.set_xticklabels([f"{int(o * 100)}%" for o in occs])
        ax.set_xlabel("Initial lot occupancy")
        ax.set_title(title, fontsize=10.5, fontweight="semibold", pad=8)
        _style_ax(ax)
    axs[0, 0].legend(fontsize=8.5, frameon=False, ncol=2)
    fig.suptitle("Dimension 1: Rule Baselines vs CrewAI + Gemini Agents (mean ± 95% CI)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(fig_dir, "comparison.png"), dpi=160)
    plt.close(fig)

    # 2. LLM reliability & latency (raw median vs mean + outlier annotation)
    llm_conds = [c for c in conds if c.startswith("llm")]
    if llm_conds:
        fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.0))
        w = 0.72 / len(llm_conds)
        for i, c in enumerate(llm_conds):
            g = summ[summ["condition"] == c].set_index("occupancy").reindex(occs)
            axs[0].bar(
                np.arange(len(occs)) + i * w,
                (1.0 - g["invalid_rate"]) * 100.0,
                w,
                color=PALETTE.get(c, "#555555"),
                label=config.LABELS.get(c, c),
            )
            axs[1].bar(
                np.arange(len(occs)) + i * w,
                g["median_latency"],
                w,
                color=PALETTE.get(c, "#555555"),
                label=config.LABELS.get(c, c),
            )
        axs[0].set_ylim(0, 110)
        axs[0].set_ylabel("Valid space rate (%)")
        axs[0].set_title("LLM valid-answer rate (%)", fontsize=10.5, fontweight="semibold")
        axs[1].set_ylabel("Median latency (s)")
        axs[1].set_title("Median LLM decision latency (s)*", fontsize=10.5, fontweight="semibold")
        for ax in axs:
            ax.set_xticks(np.arange(len(occs)) + 0.36 - w / 2)
            ax.set_xticklabels([f"{int(o * 100)}%" for o in occs])
            ax.set_xlabel("Initial lot occupancy")
            _style_ax(ax)
        axs[0].legend(fontsize=8.5, frameon=False)
        lats = pd.to_numeric(raw_df["latency_s"], errors="coerce").dropna() if "latency_s" in raw_df.columns else pd.Series(dtype=float)
        n_out = int((lats > config.LATENCY_OUTLIER_THRESHOLD_S).sum())
        max_lat = float(lats.max()) if len(lats) else 0.0
        note = (
            f"*Median shown for robustness. Raw dataset contains {n_out} outlier > {config.LATENCY_OUTLIER_THRESHOLD_S:.0f}s (max {max_lat:.1f}s)."
            if n_out > 0 else "*No latency outliers > 30s observed."
        )
        fig.text(0.5, 0.01, note, ha="center", fontsize=8.2, color="#4a5568")
        fig.tight_layout(rect=[0, 0.04, 1, 1])
        fig.savefig(os.path.join(fig_dir, "llm_reliability.png"), dpi=160)
        plt.close(fig)

    # 3. Occupancy arrival dynamics (step-by-step imbalance across cars 1..12)
    if len(traj):
        fig, axs = plt.subplots(1, len(occs), figsize=(12.2, 3.8), sharey=True)
        if len(occs) == 1:
            axs = [axs]
        for ax, occ in zip(axs, occs):
            sub = traj[traj["occupancy"] == occ]
            for c in conds:
                g = sub[sub["condition"] == c].groupby("car_id")["step_imbalance"].mean()
                ax.plot(
                    g.index,
                    g.values,
                    marker="o",
                    markersize=3.5,
                    linewidth=1.8,
                    color=PALETTE.get(c, "#555555"),
                    label=config.LABELS.get(c, c),
                )
            ax.set_title(f"Initial occupancy: {int(occ * 100)}%", fontsize=10.5, fontweight="semibold")
            ax.set_xlabel("Arriving vehicle number")
            ax.set_xticks(range(1, config.CARS_PER_RUN + 1, 2))
            _style_ax(ax)
        axs[0].set_ylabel("Section imbalance (std)")
        axs[-1].legend(fontsize=7.8, frameon=False, loc="best")
        fig.suptitle("Arrival-Step Section Imbalance Trajectory (Revealing Dynamics at 90% Occupancy)", fontsize=11.5, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(os.path.join(fig_dir, "occupancy_dynamics.png"), dpi=160)
        plt.close(fig)


def plot_dim2(comp_summ, mix_df, dim1_summ, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    comps = [c for c in config.STRATEGY_COMPOSITIONS if c in set(comp_summ["composition"])]
    occs = sorted(comp_summ["occupancy"].unique())

    # 4. Strategy composition 2x2 grouped bar chart
    fig, axs = plt.subplots(2, 2, figsize=(13.2, 8.6))
    metrics = [
        ("mean_walk", "Mean walking distance to destination (units)"),
        ("mean_entrance_dist", "Mean walking distance to main entrance (units)"),
        ("total_drive", "Total driving distance from gate (units)"),
        ("mean_step_imbalance", "Mean step-by-step section imbalance (std)"),
    ]
    w = 0.84 / max(len(comps), 1)
    for ax, (m, title) in zip(axs.flat, metrics):
        for i, c in enumerate(comps):
            g = comp_summ[comp_summ["composition"] == c].set_index("occupancy").reindex(occs)
            ax.bar(
                np.arange(len(occs)) + i * w,
                g[m],
                w,
                yerr=g[m + "_ci95"],
                capsize=2,
                color=PALETTE.get(c, "#666666"),
                label=config.LABELS.get(c, c),
                edgecolor="white",
                linewidth=0.4,
            )
        ax.set_xticks(np.arange(len(occs)) + 0.42 - w / 2)
        ax.set_xticklabels([f"{int(o * 100)}%" for o in occs])
        ax.set_xlabel("Initial lot occupancy")
        ax.set_title(title, fontsize=10.2, fontweight="semibold")
        _style_ax(ax)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=4, fontsize=8.3, frameon=False)
    fig.suptitle("Dimension 2: Homogeneous vs Mixed Strategy Compositions (mean ± 95% CI, n=30 repeats)", fontsize=12.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(os.path.join(fig_dir, "strategy_composition.png"), dpi=160)
    plt.close(fig)

    # 5. Individual vs Collective trade-off scatter (both dimensions at 30% & 60%)
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 5.0), sharex=True, sharey=True)
    for ax, occ in zip(axs, [0.3, 0.6]):
        # Dim 2 compositions
        sub2 = comp_summ[np.isclose(comp_summ["occupancy"], occ)]
        for _, r in sub2.iterrows():
            c = r["composition"]
            ax.scatter(
                r["mean_walk"], r["mean_step_imbalance"],
                s=90, color=PALETTE.get(c, "#4d7ea8"), marker="o", alpha=0.92, edgecolor="white", linewidth=0.7
            )
            ax.annotate(
                config.LABELS.get(c, c),
                (r["mean_walk"], r["mean_step_imbalance"]),
                textcoords="offset points", xytext=(6, 4), fontsize=7.0, color="#2d3748"
            )
        # Dim 1 LLM agents
        if dim1_summ is not None:
            sub1 = dim1_summ[(np.isclose(dim1_summ["occupancy"], occ)) & (dim1_summ["condition"].str.startswith("llm"))]
            for _, r in sub1.iterrows():
                c = r["condition"]
                ax.scatter(
                    r["mean_walk"], r["mean_step_imbalance"],
                    s=130, color=PALETTE.get(c, "#2e7d6b"), marker="D", edgecolor="black", linewidth=0.7, zorder=5
                )
                ax.annotate(
                    config.LABELS.get(c, c),
                    (r["mean_walk"], r["mean_step_imbalance"]),
                    textcoords="offset points", xytext=(6, -11), fontsize=7.3, fontweight="bold", color="#1a202c"
                )
        ax.set_xlim(2.5, 17.5)
        ax.set_ylim(0.04, 0.228)
        ax.set_title(f"Initial occupancy: {int(occ * 100)}%", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Individual cost: mean walk to destination (lower is better)")
        _style_ax(ax)
    axs[0].set_ylabel("Collective cost: mean step imbalance (lower is better)")
    fig.suptitle("Individual vs Collective Efficiency Trade-Off (Circles: Strategy Mixes | Diamonds: LLM Agents)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(fig_dir, "individual_vs_collective.png"), dpi=160)
    plt.close(fig)

    # 6. Within-mix equity (how each strategy fares inside the balanced 3-way mix)
    bal = mix_df[mix_df["composition"] == "comp_33N_33F_33E"]
    if len(bal):
        fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.0))
        strats = ["nearest", "first_available", "entrance"]
        w = 0.25
        for i, st in enumerate(strats):
            g = bal[bal["strategy"] == st].set_index("occupancy").reindex(occs)
            axs[0].bar(
                np.arange(len(occs)) + i * w, g["mean_walk"], w, yerr=g["walk_ci95"],
                capsize=2.5, color=PALETTE.get(st, "#555555"), label=config.LABELS.get(st, st)
            )
            axs[1].bar(
                np.arange(len(occs)) + i * w, g["mean_drive"], w, yerr=g["drive_ci95"],
                capsize=2.5, color=PALETTE.get(st, "#555555"), label=config.LABELS.get(st, st)
            )
        axs[0].set_title("Mean walk to destination inside 33/33/33 mix", fontsize=10.2, fontweight="semibold")
        axs[0].set_ylabel("Manhattan distance (units)")
        axs[1].set_title("Mean drive from gate inside 33/33/33 mix", fontsize=10.2, fontweight="semibold")
        axs[1].set_ylabel("Manhattan distance (units)")
        for ax in axs:
            ax.set_xticks(np.arange(len(occs)) + w)
            ax.set_xticklabels([f"{int(o * 100)}%" for o in occs])
            ax.set_xlabel("Initial lot occupancy")
            _style_ax(ax)
        axs[0].legend(fontsize=8.2, frameon=False)
        fig.suptitle("Within-Mix Outcomes: How Individual Strategies Fare in the Same Shared Lot", fontsize=11.5, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(os.path.join(fig_dir, "within_mix_equity.png"), dpi=160)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Compute statistics and figures for ParkWise.")
    ap.add_argument("--mock", action="store_true", help="Analyze mock practice results in results_mock/.")
    args = ap.parse_args()

    out_dir = config.MOCK_RESULTS_DIR if args.mock else config.RESULTS_DIR
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    meta = {
        "analyzed_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_origin": "mock_practice" if args.mock else "real_experiment",
        "results_dir": out_dir,
        "model": config.MODEL,
        "latency_outlier_threshold_s": config.LATENCY_OUTLIER_THRESHOLD_S,
        "dimensions_analyzed": [],
    }

    dim1_summ = None
    dec_path = os.path.join(out_dir, "decisions.csv")
    if os.path.exists(dec_path) and os.path.getsize(dec_path) > 0:
        df1 = pd.read_csv(dec_path)
        runs1, traj1 = run_level(df1, group_col="condition")
        dim1_summ = summarize(runs1, group_col="condition")
        tests1 = paired_tests(runs1, DIM1_PAIRS, DIM1_TEST_METRICS, group_col="condition")
        # Rename group_a/group_b back to condition_a/condition_b for clean backwards compatibility
        tests1 = tests1.rename(columns={"group_a": "condition_a", "group_b": "condition_b"})

        runs1.to_csv(os.path.join(out_dir, "run_level.csv"), index=False)
        traj1.to_csv(os.path.join(out_dir, "step_trajectory.csv"), index=False)
        dim1_summ.round(4).to_csv(os.path.join(out_dir, "summary.csv"), index=False)
        tests1.round(5).to_csv(os.path.join(out_dir, "paired_tests.csv"), index=False)
        plot_dim1(dim1_summ, traj1, df1, fig_dir)

        lats = pd.to_numeric(df1["latency_s"], errors="coerce").dropna() if "latency_s" in df1.columns else pd.Series(dtype=float)
        outliers = df1[pd.to_numeric(df1.get("latency_s", pd.Series(dtype=float)), errors="coerce") > config.LATENCY_OUTLIER_THRESHOLD_S]
        meta["dimensions_analyzed"].append("dim1_core_conditions")
        meta["dim1"] = {
            "rows": int(len(df1)),
            "runs": int(len(runs1)),
            "conditions": sorted(df1["condition"].unique().tolist()),
            "repeats_per_cell": int(dim1_summ["n_runs"].min()) if len(dim1_summ) else 0,
            "is_mock_flag_values": sorted(df1["mock"].astype(str).unique().tolist()) if "mock" in df1.columns else [],
            "latency_outliers": [
                {
                    "condition": str(r["condition"]),
                    "occupancy": float(r["occupancy"]),
                    "repeat": int(r["repeat"]),
                    "car_id": int(r["car_id"]),
                    "latency_s": float(r["latency_s"]),
                }
                for _, r in outliers.iterrows()
            ],
            "total_llm_rows": int(df1["condition"].str.startswith("llm").sum()),
            "valid_parked_llm_rows": int((df1["condition"].str.startswith("llm") & (df1["reason"] == "ok")).sum()),
            "invalid_llm_rows": int((df1["condition"].str.startswith("llm") & (df1["reason"] == "invalid")).sum()),
        }
        print(f"Dim 1 analyzed: {len(runs1)} runs -> summary.csv, paired_tests.csv, step_trajectory.csv")
        print(dim1_summ[["condition", "occupancy", "n_runs", "mean_walk", "mean_step_imbalance", "section_imbalance", "pref_met_rate", "invalid_rate"]].round(3).to_string(index=False))

    comp_path = os.path.join(out_dir, "strategy_composition_decisions.csv")
    if os.path.exists(comp_path) and os.path.getsize(comp_path) > 0:
        df2 = pd.read_csv(comp_path)
        runs2, traj2 = run_level(df2, group_col="composition")
        summ2 = summarize(runs2, group_col="composition")
        tests2 = paired_tests(runs2, DIM2_PAIRS, DIM2_TEST_METRICS, group_col="composition")
        tests2 = tests2.rename(columns={"group_a": "composition_a", "group_b": "composition_b"})
        mix_df = within_mix_breakdown(df2)

        runs2.to_csv(os.path.join(out_dir, "strategy_run_level.csv"), index=False)
        traj2.to_csv(os.path.join(out_dir, "strategy_trajectory.csv"), index=False)
        summ2.round(4).to_csv(os.path.join(out_dir, "strategy_summary.csv"), index=False)
        tests2.round(5).to_csv(os.path.join(out_dir, "strategy_paired_tests.csv"), index=False)
        mix_df.round(4).to_csv(os.path.join(out_dir, "strategy_within_mix.csv"), index=False)
        plot_dim2(summ2, mix_df, dim1_summ, fig_dir)

        meta["dimensions_analyzed"].append("dim2_strategy_composition")
        meta["dim2"] = {
            "rows": int(len(df2)),
            "runs": int(len(runs2)),
            "compositions": sorted(df2["composition"].unique().tolist()),
            "repeats_per_cell": int(summ2["n_runs"].min()) if len(summ2) else 0,
            "decision_source": "deterministic_rule",
        }
        print(f"\nDim 2 analyzed: {len(runs2)} runs -> strategy_summary.csv, strategy_paired_tests.csv, strategy_within_mix.csv")
        print(summ2[["composition", "occupancy", "n_runs", "mean_walk", "mean_entrance_dist", "total_drive", "mean_step_imbalance"]].round(3).to_string(index=False))

    with open(os.path.join(out_dir, "analysis_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"\nSaved analysis_meta.json and figures/ in {out_dir}/")


if __name__ == "__main__":
    main()
