"""Generate the updated ParkWise centralized architecture diagram (PNG + SVG)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = "/home/antigravity/parkwise/architecture"
os.makedirs(OUT_DIR, exist_ok=True)


def box(ax, x, y, w, h, title, subtitle="", fc="#ffffff", ec="#1e293b", lw=1.25, title_color="#0f172a", sub_color="#475569", fontsize=8.4):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.002,rounding_size=0.012",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=fontsize - 1.5, color=sub_color, zorder=4, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=title_color, zorder=4)


def group_frame(ax, x, y, w, h, label, fc="#f8fafc", ec="#94a3b8"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.003,rounding_size=0.015",
        facecolor=fc, edgecolor=ec, linewidth=1.0, linestyle="--", zorder=1
    )
    ax.add_patch(patch)
    ax.text(x + 0.012, y + h - 0.012, label, ha="left", va="top", fontsize=7.4, fontweight="bold", color="#334155", zorder=2)


def arrow(ax, x1, y1, x2, y2, label="", rad=0.0, color="#334155", lw=1.15, ls="-", ly_off=0.010):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=10.5,
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=4
    )
    ax.add_patch(arr)
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my + ly_off, label, ha="center", va="bottom", fontsize=6.5, color="#334155",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92), zorder=6)


fig, ax = plt.subplots(figsize=(14.4, 8.6))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")
fig.patch.set_facecolor("white")

# Header
ax.text(0.5, 0.962, "ParkWise Centralized Multi-Agent Architecture (CrewAI + Gemini + Python)",
        ha="center", va="center", fontsize=14.2, fontweight="bold", color="#0f172a")
ax.text(0.5, 0.930, "Replacing the earlier NetLogo + n8n design  |  Two experimental dimensions with paired scenario control",
        ha="center", va="center", fontsize=9.1, color="#475569")

# Stage 1: Inputs & Config
group_frame(ax, 0.02, 0.50, 0.16, 0.365, "1. INPUTS & CONFIG", fc="#f1f5f9", ec="#64748b")
box(ax, 0.033, 0.695, 0.134, 0.125, "Experiment Config", "config.py, .env\nSeeds, 30/60/90%\n12 cars/run", fc="#ffffff", ec="#1f4e79")
box(ax, 0.033, 0.528, 0.134, 0.125, "Scenario Generator", "lot.py (60 spaces)\nSections A–D, 3×5\nManhattan dist.", fc="#ffffff", ec="#1f4e79")

# Stage 2: Centralized Controller & Simulation
group_frame(ax, 0.21, 0.50, 0.225, 0.365, "2. CENTRALIZED CONTROLLER", fc="#eff6ff", ec="#1f4e79")
box(ax, 0.225, 0.720, 0.195, 0.100, "Python Experiment\nController", "run_experiments.py\nPaired control & resume", fc="#1f4e79", ec="#0f172a", title_color="white", sub_color="#dbeafe")
box(ax, 0.225, 0.615, 0.195, 0.080, "Decision Validation Gate", "Free-space check | 1 retry\ninvalid / lot_full handling", fc="#ffffff", ec="#1f4e79")
box(ax, 0.225, 0.522, 0.195, 0.070, "Parking Lot Environment", "Live occupancy & step imbalance", fc="#ffffff", ec="#1f4e79")

# Stage 3: Decision Makers (Dim 1 & Dim 2)
group_frame(ax, 0.47, 0.47, 0.30, 0.395, "3. DECISION-MAKING LAYER (DIM 1 & DIM 2)", fc="#f0fdf4", ec="#2e7d6b")
box(ax, 0.487, 0.742, 0.266, 0.082, "Dim 2: Strategy-Composition Rules", "decide.py  |  Nearest · First-available · Entrance\n7 homogeneous & mixed populations (n=30)", fc="#ffffff", ec="#8f5b28", fontsize=8.1)
box(ax, 0.487, 0.638, 0.126, 0.085, "Driver Agent", "CrewAI Agent\nBackstory + Pref.\nLotViewTool", fc="#e6f4f1", ec="#2e7d6b", fontsize=8.1)
box(ax, 0.627, 0.638, 0.126, 0.085, "Lot Manager Agent", "CrewAI Agent\nLotMemory (hist.)\n3 Registered Tools", fc="#f3e8ff", ec="#6c3f8b", fontsize=8.1)
box(ax, 0.487, 0.548, 0.266, 0.070, "CrewAI Orchestration Layer", "llm_agents.py  |  Role · Goal · Task · Process.sequential\nRate-limit spacer (CALL_DELAY=4s) + backoff", fc="#ffffff", ec="#2e7d6b", fontsize=7.9)
box(ax, 0.487, 0.484, 0.266, 0.046, "Google Gemini API  (gemini-3.5-flash-lite)", fc="#0f172a", ec="#0f172a", title_color="white", fontsize=7.9)

# Stage 4: Data Store
group_frame(ax, 0.805, 0.50, 0.175, 0.365, "4. DATA STORAGE", fc="#fefce8", ec="#a16207")
box(ax, 0.818, 0.708, 0.149, 0.112, "Real Results Store", "results/\ndecisions.csv (432)\nstrategy_comp (7,560)", fc="#ffffff", ec="#a16207", fontsize=7.9)
box(ax, 0.818, 0.588, 0.149, 0.095, "Mock Store (Isolated)", "results_mock/\nPractice & wiring only\nNever mixed with real", fc="#fff7ed", ec="#9a3412", fontsize=7.9)
box(ax, 0.818, 0.518, 0.149, 0.050, "dim1/dim2_metadata.json", fc="#ffffff", ec="#a16207", fontsize=7.4)

# Stage 5: Analysis & Reporting (Bottom band)
group_frame(ax, 0.02, 0.085, 0.56, 0.315, "5. STATISTICAL ANALYSIS & MULTI-AGENT REPORTING", fc="#f8fafc", ec="#64748b")
box(ax, 0.036, 0.175, 0.160, 0.170, "Python Statistical\nAnalysis Engine", "analyze.py\nMean, 95% CI, Paired t\nWilcoxon, Cohen's dz\nBonferroni & Holm-Bonf.\nStep-by-step imbalance", fc="#1f4e79", ec="#0f172a", title_color="white", sub_color="#dbeafe", fontsize=8.0)
box(ax, 0.214, 0.175, 0.155, 0.170, "Summary Tables &\nPublication Figures", "summary.csv, paired_tests\nstrategy_summary.csv\nstrategy_within_mix.csv\n6 PNG figures", fc="#ffffff", ec="#475569", fontsize=8.0)
box(ax, 0.388, 0.268, 0.174, 0.077, "Research Analyst Agent", "CrewAI  |  Interprets CSVs\nNo invented statistics", fc="#e6f4f1", ec="#2e7d6b", fontsize=7.9)
box(ax, 0.388, 0.175, 0.174, 0.077, "Report Writer Agent", "CrewAI  |  Drafts report.md\nNumber-verification guard", fc="#f3e8ff", ec="#6c3f8b", fontsize=7.9)
ax.text(0.30, 0.118, "Python is the single source of truth for all numerical statistics  ·  report_verification.json audits every decimal claim",
        ha="center", va="center", fontsize=7.3, color="#475569", style="italic")

# Stage 6: Final Outputs (Bottom right)
group_frame(ax, 0.615, 0.085, 0.365, 0.315, "6. FINAL DELIVERABLES & OUTPUTS", fc="#f0f9ff", ec="#0369a1")
box(ax, 0.632, 0.240, 0.155, 0.105, "Interactive Web\nDashboard", "dashboard/app.py\nStreamlit + Plotly\n7 analytical sections", fc="#0369a1", ec="#0c4a6e", title_color="white", sub_color="#e0f2fe", fontsize=8.0)
box(ax, 0.806, 0.240, 0.155, 0.105, "Research Paper &\nDocumentation", "ParkWise_Research_Paper\nAudit, Agent Guide,\nViva & Testing Evidence", fc="#ffffff", ec="#0369a1", fontsize=7.9)
box(ax, 0.632, 0.120, 0.329, 0.086, "Versioned Deliverable Package (ParkWise_Final_Updated)", "Source code · Real & Mock CSVs · Figures · Dashboard · Docs\nUploaded to Google Drive (no .env / secrets / caches)", fc="#ffffff", ec="#166534", fontsize=7.9)

# Clean arrows with no crossing labels
arrow(ax, 0.10, 0.692, 0.10, 0.656)
arrow(ax, 0.170, 0.762, 0.222, 0.762)
arrow(ax, 0.170, 0.562, 0.222, 0.562)
arrow(ax, 0.423, 0.778, 0.484, 0.785, "Dim 2", ly_off=0.008)
arrow(ax, 0.423, 0.742, 0.484, 0.688, "Dim 1", ly_off=-0.015)
arrow(ax, 0.550, 0.636, 0.550, 0.620)
arrow(ax, 0.690, 0.636, 0.690, 0.620)
arrow(ax, 0.620, 0.546, 0.620, 0.532)
arrow(ax, 0.484, 0.655, 0.423, 0.655, "JSON pick", ly_off=0.006)
arrow(ax, 0.322, 0.613, 0.322, 0.594)
# Top corridor arrow from Controller to Data Storage (clears Frame 3 cleanly!)
arrow(ax, 0.322, 0.822, 0.892, 0.822, "Save complete paired runs (atomic CSV)", rad=-0.08, ly_off=0.032)
# Data Storage down to Analysis Engine
arrow(ax, 0.892, 0.515, 0.116, 0.348, "Load real / mock CSVs separately", rad=-0.03, color="#475569", ls="--", ly_off=0.008)
arrow(ax, 0.198, 0.260, 0.212, 0.260)
arrow(ax, 0.371, 0.305, 0.386, 0.305)
arrow(ax, 0.475, 0.266, 0.475, 0.254)
arrow(ax, 0.564, 0.213, 0.804, 0.285, color="#0369a1")
arrow(ax, 0.292, 0.348, 0.709, 0.348, "Live CSVs", rad=-0.055, color="#0369a1", ls="-", ly_off=0.025)
arrow(ax, 0.709, 0.238, 0.709, 0.208)
arrow(ax, 0.883, 0.238, 0.883, 0.208)

# Footer
ax.text(0.5, 0.032,
        "Architecture Type: Centralized  |  Course: Agent-Based Modelling, UET Lahore  |  Primary Real LLM Dataset: 432 decisions (n=3)  |  Strategy-Composition Dataset: 7,560 decisions (n=30)",
        ha="center", va="center", fontsize=8.0, color="#475569")

fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(OUT_DIR, "ParkWise_Architecture_v5.png"), dpi=180, bbox_inches="tight", facecolor="white")
fig.savefig(os.path.join(OUT_DIR, "ParkWise_Architecture_v5.svg"), bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Saved ParkWise_Architecture_v5.png and .svg")
