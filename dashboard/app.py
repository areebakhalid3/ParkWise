"""ParkWise — Editorial research results dashboard.

Dimension 1 is loaded only from config.RESULTS_DIR.
Dimension 2 is loaded only from experiment_results/real.
Run from the project root: streamlit run dashboard/app.py
"""
import json
import os
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv(os.path.join(PROJECT_ROOT, ".env"), override=True)

SOURCE_DIR = os.path.join(PROJECT_ROOT, "source_code")

for path in (PROJECT_ROOT, SOURCE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import config
from lot import SPACES, GATE, DESTINATIONS, SECTIONS, make_scenario
from simulate import (
    run_simulation, summarize, SimulationError, INTERACTIVE_STRATEGIES, LLM_STRATEGIES,
    MIN_CARS, MAX_CARS, run_composition, COMPOSITION_LABELS,
)
from parking_view import show_parking
import views


# ---------------------------------------------------------------------------
# Page and visual system
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ParkWise | Research",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

:root {
  --paper: #12181c;
  --ink: #e8eeed;
  --muted: #a9b8b6;
  --line: #2b373e;
  --teal: #2dd4bf;
  --teal-soft: #173a37;
  --rust: #b56b4d;
  --navy: #7fa8c4;
}
.stApp { background: var(--paper); color: var(--ink); }
[data-testid="stHeader"] { background: rgba(18,24,28,.94); }
.block-container { max-width: 1440px; padding: 2.25rem 3.4rem 4rem; }
h1, h2, h3, p, label { color: var(--ink); }
h1 {
  font-family: 'Playfair Display', Georgia, serif !important;
  font-weight: 600 !important; letter-spacing: -.035em !important;
  font-size: clamp(2.15rem, 4vw, 3.35rem) !important;
  line-height: 1.08 !important; margin: .15rem 0 .7rem !important;
}
h2 {
  font-family: 'DM Sans', sans-serif !important; font-weight: 600 !important;
  font-size: 1.32rem !important; letter-spacing: -.025em !important;
  margin-top: 1.7rem !important;
}
h3 { font-family: 'DM Sans', sans-serif !important; font-size: 1.02rem !important; font-weight: 600 !important; }
p, li, label, .stMarkdown { font-family: 'DM Sans', sans-serif; }
[data-testid="stSidebar"] { background: #1a2227; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] > div:first-child { padding-top: 1.5rem; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { font-size: .91rem; }
[data-testid="stSidebar"] [data-testid="stRadio"] > div { gap: .18rem; }
[data-testid="stSidebar"] [data-testid="stRadio"] label p { font-weight: 500; }
[data-testid="stMetric"] {
  background: transparent; padding: .2rem 0 .65rem;
  border-bottom: 1px solid var(--line);
}
[data-testid="stMetricLabel"] { color: var(--muted) !important; font-size: .76rem !important; text-transform: uppercase; letter-spacing: .08em; }
[data-testid="stMetricValue"] { color: var(--ink) !important; font-family: 'DM Sans',sans-serif; font-weight: 600; }
.stTabs [data-baseweb="tab-list"] { gap: 1.2rem; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { background: transparent; padding: .55rem .1rem; }
.stTabs [aria-selected="true"] { color: var(--teal) !important; border-bottom-color: var(--teal) !important; }
.stButton button, .stDownloadButton button {
  border-radius: 3px; border: 1px solid #aebbb6; background: transparent;
  color: var(--ink); font-weight: 600;
}
.stButton button:hover, .stDownloadButton button:hover { border-color: var(--teal); color: var(--teal); }
.stButton button[kind="primary"] { background: var(--teal); border-color: var(--teal); color: #06211d; }
.stButton button[kind="primary"] p { color: #06211d; }
.stButton button[kind="primary"]:hover { background: var(--navy); color: #06211d; }
.stSelectbox [data-baseweb="select"] > div, .stRadio [role="radiogroup"] { border-radius: 2px; }
hr { border-color: var(--line); }
.pw-eyebrow {
  color: var(--teal); font: 500 .69rem 'DM Mono', monospace;
  letter-spacing: .14em; text-transform: uppercase; margin-bottom: .7rem;
}
.pw-deck { color: #b9c6c4; font-size: 1.04rem; line-height: 1.65; max-width: 850px; margin: .2rem 0 1.7rem; }
.pw-question {
  border-left: 3px solid var(--teal); padding: .55rem 0 .65rem 1.25rem;
  margin: 1.7rem 0 1.8rem; max-width: 1040px;
  font: 600 clamp(1.35rem,2.3vw,2.05rem)/1.32 'Playfair Display', Georgia, serif;
  color: var(--ink);
}
.pw-sectionline { display:flex; align-items:center; gap:.8rem; margin:2.1rem 0 .7rem; }
.pw-sectionno { color:var(--rust); font:500 .72rem 'DM Mono',monospace; letter-spacing:.08em; }
.pw-sectiontitle { font:600 1.03rem 'DM Sans',sans-serif; color:var(--ink); }
.pw-caption { color:var(--muted); font-size:.83rem; line-height:1.55; }
.pw-rule { border-top:1px solid var(--line); margin:1.15rem 0 1.25rem; }
.pw-finding { padding:.25rem 0 .9rem; border-bottom:1px solid var(--line); }
.pw-finding strong { color:var(--teal); font-weight:600; }
.pw-finding p { margin:.25rem 0 0; color:#b9c6c4; font-size:.9rem; line-height:1.55; }
.pw-bigfinding { font:500 1.4rem/1.35 'Playfair Display',Georgia,serif; color:var(--ink); }
.pw-mono { font-family:'DM Mono',monospace; font-size:.76rem; color:var(--muted); }
.pw-legend { display:flex; flex-wrap:wrap; gap:1rem; margin:.55rem 0 1rem; color:#b9c6c4; font-size:.78rem; }
.pw-legend span { display:flex; align-items:center; gap:.38rem; }
.pw-swatch { display:inline-block; width:10px; height:10px; border-radius:50%; }
div[data-testid="stDataFrame"] { border:1px solid var(--line); }
.stAlert { border-radius:2px; }
@media (max-width: 900px) {
  .block-container { padding: 1.3rem 1.1rem 3rem; }
}
[data-testid="stSidebar"] { background: #1f262b; }
[data-testid="stSidebar"] * { color: #e8eeed !important; }
.stApp { background: #12181c; }
[data-testid="stHeader"] { background: #12181c !important; }
.stButton button[kind="primary"], .stButton button[kind="primary"] p { color: #06211d !important; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

INK = "#e8eeed"
MUTED = "#a9b8b6"
LINE = "#2b373e"
TEAL = "#2dd4bf"
RUST = "#b56b4d"
NAVY = "#7fa8c4"
DIM1_COLORS = {
    "Nearest-space": "#7fa8c4",
    "First-available": "#b56b4d",
    "Selfish LLM drivers": "#2dd4bf",
    "Managed lot (LLM)": "#8b8d73",
}
DIM2_OCC_COLORS = {"30%": "#2dd4bf", "60%": "#7fa8c4", "90%": "#b56b4d"}
DIM2_ORDER = [
    "comp_100_nearest", "comp_100_first", "comp_100_entrance",
    "comp_50N_50F", "comp_50N_50E", "comp_50F_50E", "comp_33N_33F_33E",
]
OCCUPANCY_ORDER = [0.3, 0.6, 0.9]


# ---------------------------------------------------------------------------
# Data access — deliberately separate source directories
# ---------------------------------------------------------------------------
dim1_dir = os.path.join(PROJECT_ROOT, config.RESULTS_DIR)
dim2_dir = os.path.join(PROJECT_ROOT, "experiment_results", "real")


@st.cache_data(show_spinner=False)
def load_csv(data_dir, filename):
    path = os.path.join(data_dir, filename)
    if not os.path.isfile(path):
        return None
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        st.warning(f"Could not read {filename} from {data_dir}: {exc}")
        return None


@st.cache_data(show_spinner=False)
def load_json(data_dir, filename):
    path = os.path.join(data_dir, filename)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        st.warning(f"Could not read {filename}: {exc}")
        return None


summary_df = load_csv(dim1_dir, "summary.csv")
run_df = load_csv(dim1_dir, "run_level.csv")
paired_df = load_csv(dim1_dir, "paired_tests.csv")
step_df = load_csv(dim1_dir, "step_trajectory.csv")
decisions_df = load_csv(dim1_dir, "decisions.csv")
meta_json = load_json(dim1_dir, "analysis_meta.json")

strat_summary_df = load_csv(dim2_dir, "strategy_summary.csv")
strat_run_df = load_csv(dim2_dir, "strategy_run_level.csv")
strat_paired_df = load_csv(dim2_dir, "strategy_paired_tests.csv")
strat_within_df = load_csv(dim2_dir, "strategy_within_mix.csv")
strat_traj_df = load_csv(dim2_dir, "strategy_trajectory.csv")
strat_decisions_df = load_csv(dim2_dir, "strategy_composition_decisions.csv")


def label_for(key):
    return config.LABELS.get(key, key)


def section_heading(number, title, caption=None):
    st.markdown(
        f'<div class="pw-sectionline"><span class="pw-sectionno">{number}</span>'
        f'<span class="pw-sectiontitle">{title}</span></div>',
        unsafe_allow_html=True,
    )
    if caption:
        st.markdown(f'<div class="pw-caption">{caption}</div>', unsafe_allow_html=True)


def editorial_note(title, body):
    st.markdown(
        f'<div class="pw-finding"><div class="pw-mono">{title}</div><p>{body}</p></div>',
        unsafe_allow_html=True,
    )


def style_fig(fig, height=430, bottom=70, top=62):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=58, r=28, t=top, b=bottom),
        font=dict(family="DM Sans, sans-serif", size=12, color=INK),
        title=dict(font=dict(family="DM Sans, sans-serif", size=15, color=INK), x=0, xanchor="left"),
        legend=dict(
            orientation="h", yanchor="top", y=-.2, xanchor="left", x=0,
            title_text="", font=dict(size=11, color=MUTED),
        ),
        hoverlabel=dict(bgcolor="#1a2227", bordercolor=LINE, font=dict(family="DM Sans", color=INK)),
    )
    fig.update_xaxes(showgrid=False, linecolor=LINE, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor="#1a2227", zeroline=False, linecolor=LINE, tickfont=dict(color=MUTED))
    return fig


def numeric_metric_options(df, candidates):
    """Return only metrics present in the CSV with at least one finite numeric value."""
    if df is None:
        return {}
    available = {}
    for label, (column, fmt, hint, direction) in candidates.items():
        if column in df.columns and pd.to_numeric(df[column], errors="coerce").notna().any():
            available[label] = (column, fmt, hint, direction)
    return available


def occupancy_label(value):
    try:
        return f"{int(round(float(value) * 100))}%"
    except (TypeError, ValueError):
        return str(value)


# ---------------------------------------------------------------------------
# Sidebar — quiet section index
# ---------------------------------------------------------------------------
st.sidebar.markdown('<div class="pw-eyebrow">Research interface</div>', unsafe_allow_html=True)
st.sidebar.markdown(
    "<div style='font:600 1.75rem \"Playfair Display\",Georgia,serif;color:#e8eeed;margin-bottom:.2rem'>ParkWise</div>",
    unsafe_allow_html=True,
)
st.sidebar.caption("Individual choice · collective efficiency")
st.sidebar.markdown("---")
PAGES = {
    "01  Overview": "01", "02  Parking Facility": "02", "03  Run Simulation": "06",
    "04  Decision Inspector": "07", "05  Strategy Comparison": "compare", "06  Insights & Research": "05",
}
page = st.sidebar.radio("Navigate", list(PAGES), key="page", label_visibility="collapsed")
nav = PAGES[page]
if nav == "compare":
    view = st.radio("Comparison", ["Dimension 1 · Strategies", "Dimension 2 · Compositions"], horizontal=True)
    nav = "03" if view.startswith("Dimension 1") else "04"


def go_to(name):
    st.session_state["page"] = name


dim1_runs = int(len(run_df)) if run_df is not None else 0
dim2_runs = int(len(strat_run_df)) if strat_run_df is not None else 0


st.sidebar.markdown("---")

if summary_df is None and strat_summary_df is None and nav not in ("02", "06", "07"):
    st.error(
        "No analyzed summary data could be loaded. Check the two configured dataset directories. "
        f"Dimension 1: `{dim1_dir}` · Dimension 2: `{dim2_dir}`."
    )
    st.stop()


# ===========================================================================
# 01 — OVERVIEW
# ===========================================================================
if nav.startswith("01"):
    st.markdown('<div class="pw-eyebrow">ParkWise / Research results / 2026</div>', unsafe_allow_html=True)
    st.title("The parking choice problem")
    st.markdown(
        '<div class="pw-question">“Do parking choices that are best for individual drivers also produce '
        'the most efficient outcome for the overall parking system?”</div>',
        unsafe_allow_html=True,
    )

    a, b, _ = st.columns([1, 1, 2])
    a.button("Run a simulation", type="primary", on_click=go_to, args=("03  Run Simulation",))
    b.button("Compare strategies", on_click=go_to, args=("05  Strategy Comparison",))
    show_parking(sorted(make_scenario(0.6, 0, 1, config.BASE_SEED)[0].occupied))
    left, right = st.columns([1.15, .85], gap="large")
    with left:
        section_heading("A", "Two experimental dimensions")
        st.markdown(
            "**01 / Individual rules and AI agents**  \n"
            "Four decision conditions are compared at three starting occupancy levels: "
            "Nearest-space, First-available, Selfish LLM drivers, and Managed lot (LLM)."
        )
        st.markdown(
            "**02 / Homogeneous and mixed strategy populations**  \n"
            "Seven compositions combine nearest, first-available, and entrance-oriented "
            "drivers, again tested at 30%, 60%, and 90% initial occupancy."
        )
    with right:
        section_heading("STUDY FRAME", "The experimental setting")
        st.markdown(
            '<div class="pw-bigfinding">60 <span style="font-size:.9rem;color:#a9b8b6">spaces</span></div>'
            '<div class="pw-rule"></div>'
            '<div class="pw-mono">4 SECTIONS · A / B / C / D · 15 SPACES EACH</div>'
            '<div class="pw-rule"></div>'
            '<div class="pw-bigfinding">3 <span style="font-size:.9rem;color:#a9b8b6">initial occupancy levels</span></div>'
            '<div class="pw-mono">30% · 60% · 90%</div>',
            unsafe_allow_html=True,
        )

    section_heading("B", "What the results indicate")
    if summary_df is not None and {"condition", "occupancy", "mean_walk", "mean_step_imbalance"}.issubset(summary_df.columns):
        d1 = summary_df.copy()
        d1["mean_walk"] = pd.to_numeric(d1["mean_walk"], errors="coerce")
        d1["mean_step_imbalance"] = pd.to_numeric(d1["mean_step_imbalance"], errors="coerce")
        d1["occ_pct"] = (pd.to_numeric(d1["occupancy"], errors="coerce") * 100).round().astype("Int64")
        nearest = d1[d1["condition"].eq("nearest")]
        managed = d1[d1["condition"].eq("llm_manager")]
        f1 = nearest["mean_walk"].notna().all() and len(nearest) > 0
        f2 = managed["mean_step_imbalance"].notna().all() and len(managed) > 0
        c1, c2 = st.columns(2, gap="large")
        with c1:
            if f1:
                st.markdown("**Individual cost / walking distance**")
                st.markdown(
                    '<div class="pw-bigfinding">Nearest-space</div>'
                    '<div class="pw-caption">The baseline condition to examine for short driver-to-destination walks. '
                    'Its relative performance is compared across all available occupancy levels below.</div>',
                    unsafe_allow_html=True,
                )
            else:
                editorial_note("INDIVIDUAL COST", "Walking-distance summary values are incomplete.")
        with c2:
            if f2:
                st.markdown("**System behaviour / section balance**")
                st.markdown(
                    '<div class="pw-bigfinding">Managed allocation</div>'
                    '<div class="pw-caption">The coordinated condition is evaluated against section imbalance, '
                    'a system-level measure rather than an individual travel cost.</div>',
                    unsafe_allow_html=True,
                )
            else:
                editorial_note("SYSTEM BEHAVIOUR", "Section-imbalance summary values are incomplete.")
    else:
        st.info("Dimension 1 summary does not contain the expected comparison columns.")

    if strat_summary_df is not None:
        section_heading("C", "A second question: what happens when strategies mix?")
        st.markdown(
            "Dimension 2 describes outcomes across seven strategy compositions. "
            "It is a descriptive experiment; it should not be read as evidence of statistical significance."
        )
        if "occupancy" in strat_summary_df.columns:
            levels = sorted(pd.to_numeric(strat_summary_df["occupancy"], errors="coerce").dropna().unique())
            st.markdown(
                '<div class="pw-mono">INITIAL OCCUPANCY LEVELS</div>' +
                "  /  ".join(occupancy_label(x) for x in levels),
                unsafe_allow_html=True,
            )


# ===========================================================================
# 02 — FACILITY AND METHOD
# ===========================================================================
elif nav.startswith("02"):
    st.markdown('<div class="pw-eyebrow">02 / Facility and method</div>', unsafe_allow_html=True)
    st.title("A shared facility, four sections")

    a, b, c = st.columns([1, 1, 1], gap="large")
    with a:
        section_heading("01", "Facility")
        st.markdown("60 spaces arranged as four 15-space sections: A, B, C and D.")
    with b:
        section_heading("02", "Driver agent")
        st.markdown("The selfish LLM driver selects a space according to an individual preference.")
    with c:
        section_heading("03", "Lot manager")
        st.markdown("The managed agent uses section-load memory to consider the distribution of occupancy.")

    with st.expander("Decision rules"):
        st.markdown(
            "**Decision rules.** *Nearest* takes the shortest walk to the driver's door; *First available* takes the "
            "first free space from A01 to D15; *Entrance* takes the space closest to the main entrance. Vehicles "
            "arrive one at a time and each choice updates the lot before the next."
        )
    section_heading("04", "Interactive facility plan")
    occ_preview = st.radio(
        "Initial occupancy",
        OCCUPANCY_ORDER,
        format_func=lambda x: f"{int(x * 100)}%",
        horizontal=True,
        key="lot_occupancy",
    )
    lot_sample, _ = make_scenario(occ_preview, 1, config.CARS_PER_RUN, config.BASE_SEED)
    occupied_ids = set(lot_sample.occupied)
    show_parking(sorted(occupied_ids))


# ===========================================================================
# 03 — DIMENSION 1
# ===========================================================================
elif nav.startswith("03"):
    views.compare_page(1)
    st.markdown('<div class="pw-eyebrow">05 / Strategy comparison · Dimension 1</div>', unsafe_allow_html=True)
    st.subheader("Individual rules and AI agents")

    if summary_df is None:
        st.error(f"Dimension 1 summary data not found in `{dim1_dir}`.")
    else:
        required = {"condition", "occupancy"}
        if not required.issubset(summary_df.columns):
            st.error("Dimension 1 summary is missing condition or occupancy columns.")
        else:
            df1 = summary_df.copy()
            df1["Strategy"] = df1["condition"].map(label_for)
            df1["Occupancy"] = pd.to_numeric(df1["occupancy"], errors="coerce") * 100
            df1["Occupancy"] = df1["Occupancy"].map(lambda x: f"{x:.0f}%" if pd.notna(x) else "Unknown")
            occ_order = [f"{int(x*100)}%" for x in OCCUPANCY_ORDER]
            strategy_order = [label_for(k) for k in ["nearest", "first_available", "llm_selfish", "llm_manager"]]

            metric_specs = [
                ("01", "Mean walking distance", "mean_walk", "Mean walking distance (grid units)", "Driver cost · lower is shorter"),
                ("02", "Mean step section imbalance", "mean_step_imbalance", "Mean step imbalance (SD of section fill rates)", "System distribution during arrivals · lower is more balanced"),
                ("03", "Preference satisfaction", "pref_met_rate", "Drivers whose stated preference was met (%)", "Preference alignment · interpret alongside the strategy definitions"),
            ]
            for number, title, column, axis_title, caption in metric_specs:
                if column not in df1.columns or not pd.to_numeric(df1[column], errors="coerce").notna().any():
                    section_heading(number, title, f"{column} is not available in the loaded summary.")
                    continue
                section_heading(number, title, caption)
                df1[column] = pd.to_numeric(df1[column], errors="coerce")
                fig = go.Figure()
                for strategy in strategy_order:
                    sub = df1[df1["Strategy"].eq(strategy)].copy()
                    sub["sort_occ"] = sub["Occupancy"].map({v: i for i, v in enumerate(occ_order)})
                    sub = sub.sort_values("sort_occ")
                    if sub.empty:
                        continue
                    error_col = f"{column}_ci95"
                    error = None
                    if error_col in sub.columns:
                        vals = pd.to_numeric(sub[error_col], errors="coerce")
                        if vals.notna().any():
                            error = dict(type="data", array=vals.fillna(0), visible=True, thickness=1)
                    fig.add_trace(go.Scatter(
                        x=sub["Occupancy"], y=sub[column], mode="lines+markers",
                        name=strategy, line=dict(color=DIM1_COLORS.get(strategy, MUTED), width=2.4),
                        marker=dict(size=9, color=DIM1_COLORS.get(strategy, MUTED), line=dict(color="#fff", width=1)),
                        error_y=error,
                        hovertemplate=f"<b>{strategy}</b><br>Occupancy: %{{x}}<br>Value: %{{y:.3f}}<extra></extra>",
                    ))
                fig.update_layout(
                    title=title, xaxis_title="Initial occupancy", yaxis_title=axis_title,
                    height=390, margin=dict(l=65, r=25, t=60, b=80),
                    legend=dict(orientation="h", y=-.24, x=0, title_text=""),
                )
                if column == "pref_met_rate":
                    fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
                style_fig(fig, height=390, bottom=85)
                st.plotly_chart(fig, use_container_width=True)

            st.markdown('<div class="pw-rule"></div>', unsafe_allow_html=True)
            st.markdown("**Reading the comparison**")
            st.markdown(
                "Walking distance represents an individual driver cost. Step section imbalance represents "
                "how evenly occupied spaces are distributed across the four sections during arrivals. "
                "These outcomes describe different objectives and should not be collapsed into one score."
            )


# ===========================================================================
# 04 — DIMENSION 2
# ===========================================================================
    with st.expander("What do these metrics mean?"):
        st.markdown(
            "- **Walking distance:** grid units from the space to the driver's door. Lower is better for the driver.\n"
            "- **Section imbalance:** how unevenly sections A–D are filled. Zero means equal fill rates.\n"
            "- **Preference satisfaction:** share of drivers whose space best matched their stated preference."
        )

elif nav.startswith("04"):
    views.compare_page(2)
    st.markdown('<div class="pw-eyebrow">05 / Strategy comparison · Dimension 2</div>', unsafe_allow_html=True)
    st.subheader("When parking strategies mix")

    if strat_summary_df is None:
        st.error(f"Dimension 2 summary data not found in `{dim2_dir}`.")
    else:
        df2 = strat_summary_df.copy()
        if not {"composition", "occupancy"}.issubset(df2.columns):
            st.error("Dimension 2 summary is missing composition or occupancy columns.")
        else:
            df2["Composition"] = df2["composition"].map(label_for)
            df2["Occupancy"] = pd.to_numeric(df2["occupancy"], errors="coerce")
            composition_labels = [label_for(k) for k in DIM2_ORDER]
            candidate_metrics = {
                "Mean walking distance (grid units)": ("mean_walk", ".2f", "Lower = shorter walks for drivers", "lower"),
                "Final section imbalance (SD)": ("section_imbalance", ".3f", "Lower = more balanced at the end of a run", "lower"),
                "Mean step section imbalance (SD)": ("mean_step_imbalance", ".3f", "Lower = more balanced during arrivals", "lower"),
                "Mean entrance distance (grid units)": ("mean_entrance_dist", ".2f", "Lower = closer to the main entrance", "lower"),
                "Total driving distance (grid units)": ("total_drive", ".1f", "Lower = less total driving distance", "lower"),
                "Parking success rate": ("success_rate", ".1%", "Higher = more arrivals successfully parked", "higher"),
                "Final lot utilisation": ("utilisation", ".1%", "Higher = more of the facility is occupied", "higher"),
                "Preference satisfaction rate": ("pref_met_rate", ".1%", "Equals 1.0 by construction; not independent evidence of superiority", "higher"),
            }
            metric_options = numeric_metric_options(df2, candidate_metrics)
            if not metric_options:
                st.warning("No supported numeric metric columns with usable values were found in strategy_summary.csv.")
            else:
                selected_metric = st.selectbox(
                    "Metric shown in matrix",
                    list(metric_options.keys()),
                    index=list(metric_options.keys()).index("Mean walking distance (grid units)")
                    if "Mean walking distance (grid units)" in metric_options else 0,
                    key="dim2_metric",
                )
                metric_col, fmt, metric_hint, direction = metric_options[selected_metric]
                section_heading("A", "Composition × occupancy matrix", metric_hint)

                valid = df2[["Composition", "Occupancy", metric_col]].copy()
                valid[metric_col] = pd.to_numeric(valid[metric_col], errors="coerce")
                valid = valid.dropna(subset=["Composition", "Occupancy", metric_col])
                valid["Occupancy label"] = valid["Occupancy"].map(occupancy_label)
                valid = valid[valid["Composition"].isin(composition_labels)]
                matrix = valid.pivot_table(
                    index="Composition", columns="Occupancy label", values=metric_col, aggfunc="mean"
                )
                matrix = matrix.reindex(index=composition_labels)
                occ_labels = [f"{int(x*100)}%" for x in OCCUPANCY_ORDER]
                matrix = matrix.reindex(columns=occ_labels)
                z = matrix.to_numpy(dtype=float)
                text_values = []
                for row in z:
                    text_values.append([
                        "—" if pd.isna(value) else (f"{value:.1%}" if fmt.endswith("%") else format(value, fmt))
                        for value in row
                    ])
                finite = z[~pd.isna(z)]
                if len(finite):
                    low_is_good = direction == "lower"
                    colorscale = [
                        [0.0, "#173a37" if low_is_good else "#3a2a22"],
                        [0.5, "#1a2227"],
                        [1.0, "#3a2a22" if low_is_good else "#173a37"],
                    ]
                    fig_hm = go.Figure(data=go.Heatmap(
                        z=z, x=occ_labels, y=matrix.index.tolist(),
                        text=text_values, texttemplate="%{text}",
                        colorscale=colorscale, showscale=True,
                        colorbar=dict(title=selected_metric, thickness=12, outlinewidth=0, tickfont=dict(color=MUTED)),
                        hovertemplate="Composition: %{y}<br>Occupancy: %{x}<br>Value: %{z:.4f}<extra></extra>",
                        xgap=3, ygap=3,
                    ))
                    fig_hm.update_layout(
                        title=f"{selected_metric} by composition and initial occupancy",
                        height=500, margin=dict(l=20, r=25, t=65, b=55),
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(family="DM Sans", color=INK),
                    )
                    fig_hm.update_xaxes(side="top", title="Initial occupancy", showgrid=False)
                    fig_hm.update_yaxes(title="", autorange="reversed", showgrid=False, tickfont=dict(size=11))
                    st.plotly_chart(fig_hm, use_container_width=True)
                else:
                    st.info("The selected metric has no usable values for the seven compositions.")

                st.markdown(
                    '<div class="pw-caption">Cells show the mean values from the CSV summary. '
                    'A dash indicates that the source data has no usable value for that combination.</div>',
                    unsafe_allow_html=True,
                )

                section_heading("B", "Individual–collective trade-off")
                trade_cols = {"mean_walk", "section_imbalance"}
                if trade_cols.issubset(df2.columns):
                    trade = df2.copy()
                    trade["mean_walk"] = pd.to_numeric(trade["mean_walk"], errors="coerce")
                    trade["section_imbalance"] = pd.to_numeric(trade["section_imbalance"], errors="coerce")
                    trade["Occupancy label"] = pd.to_numeric(trade["occupancy"], errors="coerce").map(occupancy_label)
                    trade = trade.dropna(subset=["mean_walk", "section_imbalance", "Occupancy label"])
                    trade = trade[trade["composition"].isin(DIM2_ORDER)]
                    fig_trade = px.scatter(
                        trade, x="mean_walk", y="section_imbalance",
                        color="Occupancy label", symbol="Occupancy label",
                        hover_name="Composition",
                        hover_data={"composition": False, "mean_walk": ":.3f", "section_imbalance": ":.4f"},
                        color_discrete_map=DIM2_OCC_COLORS,
                        category_orders={"Occupancy label": ["30%", "60%", "90%"]},
                        labels={
                            "mean_walk": "Mean walking distance (grid units) · lower is shorter",
                            "section_imbalance": "Final section imbalance (SD) · lower is more balanced",
                            "Occupancy label": "Initial occupancy",
                        },
                        title="Walking distance versus final section imbalance",
                    )
                    fig_trade.update_traces(marker=dict(size=11, line=dict(width=1, color="#fff")))
                    style_fig(fig_trade, height=460, bottom=90)
                    st.plotly_chart(fig_trade, use_container_width=True)
                else:
                    st.info("Trade-off chart requires mean_walk and section_imbalance columns.")

                section_heading("C", "Interpretation notes")
                # Surface the principal descriptive patterns from the actual table.
                walk_data = df2.copy()
                walk_data["mean_walk"] = pd.to_numeric(walk_data.get("mean_walk"), errors="coerce")
                walk_data["occupancy"] = pd.to_numeric(walk_data["occupancy"], errors="coerce")
                imbalance_data = df2.copy()
                imbalance_data["section_imbalance"] = pd.to_numeric(imbalance_data.get("section_imbalance"), errors="coerce")
                imbalance_data["occupancy"] = pd.to_numeric(imbalance_data["occupancy"], errors="coerce")
                key_cols = st.columns(2, gap="large")
                with key_cols[0]:
                    if {"mean_walk", "occupancy", "composition"}.issubset(walk_data.columns):
                        nearest_rows = walk_data[walk_data["composition"].eq("comp_100_nearest")].dropna(subset=["mean_walk", "occupancy"])
                        if not nearest_rows.empty:
                            levels_text = ", ".join(
                                f"{occupancy_label(row.occupancy)} ({row.mean_walk:.2f})"
                                for row in nearest_rows.sort_values("occupancy").itertuples()
                            )
                            editorial_note("WALKING DISTANCE / 100% NEAREST", f"Mean walking distance by initial occupancy: {levels_text} grid units.")
                with key_cols[1]:
                    if {"section_imbalance", "occupancy", "composition"}.issubset(imbalance_data.columns):
                        low_occ = imbalance_data[imbalance_data["occupancy"].isin([.3, .6])].dropna(subset=["section_imbalance"])
                        for occ_value in [.3, .6]:
                            subset = low_occ[low_occ["occupancy"].eq(occ_value)]
                            if not subset.empty:
                                best = subset.loc[subset["section_imbalance"].idxmin()]
                                editorial_note(
                                    f"SECTION BALANCE / {occupancy_label(occ_value)}",
                                    f"{label_for(best['composition'])} has the lowest mean final section imbalance ({best['section_imbalance']:.3f}) in this occupancy condition."
                                )
                if metric_col == "pref_met_rate":
                    st.info(
                        "Preference satisfaction is 1.0 by construction because strategy definitions and preference "
                        "definitions are aligned. It is not independent evidence that one composition is superior."
                    )
                if (pd.to_numeric(df2["occupancy"], errors="coerce") == .9).any():
                    st.info(
                        "At 90% initial occupancy, 54 of 60 spaces are already occupied. "
                        "Only six spaces remain available for twelve arrivals, so not every arrival can park."
                    )
                if metric_col in {"mean_walk", "section_imbalance"}:
                    st.caption("The matrix supports descriptive comparison. Do not infer statistical significance from these means.")


# ===========================================================================
# 05 — ADVANCED ANALYSIS
# ===========================================================================
    with st.expander("The seven compositions, and how to read the charts"):
        st.dataframe(pd.DataFrame([
            {"Composition": label, **config.STRATEGY_COMPOSITIONS[key]} for key, label in COMPOSITION_LABELS.items()
        ]), use_container_width=True, hide_index=True)
        st.markdown("**Heatmap:** each cell is one composition at one starting occupancy; compare cells within a column. "
                    "**Scatter:** points further left mean shorter walks and lower points mean a more even lot. "
                    "Dimension 2 is descriptive; no statistical significance is claimed.")

elif nav.startswith("05"):
    views.insights_page()
    st.markdown("**Research question:** Do parking choices that are best for individual drivers also produce "
                "the most efficient outcome for the overall parking system?")
    with st.expander("Method and architecture"):
        st.graphviz_chart('digraph{rankdir=LR;node[shape=box,style=rounded];"Seeded scenario"->"Arriving driver"->'
                          '"Rule or Gemini agent"->"Validated space"->"Lot update"->"Metrics";"Lot update"->"Arriving driver"}')
    st.markdown('<div class="pw-eyebrow">06 / Insights and research</div>', unsafe_allow_html=True)
    st.subheader("Tests, trajectories and data")

    tab_stats, tab_occ, tab_data, tab_cfg = st.tabs([
        "Statistical tests", "Occupancy trajectories", "Raw data & reports", "Experiment config",
    ])

    with tab_stats:
        st.caption("Paired comparisons reported by the analysis pipeline. The dashboard does not recalculate these tests.")
        test_dim = st.radio(
            "Dataset", ["Dimension 1 (AI vs. rules)", "Dimension 2 (mixed strategies)"],
            horizontal=True, key="advanced_test_dataset",
        )
        tdf = paired_df if test_dim.startswith("Dimension 1") else strat_paired_df
        if tdf is not None and not tdf.empty:
            if "metric" in tdf.columns:
                metric_opts = sorted(tdf["metric"].dropna().astype(str).unique())
                sel_metric = st.selectbox("Metric filter", ["All"] + metric_opts, key="advanced_metric_filter")
                view_tdf = tdf if sel_metric == "All" else tdf[tdf["metric"].astype(str).eq(sel_metric)]
            else:
                view_tdf = tdf
            st.dataframe(view_tdf, use_container_width=True, height=430, hide_index=True)
            st.download_button(
                "Download displayed test results",
                data=view_tdf.to_csv(index=False).encode("utf-8"),
                file_name="dimension_1_paired_tests.csv" if test_dim.startswith("Dimension 1") else "dimension_2_paired_tests.csv",
                mime="text/csv",
                key="download_tests",
            )
        else:
            st.info("Paired test results are not available for this dataset.")

    with tab_occ:
        st.caption("Mean section imbalance by arrival number, grouped over available runs.")
        if step_df is not None and {"occupancy", "condition", "car_id", "step_imbalance"}.issubset(step_df.columns):
            occ_values = sorted(pd.to_numeric(step_df["occupancy"], errors="coerce").dropna().unique())
            if occ_values:
                occ_sel = st.selectbox(
                    "Initial occupancy", occ_values,
                    format_func=lambda x: occupancy_label(x), key="trajectory_occupancy",
                )
                sub = step_df.copy()
                sub["occupancy"] = pd.to_numeric(sub["occupancy"], errors="coerce")
                sub["car_id"] = pd.to_numeric(sub["car_id"], errors="coerce")
                sub["step_imbalance"] = pd.to_numeric(sub["step_imbalance"], errors="coerce")
                sub = sub[sub["occupancy"].eq(occ_sel)].dropna(subset=["car_id", "step_imbalance"])
                sub = sub.groupby(["condition", "car_id"], as_index=False)["step_imbalance"].mean()
                sub["Strategy"] = sub["condition"].map(label_for)
                fig_t = px.line(
                    sub, x="car_id", y="step_imbalance", color="Strategy",
                    color_discrete_map=DIM1_COLORS, markers=True,
                    labels={
                        "car_id": "Arriving vehicle number",
                        "step_imbalance": "Mean section imbalance (SD)",
                        "Strategy": "Condition",
                    },
                    title=f"Section imbalance trajectory · {occupancy_label(occ_sel)} initial occupancy",
                )
                style_fig(fig_t, height=440, bottom=90)
                st.plotly_chart(fig_t, use_container_width=True)
            else:
                st.info("No usable occupancy values were found.")
        else:
            st.info("Step trajectory data is missing required columns.")

    with tab_data:
        st.caption("Preview and export the CSV files used to produce the dashboard.")
        files_avail = {
            "Dimension 1 · decisions": decisions_df,
            "Dimension 1 · summary": summary_df,
            "Dimension 1 · run level": run_df,
            "Dimension 2 · composition decisions": strat_decisions_df,
            "Dimension 2 · summary": strat_summary_df,
            "Dimension 2 · run level": strat_run_df,
            "Dimension 2 · within-mix summary": strat_within_df,
        }
        chosen_name = st.selectbox("Dataset", list(files_avail.keys()), key="raw_dataset_select")
        chosen_df = files_avail[chosen_name]
        if chosen_df is not None:
            st.markdown(
                f'<div class="pw-mono">{len(chosen_df):,} ROWS  ×  {len(chosen_df.columns):,} COLUMNS</div>',
                unsafe_allow_html=True,
            )
            st.dataframe(chosen_df.head(250), use_container_width=True, height=360, hide_index=True)
            file_slug = chosen_name.lower().replace(" · ", "_").replace(" ", "_")
            st.download_button(
                "Download complete CSV",
                data=chosen_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{file_slug}.csv",
                mime="text/csv",
                key="download_raw_csv",
            )
        else:
            st.info("This CSV is not present in the configured dataset directory.")

    with tab_cfg:
        st.caption("Read-only configuration values. No experiment settings are changed by this dashboard.")
        cfg_rows = [
            {"Parameter": "Total spaces", "Value": f"{len(SPACES)} (4 sections × 15)"},
            {"Parameter": "Arriving cars per run", "Value": str(config.CARS_PER_RUN)},
            {"Parameter": "Occupancy levels", "Value": ", ".join(f"{int(o*100)}%" for o in config.OCCUPANCY_LEVELS)},
            {"Parameter": "Base seed", "Value": str(config.BASE_SEED)},
            {"Parameter": "LLM model", "Value": str(config.MODEL)},
            {"Parameter": "Dimension 1 directory", "Value": dim1_dir},
            {"Parameter": "Dimension 2 directory", "Value": dim2_dir},
        ]
        st.dataframe(pd.DataFrame(cfg_rows), use_container_width=True, hide_index=True)
        if meta_json is not None:
            with st.expander("Dimension 1 analysis metadata"):
                st.json(meta_json)
        dim2_meta = load_json(dim2_dir, "dim2_metadata.json")
        if dim2_meta is not None:
            with st.expander("Dimension 2 analysis metadata"):
                st.json(dim2_meta)


# ===========================================================================
# 06 — RUN A SIMULATION (session only; never written to research datasets)
# ===========================================================================
elif nav.startswith("06"):
    st.markdown('<div class="pw-eyebrow">03 / Run Simulation</div>', unsafe_allow_html=True)
    st.title("Run Simulation")
    names = INTERACTIVE_STRATEGIES
    section_heading("A", "Scenario")
    mode = st.radio("Simulation mode", ["Dimension 1 · Single strategy", "Dimension 2 · Strategy composition"],
                    horizontal=True)
    result_key = "sim_result_1" if mode.startswith("Dimension 1") else "sim_result_2"
    c1, c2, c3, c4 = st.columns(4)
    occupancy = c1.selectbox("Initial occupancy", config.OCCUPANCY_LEVELS, format_func=occupancy_label)
    if mode.startswith("Dimension 1"):
        composition = None
        strategy = c2.selectbox("Parking strategy", list(names),
            format_func=lambda k: f"{'AI' if k in LLM_STRATEGIES else 'Rule'} · {names[k]}")
        n_cars = c3.number_input("Arriving vehicles", MIN_CARS, MAX_CARS, config.CARS_PER_RUN, 1)
    else:
        strategy = None
        composition = c2.selectbox("Composition", list(COMPOSITION_LABELS), format_func=COMPOSITION_LABELS.get)
        n_cars = c3.number_input("Arriving vehicles", value=config.CARS_PER_RUN, disabled=True,
                                 help="Fixed so the research proportions stay exact.")
        counts = config.STRATEGY_COMPOSITIONS[composition]
        st.caption("Rule-based only, no Gemini or CrewAI: " + ", ".join(
            f"{v} × {names[k]}" for k, v in counts.items() if v) + ", in shuffled arrival order.")
    seed = c4.number_input("Scenario seed", 0, 2**31 - 1, config.BASE_SEED, 1)

    if strategy in LLM_STRATEGIES:
        if os.getenv("GEMINI_API_KEY"):
            st.success("Gemini API key detected. Ready to run the AI-powered simulation.")
        else:
            st.warning(
                "Gemini API key not detected. Check GEMINI_API_KEY in your project-root .env file."
            )

        st.caption(
            "Each vehicle uses at least one API call, spaced to respect rate limits, "
            "so large runs take several minutes."
        )
    if st.button("Run Simulation", type="primary"):
        st.session_state.pop(result_key, None)
        try:
            bar = st.progress(0.0)
            with st.spinner("Parking arriving vehicles..."):
                if composition:
                    st.session_state[result_key] = run_composition(occupancy, composition, int(seed))
                else:
                    st.session_state[result_key] = run_simulation(
                        occupancy, strategy, int(n_cars), int(seed),
                        on_progress=lambda done, total: bar.progress(done / total),
                    )
            bar.empty()
            st.session_state["last_result"] = st.session_state[result_key]
        except (ValueError, SimulationError) as exc:
            bar.empty()
            st.error(f"Simulation failed, so no results are shown. {exc}")

    result = st.session_state.get(result_key)
    if result is None:
        st.info("Choose a scenario, then select Run Simulation.")
        show_parking(sorted(make_scenario(occupancy, 0, 1, int(seed))[0].occupied) if not composition
                     else run_composition(occupancy, composition, int(seed))["initial_occupied"])
    else:
        used = result["inputs"]
        section_heading(
            "B", "Results",
            f"{occupancy_label(used['occupancy'])} initial occupancy · {COMPOSITION_LABELS.get(used.get('composition')) or names[used['strategy']]} · "
            f"{used['n_cars']} vehicles · seed {used['seed']}",
        )
        show_parking(result["initial_occupied"], result["decisions"])
        walk = result["mean_walk"]
        cards = [
            ("Initial occupancy", occupancy_label(used["occupancy"])),
            ("Initially available", result["initial_available"]),
            ("Parked", result["parked"]),
            ("Unable to park", result["unable"]),
            ("Final occupancy", f"{result['final_occupancy']:.1%}"),
            ("Avg walking distance", "—" if walk is None else f"{walk:.2f}"),
            ("Final section imbalance", f"{result['section_imbalance']:.3f}"),
        ]
        for row in (cards[:4], cards[4:]):
            for col, (label, value) in zip(st.columns(4), row):
                col.metric(label, value)

        stats = result["llm"]
        if stats:
            section_heading("LLM", "Gemini performance",
                            "The seed fixes the starting scenario, but model answers can differ between runs.")
            a, b, c = st.columns(3)
            a.metric("Successful LLM calls", stats["calls"])
            b.metric("Total decision latency", f"{stats['total_latency']:.1f} s")
            c.metric("Avg decision latency", f"{stats['avg_latency']:.2f} s")

        if used.get("composition"):
            st.dataframe(pd.DataFrame([
                {"Strategy": names[k], "Vehicles": len(g), "Parked": sum(d["parked"] for d in g),
                 "Avg walk": pd.Series([d["walk_dist"] for d in g if d["parked"]], dtype=float).mean()}
                for k in names if (g := [d for d in result["decisions"] if d["strategy"] == k])
            ]), use_container_width=True, hide_index=True)

        section_heading("C", "Distribution by section")
        fig = go.Figure()
        for key, label, color in [("initial_load", "Initially occupied", "#b7c0c0"),
                                  ("arrival_load", "New arrivals", TEAL)]:
            fig.add_bar(x=list(SECTIONS), y=[result[key][x] for x in SECTIONS], name=label, marker_color=color)
        fig.update_layout(barmode="stack", xaxis_title="Section", yaxis_title="Occupied spaces (of 15)")
        fig.update_yaxes(range=[0, 15.5])
        st.plotly_chart(style_fig(fig, height=390, bottom=90, top=25), use_container_width=True)

        section_heading("D", "Parking assignments")
        table = pd.DataFrame([{
            "Vehicle ID": d["car_id"],
            "Parking space": d["space"] or "No space available",
            "Section": d["section"] or "—",
            "Strategy": names[d["strategy"]],
            "Destination door": d["destination"].title(),
            "Walking distance": d["walk_dist"],
            "Parked": "Yes" if d["parked"] else "No",
            **({"Driver preference": d["preference"], "Answers": d["attempts"],
                "Latency (s)": d["latency_s"]} if stats else {}),
        } for d in result["decisions"]])
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.download_button(
            "Download this run as CSV",
            data=table.assign(Seed=used["seed"], Initial_occupancy=used["occupancy"]).to_csv(index=False).encode("utf-8"),
            file_name=f"parkwise_interactive_seed{used['seed']}.csv",
            mime="text/csv",
        )


# ===========================================================================
# 04 — DECISION INSPECTOR (last interactive run only)
# ===========================================================================
elif nav == "07":
    views.inspector_page(st.session_state.get("last_result"))
