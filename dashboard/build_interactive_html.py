"""Generate a zero-dependency, self-contained interactive HTML results dashboard from real CSVs."""
import json
import os
import pandas as pd

ROOT = "/home/antigravity/parkwise"
RES = os.path.join(ROOT, "results")

s1 = pd.read_csv(os.path.join(RES, "summary.csv")).to_dict(orient="records")
t1 = pd.read_csv(os.path.join(RES, "paired_tests.csv")).where(pd.notna, None).to_dict(orient="records")
s2 = pd.read_csv(os.path.join(RES, "strategy_summary.csv")).to_dict(orient="records")
t2 = pd.read_csv(os.path.join(RES, "strategy_paired_tests.csv")).where(pd.notna, None).to_dict(orient="records")
wm = pd.read_csv(os.path.join(RES, "strategy_within_mix.csv")).to_dict(orient="records")
tr1 = pd.read_csv(os.path.join(RES, "step_trajectory.csv")).groupby(["condition", "occupancy", "car_id"])["step_imbalance"].mean().reset_index().to_dict(orient="records")
meta = json.load(open(os.path.join(RES, "analysis_meta.json"), encoding="utf-8"))

LABELS = {
    "nearest": "Nearest-space",
    "first_available": "First-available",
    "llm_selfish": "Selfish LLM drivers",
    "llm_manager": "Managed lot (LLM)",
    "entrance": "Entrance-oriented",
    "comp_100_nearest": "100% Nearest",
    "comp_100_first": "100% First-available",
    "comp_100_entrance": "100% Entrance",
    "comp_50N_50F": "50% Nearest / 50% First",
    "comp_50N_50E": "50% Nearest / 50% Entrance",
    "comp_50F_50E": "50% First / 50% Entrance",
    "comp_33N_33F_33E": "Balanced (33/33/33)",
}
COLORS = {
    "nearest": "#1f4e79", "first_available": "#8f5b28", "llm_selfish": "#2e7d6b", "llm_manager": "#6c3f8b",
    "entrance": "#b55a5a", "comp_100_nearest": "#1f4e79", "comp_100_first": "#8f5b28", "comp_100_entrance": "#b55a5a",
    "comp_50N_50F": "#4d7ea8", "comp_50N_50E": "#5c7a89", "comp_50F_50E": "#a87c4f", "comp_33N_33F_33E": "#2e7d6b",
}

data_js = json.dumps({"s1": s1, "t1": t1, "s2": s2, "t2": t2, "wm": wm, "tr1": tr1, "meta": meta, "labels": LABELS, "colors": COLORS})

HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>ParkWise — Interactive Research Results Dashboard</title>
<style>
  :root {{
    --bg: #f8fafc; --card: #ffffff; --ink: #0f172a; --muted: #475569; --line: #e2e8f0;
    --accent: #1f4e79; --good: #166534; --good-bg: #f0fdf4;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--ink); font-size: 14px; line-height: 1.45; }}
  header {{ background: var(--card); border-bottom: 1px solid var(--line); padding: 18px 28px; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; }}
  header h1 {{ margin: 0; font-size: 20px; letter-spacing: -0.02em; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-top: 2px; }}
  .badge {{ display: inline-block; padding: 3px 9px; font-size: 11px; font-weight: 600; letter-spacing: 0.05em; border: 1px solid var(--good); color: var(--good); background: var(--good-bg); border-radius: 3px; }}
  nav {{ background: var(--card); border-bottom: 1px solid var(--line); padding: 0 28px; display: flex; gap: 4px; overflow-x: auto; }}
  nav button {{ background: none; border: none; border-bottom: 2px solid transparent; padding: 11px 14px; font-size: 13px; font-weight: 500; color: var(--muted); cursor: pointer; white-space: nowrap; }}
  nav button.active {{ color: var(--accent); border-bottom-color: var(--accent); font-weight: 600; }}
  main {{ max-width: 1180px; margin: 0 auto; padding: 24px 28px 48px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 22px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--line); border-radius: 4px; padding: 14px 16px; }}
  .kpi-l {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }}
  .kpi-v {{ font-size: 24px; font-weight: 650; margin: 4px 0 2px; }}
  .kpi-n {{ font-size: 12px; color: var(--muted); }}
  .panel {{ background: var(--card); border: 1px solid var(--line); border-radius: 4px; padding: 18px 20px; margin-bottom: 18px; }}
  .panel h2 {{ margin: 0 0 12px; font-size: 15px; font-weight: 600; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-bottom: 14px; font-size: 13px; }}
  select {{ padding: 6px 10px; border: 1px solid #cbd5e1; border-radius: 4px; background: #fff; color: var(--ink); font-size: 13px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--line); }}
  th {{ font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); background: #f8fafc; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .note {{ border-left: 3px solid var(--accent); background: #f1f5f9; padding: 10px 14px; font-size: 12.5px; color: #334155; margin: 12px 0; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 14px; margin-top: 10px; font-size: 12px; color: var(--muted); }}
  .legend span {{ display: inline-flex; align-items: center; gap: 5px; }}
  .swatch {{ width: 10px; height: 10px; display: inline-block; border-radius: 2px; }}
  .hidden {{ display: none; }}
  .sig-yes {{ color: #166534; font-weight: 600; }}
  .sig-no {{ color: #64748b; }}
  svg text {{ font-family: inherit; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>ParkWise — Research Results Dashboard</h1>
    <div class="sub">Do parking choices that are best for individual drivers also produce the most efficient outcome for the overall parking system?</div>
  </div>
  <div><span class="badge">REAL EXPERIMENT DATA</span></div>
</header>
<nav id="tabs">
  <button class="active" data-tab="overview">Overview</button>
  <button data-tab="compare">Strategy Comparison</button>
  <button data-tab="tradeoff">Individual vs Collective</button>
  <button data-tab="trajectory">90% Occupancy Dynamics</button>
  <button data-tab="stats">Statistical Tests</button>
</nav>
<main>
  <section id="tab-overview">
    <div class="kpis" id="kpi-row"></div>
    <div class="panel">
      <h2>Collective Section Imbalance at 30% Occupancy (Dimension 2 — Lower is More Balanced)</h2>
      <div id="chart-overview"></div>
      <div class="note">
        <strong>Key finding:</strong> All three homogeneous strategies produce higher arrival-step imbalance than mixed populations containing entrance-oriented drivers. Mixing 50% Nearest + 50% Entrance lowers imbalance to <strong>0.103</strong> (vs 0.161 for 100% Nearest and 0.210 for 100% First-available; Holm-Bonferroni p &lt; 0.0001).
      </div>
    </div>
    <div class="panel">
      <h2>Dataset Provenance &amp; Data Quality Audit</h2>
      <table>
        <thead><tr><th>Dataset</th><th>Decision Source</th><th class="num">Runs</th><th class="num">Decisions</th><th>Notes</th></tr></thead>
        <tbody>
          <tr><td>Dimension 1 (<code>results/decisions.csv</code>)</td><td>Rules + CrewAI (<code>gemini-3.5-flash-lite</code>)</td><td class="num">36</td><td class="num">432</td><td>n=3 paired repeats · 180/180 valid LLM answers on attempt 1 · 1 outlier call &gt;30s (757.65s) disclosed</td></tr>
          <tr><td>Dimension 2 (<code>results/strategy_composition_decisions.csv</code>)</td><td>Deterministic rule strategies</td><td class="num">630</td><td class="num">7,560</td><td>n=30 paired repeats · 7 homogeneous &amp; mixed populations · 69/108 tests Holm-Bonferroni p &lt; 0.05</td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <section id="tab-compare" class="hidden">
    <div class="panel">
      <h2>Grouped Comparison Across Occupancy Levels</h2>
      <div class="controls">
        <label>Dimension: <select id="cmp-dim"><option value="d2">Dim 2: Strategy Compositions (n=30)</option><option value="d1">Dim 1: Rules vs CrewAI + Gemini (n=3)</option></select></label>
        <label>Metric: <select id="cmp-metric">
          <option value="mean_step_imbalance">Mean step-by-step imbalance (std)</option>
          <option value="mean_walk">Mean walk to destination (units)</option>
          <option value="total_drive">Total drive from gate (units)</option>
          <option value="section_imbalance">Final section imbalance (std)</option>
          <option value="pref_met_rate">Preference satisfaction rate</option>
        </select></label>
      </div>
      <div id="chart-cmp"></div>
      <div class="legend" id="legend-cmp"></div>
    </div>
  </section>

  <section id="tab-tradeoff" class="hidden">
    <div class="panel">
      <h2>Individual Walking Cost vs Collective Step Imbalance (Lower-Left is Best)</h2>
      <div class="controls">
        <label>Initial Occupancy: <select id="to-occ"><option value="0.3">30%</option><option value="0.6">60%</option><option value="0.9">90%</option></select></label>
      </div>
      <div id="chart-tradeoff"></div>
      <div class="legend">
        <span><span class="swatch" style="background:#1f4e79;border-radius:50%"></span> Circles: Strategy compositions (Dim 2, n=30)</span>
        <span><span class="swatch" style="background:#6c3f8b;transform:rotate(45deg)"></span> Diamonds: CrewAI + Gemini agents (Dim 1, n=3)</span>
      </div>
    </div>
  </section>

  <section id="tab-trajectory" class="hidden">
    <div class="panel">
      <h2>Arrival-Step Imbalance Trajectory (Dimension 1)</h2>
      <div class="controls">
        <label>Initial Occupancy: <select id="tr-occ"><option value="0.3">30%</option><option value="0.6">60%</option><option value="0.9" selected>90%</option></select></label>
      </div>
      <div id="chart-traj"></div>
      <div class="legend" id="legend-traj"></div>
      <div class="note">At 90% occupancy only 6 of 60 spaces are free for 12 arriving vehicles, so final imbalance collapses to 0.000 at car 6 in every condition. Step-by-step imbalance tracks congestion dynamics before the lot fills.</div>
    </div>
  </section>

  <section id="tab-stats" class="hidden">
    <div class="panel">
      <h2>Paired Statistical Tests (α = 0.05)</h2>
      <div class="controls">
        <label>Dimension: <select id="st-dim"><option value="d2">Dim 2: Strategy Compositions (n=30 pairs)</option><option value="d1">Dim 1: Core Conditions (n=3 pairs)</option></select></label>
        <label>Filter: <select id="st-filter"><option value="holm">Holm-Bonferroni p &lt; 0.05</option><option value="raw">Raw p &lt; 0.05</option><option value="all">All comparisons</option></select></label>
      </div>
      <div id="stats-note" class="note"></div>
      <div style="overflow-x:auto">
        <table id="stats-table"></table>
      </div>
    </div>
  </section>
</main>
<script>
const D = {data_js};
const fmt = (v, d=3) => (v === null || v === undefined || Number.isNaN(v)) ? "—" : Number(v).toFixed(d);

// Tabs
document.querySelectorAll("#tabs button").forEach(b => b.addEventListener("click", () => {{
  document.querySelectorAll("#tabs button").forEach(x => x.classList.remove("active"));
  document.querySelectorAll("main section").forEach(x => x.classList.add("hidden"));
  b.classList.add("active");
  document.getElementById("tab-" + b.dataset.tab).classList.remove("hidden");
}}));

// KPIs
const kpis = [
  ["Dimension 1 Runs", "36", "4 conditions × 3 occ. (n=3)"],
  ["Dimension 2 Runs", "630", "7 compositions × 3 occ. (n=30)"],
  ["LLM Valid Rate", "100.0%", "180 / 180 on attempt 1"],
  ["Dim 2 Significant", D.t2.filter(r => r.t_test_p_holm < 0.05).length + " / " + D.t2.filter(r => r.t_test_p !== null).length, "Holm-Bonferroni p < 0.05"],
];
document.getElementById("kpi-row").innerHTML = kpis.map(k =>
  `<div class="kpi"><div class="kpi-l">${{k[0]}}</div><div class="kpi-v">${{k[1]}}</div><div class="kpi-n">${{k[2]}}</div></div>`
).join("");

// Overview horizontal bar SVG
function renderOverview() {{
  const rows = D.s2.filter(r => Math.abs(r.occupancy - 0.3) < 0.01).sort((a,b) => a.mean_step_imbalance - b.mean_step_imbalance);
  const W = 780, H = 260, L = 195, R = 60, T = 16, B = 32;
  const maxV = Math.max(...rows.map(r => r.mean_step_imbalance + (r.mean_step_imbalance_ci95||0))) * 1.1;
  const bh = (H - T - B) / rows.length;
  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;height:auto">`;
  for (let g = 0; g <= 4; g++) {{
    const x = L + (W - L - R) * (g / 4);
    const val = (maxV * g / 4).toFixed(2);
    svg += `<line x1="${{x}}" y1="${{T}}" x2="${{x}}" y2="${{H-B}}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    svg += `<text x="${{x}}" y="${{H-10}}" font-size="11" fill="#64748b" text-anchor="middle">${{val}}</text>`;
  }}
  rows.forEach((r, i) => {{
    const y = T + i * bh + bh * 0.16;
    const h = bh * 0.68;
    const w = (W - L - R) * (r.mean_step_imbalance / maxV);
    const col = D.colors[r.composition] || "#4d7ea8";
    svg += `<text x="${{L-10}}" y="${{y+h/2+4}}" font-size="12" fill="#1e293b" text-anchor="end">${{D.labels[r.composition]||r.composition}}</text>`;
    svg += `<rect x="${{L}}" y="${{y}}" width="${{w}}" height="${{h}}" fill="${{col}}" rx="2"/>`;
    svg += `<text x="${{L+w+8}}" y="${{y+h/2+4}}" font-size="11.5" font-weight="600" fill="#0f172a">${{r.mean_step_imbalance.toFixed(3)}}</text>`;
  }});
  svg += `</svg>`;
  document.getElementById("chart-overview").innerHTML = svg;
}}

// Grouped bar chart SVG
function renderCompare() {{
  const dim = document.getElementById("cmp-dim").value;
  const metric = document.getElementById("cmp-metric").value;
  const data = dim === "d1" ? D.s1 : D.s2;
  const gcol = dim === "d1" ? "condition" : "composition";
  const groups = [...new Set(data.map(r => r[gcol]))];
  const occs = [0.3, 0.6, 0.9];
  const W = 820, H = 310, L = 58, R = 20, T = 20, B = 38;
  const maxV = Math.max(0.01, ...data.map(r => (Number(r[metric])||0) + (Number(r[metric+"_ci95"])||0))) * 1.12;
  const cw = (W - L - R) / occs.length;
  const bw = (cw * 0.78) / groups.length;
  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;height:auto">`;
  for (let g = 0; g <= 4; g++) {{
    const y = H - B - (H - T - B) * (g / 4);
    svg += `<line x1="${{L}}" y1="${{y}}" x2="${{W-R}}" y2="${{y}}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    svg += `<text x="${{L-8}}" y="${{y+4}}" font-size="11" fill="#64748b" text-anchor="end">${{(maxV*g/4).toFixed(maxV<2?2:0)}}</text>`;
  }}
  occs.forEach((o, oi) => {{
    const cx = L + oi * cw + cw * 0.11;
    groups.forEach((gk, gi) => {{
      const row = data.find(r => r[gcol] === gk && Math.abs(r.occupancy - o) < 0.01);
      const val = row ? (Number(row[metric]) || 0) : 0;
      const h = (H - T - B) * (val / maxV);
      const x = cx + gi * bw;
      const y = H - B - h;
      svg += `<rect x="${{x}}" y="${{y}}" width="${{Math.max(bw-2,2)}}" height="${{h}}" fill="${{D.colors[gk]||'#4d7ea8'}}" rx="1"><title>${{D.labels[gk]||gk}} (${{Math.round(o*100)}}%): ${{val.toFixed(3)}}</title></rect>`;
    }});
    svg += `<text x="${{L + oi*cw + cw/2}}" y="${{H-12}}" font-size="12" fill="#1e293b" text-anchor="middle">${{Math.round(o*100)}}% Occupancy</text>`;
  }});
  svg += `</svg>`;
  document.getElementById("chart-cmp").innerHTML = svg;
  document.getElementById("legend-cmp").innerHTML = groups.map(g => `<span><span class="swatch" style="background:${{D.colors[g]||'#4d7ea8'}}"></span>${{D.labels[g]||g}}</span>`).join("");
}}

// Scatter tradeoff SVG
function renderTradeoff() {{
  const occ = Number(document.getElementById("to-occ").value);
  const pts2 = D.s2.filter(r => Math.abs(r.occupancy - occ) < 0.01).map(r => ({{label:D.labels[r.composition], k:r.composition, x:r.mean_walk, y:r.mean_step_imbalance, kind:"c"}}));
  const pts1 = D.s1.filter(r => Math.abs(r.occupancy - occ) < 0.01 && r.condition.startsWith("llm")).map(r => ({{label:D.labels[r.condition], k:r.condition, x:r.mean_walk, y:r.mean_step_imbalance, kind:"d"}}));
  const pts = [...pts2, ...pts1];
  const W = 820, H = 340, L = 66, R = 40, T = 26, B = 44;
  const minX = Math.min(...pts.map(p=>p.x)) - 1.2, maxX = Math.max(...pts.map(p=>p.x)) + 2.4;
  const minY = Math.min(...pts.map(p=>p.y)) - 0.008, maxY = Math.max(...pts.map(p=>p.y)) + 0.015;
  const sx = x => L + (W-L-R)*((x-minX)/(maxX-minX));
  const sy = y => H - B - (H-T-B)*((y-minY)/(maxY-minY));
  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;height:auto">`;
  for (let i=0;i<=4;i++) {{
    const yv = minY + (maxY-minY)*i/4, y = sy(yv);
    svg += `<line x1="${{L}}" y1="${{y}}" x2="${{W-R}}" y2="${{y}}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    svg += `<text x="${{L-8}}" y="${{y+4}}" font-size="11" fill="#64748b" text-anchor="end">${{yv.toFixed(3)}}</text>`;
    const xv = minX + (maxX-minX)*i/4, x = sx(xv);
    svg += `<text x="${{x}}" y="${{H-20}}" font-size="11" fill="#64748b" text-anchor="middle">${{xv.toFixed(1)}}</text>`;
  }}
  svg += `<text x="${{(L+W-R)/2}}" y="${{H-3}}" font-size="11.5" fill="#334155" text-anchor="middle">Individual cost: mean walking distance to destination (lower is better)</text>`;
  svg += `<text transform="rotate(-90)" x="${{-(T+H-B)/2}}" y="16" font-size="11.5" fill="#334155" text-anchor="middle">Collective step imbalance (lower is better)</text>`;
  pts.forEach(p => {{
    const x = sx(p.x), y = sy(p.y), c = D.colors[p.k]||"#4d7ea8";
    if (p.kind === "c") svg += `<circle cx="${{x}}" cy="${{y}}" r="6.5" fill="${{c}}" stroke="#fff" stroke-width="1.2"/>`;
    else svg += `<polygon points="${{x}},${{y-8}} ${{x+8}},${{y}} ${{x}},${{y+8}} ${{x-8}},${{y}}" fill="${{c}}" stroke="#0f172a" stroke-width="1.1"/>`;
    svg += `<text x="${{x+9}}" y="${{y+4}}" font-size="11" font-weight="${{p.kind==='d'?'600':'400'}}" fill="#1e293b">${{p.label}}</text>`;
  }});
  svg += `</svg>`;
  document.getElementById("chart-tradeoff").innerHTML = svg;
}}

// Arrival-step trajectory SVG
function renderTraj() {{
  const occ = Number(document.getElementById("tr-occ").value);
  const conds = ["nearest","first_available","llm_selfish","llm_manager"];
  const sub = D.tr1.filter(r => Math.abs(r.occupancy - occ) < 0.01);
  const W = 820, H = 300, L = 58, R = 24, T = 20, B = 38;
  const maxY = Math.max(0.08, ...sub.map(r => r.step_imbalance)) * 1.12;
  const sx = c => L + (W-L-R)*((c-1)/11);
  const sy = y => H - B - (H-T-B)*(y/maxY);
  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;height:auto">`;
  for (let i=0;i<=4;i++) {{
    const yv = maxY*i/4, y = sy(yv);
    svg += `<line x1="${{L}}" y1="${{y}}" x2="${{W-R}}" y2="${{y}}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    svg += `<text x="${{L-8}}" y="${{y+4}}" font-size="11" fill="#64748b" text-anchor="end">${{yv.toFixed(2)}}</text>`;
  }}
  for (let c=1;c<=12;c++) svg += `<text x="${{sx(c)}}" y="${{H-14}}" font-size="11" fill="#64748b" text-anchor="middle">${{c}}</text>`;
  conds.forEach(c => {{
    const pts = sub.filter(r => r.condition === c).sort((a,b)=>a.car_id-b.car_id);
    if (!pts.length) return;
    const d = pts.map((p,i)=>(i===0?"M":"L")+sx(p.car_id).toFixed(1)+","+sy(p.step_imbalance).toFixed(1)).join(" ");
    svg += `<path d="${{d}}" fill="none" stroke="${{D.colors[c]}}" stroke-width="2.2"/>`;
    pts.forEach(p => svg += `<circle cx="${{sx(p.car_id)}}" cy="${{sy(p.step_imbalance)}}" r="3.2" fill="${{D.colors[c]}}"/>`);
  }});
  svg += `</svg>`;
  document.getElementById("chart-traj").innerHTML = svg;
  document.getElementById("legend-traj").innerHTML = conds.map(c => `<span><span class="swatch" style="background:${{D.colors[c]}}"></span>${{D.labels[c]}}</span>`).join("");
}}

// Stats table
function renderStats() {{
  const dim = document.getElementById("st-dim").value;
  const flt = document.getElementById("st-filter").value;
  const rows = dim === "d1" ? D.t1 : D.t2;
  const ka = dim === "d1" ? "condition_a" : "composition_a";
  const kb = dim === "d1" ? "condition_b" : "composition_b";
  let f = rows;
  if (flt === "holm") f = rows.filter(r => r.t_test_p_holm !== null && r.t_test_p_holm < 0.05);
  else if (flt === "raw") f = rows.filter(r => r.t_test_p !== null && r.t_test_p < 0.05);
  const valid = rows.filter(r => r.t_test_p !== null).length;
  const holm = rows.filter(r => r.t_test_p_holm !== null && r.t_test_p_holm < 0.05).length;
  document.getElementById("stats-note").innerHTML = dim === "d1"
    ? `<strong>Dimension 1 (n=3 pairs):</strong> ${{valid}} valid tests · ${{holm}} Holm-Bonferroni significant. Minimum possible Wilcoxon p-value for n=3 is 0.25; interpret p-values cautiously.`
    : `<strong>Dimension 2 (n=30 pairs):</strong> ${{valid}} valid tests · ${{holm}} Holm-Bonferroni significant (α = 0.05). Showing ${{f.length}} rows.`;
  const head = `<thead><tr><th>Occ.</th><th>Metric</th><th>Group A</th><th>Group B</th><th class="num">Mean A</th><th class="num">Mean B</th><th class="num">Cohen's dz</th><th class="num">Raw p</th><th class="num">Wilcoxon p</th><th class="num">Holm p</th></tr></thead>`;
  const body = f.slice(0, 80).map(r => `<tr>
    <td>${{Math.round(r.occupancy*100)}}%</td>
    <td>${{r.metric}}</td>
    <td>${{D.labels[r[ka]]||r[ka]}}</td>
    <td>${{D.labels[r[kb]]||r[kb]}}</td>
    <td class="num">${{fmt(r.mean_a,3)}}</td>
    <td class="num">${{fmt(r.mean_b,3)}}</td>
    <td class="num">${{fmt(r.cohens_dz,2)}}</td>
    <td class="num">${{fmt(r.t_test_p,4)}}</td>
    <td class="num">${{fmt(r.wilcoxon_p,4)}}</td>
    <td class="num ${{r.t_test_p_holm < 0.05 ? 'sig-yes' : 'sig-no'}}">${{fmt(r.t_test_p_holm,4)}}</td>
  </tr>`).join("");
  document.getElementById("stats-table").innerHTML = head + `<tbody>${{body || '<tr><td colspan="10" style="color:#64748b;text-align:center;padding:18px;">No rows match this filter.</td></tr>'}}</tbody>`;
}}

["cmp-dim","cmp-metric"].forEach(id => document.getElementById(id).addEventListener("change", renderCompare));
document.getElementById("to-occ").addEventListener("change", renderTradeoff);
document.getElementById("tr-occ").addEventListener("change", renderTraj);
["st-dim","st-filter"].forEach(id => document.getElementById(id).addEventListener("change", renderStats));
renderOverview(); renderCompare(); renderTradeoff(); renderTraj(); renderStats();
</script>
</body>
</html>
"""

out1 = os.path.join(ROOT, "dashboard", "ParkWise_Interactive_Report.html")
out2 = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e4a16c4a-2736-4a5e-88ef-37cad0b72bc9/ParkWise_Dashboard.html"
open(out1, "w", encoding="utf-8").write(HTML)
open(out2, "w", encoding="utf-8").write(HTML)
print("Saved interactive HTML reports:", out1, out2)
