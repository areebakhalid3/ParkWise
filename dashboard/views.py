"""Visual pages: decision inspector, two-way comparison and insights. Read-only."""
import json
import os

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import config
from lot import SPACES, make_scenario, make_composition_scenario
from parking_view import build_states
from simulate import INTERACTIVE_STRATEGIES, COMPOSITION_LABELS

D2_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "experiment_results", "real", "strategy_composition_decisions.csv")


def _d1_file():
    return os.path.join(str(config.RESULTS_DIR), "decisions.csv")


def _car(row):
    reason = row.get("reason")
    return {"car_id": int(row["car_id"]), "space": row["chosen"] if pd.notna(row["chosen"]) else None,
            "walk": None if pd.isna(row["walk_dist"]) else float(row["walk_dist"]),
            "door": str(row["destination"]), "pref": str(row["preference"]),
            "reason": str(reason) if pd.notna(reason) and str(reason).strip().lower() != "ok" else ""}


def saved_runs(dim, occupancy):
    """Per strategy or composition: first repeat for drawing, all repeats for averages."""
    data = pd.read_csv(_d1_file() if dim == 1 else D2_FILE)
    column = "condition" if dim == 1 else "composition"
    labels = INTERACTIVE_STRATEGIES if dim == 1 else COMPOSITION_LABELS
    out = {}
    for key, group in data[data["occupancy"] == occupancy].groupby(column):
        walks, imbalances, loads, first = [], [], [], None
        for repeat, run in group.groupby("repeat"):
            run = run.sort_values("car_id")
            if dim == 1:
                lot, _ = make_scenario(occupancy, int(repeat), len(run), config.BASE_SEED)
            else:
                lot, _ = make_composition_scenario(occupancy, int(repeat), len(run), key, config.BASE_SEED)
            cars = [_car(r) for _, r in run.iterrows()]
            parked = [{"space": c["space"], "parked": c["space"] is not None} for c in cars]
            end = build_states(sorted(lot.occupied), parked)[-1]
            imbalances.append(end["imbalance"])
            loads.append(end["loads"])
            walks.append(run["walk_dist"].mean())
            first = first or {"init": sorted(lot.occupied), "cars": cars}
        out[key] = {**first, "name": labels.get(key, key), "walk": sum(walks) / len(walks),
                    "imb": sum(imbalances) / len(imbalances), "runs": len(walks),
                    "loads": {s: sum(x[s] for x in loads) / len(loads) for s in "ABCD"}}
    return out


def _show(data, height):
    data["spaces"] = [{"id": s.id, "x": s.x, "y": s.y} for s in SPACES]
    components.html(HTML.replace("__DATA__", json.dumps(data).replace("</", "<\\/")),
                    height=height, scrolling=True)


def compare_page(dim):
    st.title("Watch two choices fill the same lot")
    occupancy = st.radio("Lot already full to", config.OCCUPANCY_LEVELS, index=1, horizontal=True,
                         format_func=lambda x: f"{x:.0%}", key="cmp_occ")
    try:
        runs = saved_runs(dim, occupancy)
    except (OSError, KeyError) as exc:
        st.error(f"Saved decisions could not be read: {exc}")
        return
    keys = list(runs)
    a, b = st.columns(2)
    left = a.selectbox("Left lot", keys, index=keys.index("nearest") if "nearest" in keys else 0,
                        format_func=lambda k: runs[k]["name"], key=f"left{dim}")
    right = b.selectbox("Right lot", keys, index=keys.index("llm_manager") if "llm_manager" in keys else len(keys) - 1,
                        format_func=lambda k: runs[k]["name"], key=f"right{dim}")
    _show({"mode": "compare", "sides": [runs[left], runs[right]]}, 620)
    st.header("All research charts")


def inspector_page(last):
    st.title("Tap a car to see its decision")
    options = ["Saved research runs"] + (["My last simulation"] if last else [])
    source = st.radio("Source", options, horizontal=True)
    if source == "My last simulation":
        cars = [{"car_id": d["car_id"], "space": d["space"], "walk": d["walk_dist"], "door": d["destination"],
                 "pref": d["preference"] or "not used", "reason": ""} for d in last["decisions"]]
        run = {"init": last["initial_occupied"], "cars": cars, "name": "Your simulation"}
    else:
        a, b, c = st.columns(3)
        occupancy = b.selectbox("Occupancy", config.OCCUPANCY_LEVELS, index=1, format_func=lambda x: f"{x:.0%}")
        runs = saved_runs(1, occupancy)
        key = a.selectbox("Strategy", list(runs), index=list(runs).index("llm_manager") if "llm_manager" in runs else 0, format_func=lambda k: runs[k]["name"])
        data = pd.read_csv(_d1_file())
        data = data[(data["occupancy"] == occupancy) & (data["condition"] == key)]
        repeat = c.selectbox("Run", sorted(data["repeat"].unique()), format_func=lambda r: f"Repeat {r + 1}")
        rows = data[data["repeat"] == repeat].sort_values("car_id")
        lot, _ = make_scenario(occupancy, int(repeat), len(rows), config.BASE_SEED)
        run = {"init": sorted(lot.occupied), "cars": [_car(r) for _, r in rows.iterrows()],
               "name": runs[key]["name"]}
    _show({"mode": "inspect", "sides": [run]}, 640)


def _bar(share):
    return ('<div style="height:10px;border-radius:5px;background:#2b373e;margin-bottom:12px"><div style="height:10px;'
            f'border-radius:5px;background:#2dd4bf;width:{min(share, 1):.0%}"></div></div>')


def insights_page():
    st.title("What is good for the driver may not be good for the car park")
    try:
        runs = saved_runs(1, 0.6)
        near, manager = runs["nearest"], runs["llm_manager"]
        tests = pd.read_csv(os.path.join(str(config.RESULTS_DIR), "paired_tests.csv"))
    except (OSError, KeyError) as exc:
        st.error(f"Saved results could not be read: {exc}")
        return
    st.caption(f"60% starting occupancy, averages of {near['runs']} runs.")
    driver, park = st.columns(2)
    with driver.container(border=True):
        st.subheader("For the driver: a short walk")
        for r in (near, manager):
            st.metric(f"{r['name']}: average walk to the door", f"{r['walk']:.1f}")
            st.markdown(_bar(r["walk"] / max(near["walk"], manager["walk"])), unsafe_allow_html=True)
    with park.container(border=True):
        st.subheader("For the car park: four even sections")
        for r in (near, manager):
            st.markdown(f"**{r['name']}**")
            for col, (name, load) in zip(st.columns(4), r["loads"].items()):
                col.metric(f"Section {name}", f"{load:.0f}/15")
                col.markdown(_bar(load / 15), unsafe_allow_html=True)
    if near["walk"] < manager["walk"] and near["imb"] > manager["imb"]:
        st.markdown('<div style="background:#167a72;border-radius:16px;padding:20px;font-size:1.2rem;font-weight:700;color:#fff">'
                    "Neither wins both: Nearest walks less, the LLM Manager fills the lot more evenly.</div>",
                    unsafe_allow_html=True)

    st.header("Statistics")
    rows = tests[(tests["occupancy"] == 0.6) & tests["metric"].isin(["mean_walk", "section_imbalance"])
                 & tests["condition_b"].eq("llm_manager") & tests["condition_a"].isin(["nearest", "llm_selfish"])]
    st.table(pd.DataFrame([{
        "Compared with LLM Manager": INTERACTIVE_STRATEGIES[r.condition_a],
        "Measure": "Walking distance" if r.metric == "mean_walk" else "Section imbalance",
        "Difference": f"{r.diff_mean:+.3f}", "Holm p": f"{r.t_test_p_holm:.4f}",
        "Result": "Significant" if r.significant_holm_005 else "No clear difference",
    } for r in rows.itertuples()]))

    st.header("Limitations")
    for col, (head, body) in zip(st.columns(3), [
            ("Simulated lot", "60 spaces, no sensors or real drivers."),
            ("Tight at 90%", "Only 6 spaces are free, so strategies have little room to differ."),
            ("Dimension 2", "Descriptive only. No significance claims.")]):
        with col.container(border=True):
            st.markdown(f"**{head}**\n\n{body}")
    st.header("Advanced analysis")


HTML = """<!doctype html><meta charset="utf-8"><style>
body{margin:0;background:#12181c;color:#e8eeed;font:14px system-ui,sans-serif}
button{border:0;border-radius:22px;padding:10px 20px;background:#232e35;color:#e8eeed;cursor:pointer}
button.go{background:#2dd4bf;color:#06211d;font-weight:800}
.row{display:flex;gap:16px;flex-wrap:wrap}.side{flex:1;min-width:320px}
svg.lot{width:100%;background:#1a2227;border-radius:18px}text{font-family:system-ui;text-anchor:middle}
.big{font-size:30px;font-weight:800}.bar{height:12px;border-radius:6px;background:#2b373e;flex:1}
.line{display:flex;gap:10px;align-items:center;margin-top:8px}
#pop{display:none;position:fixed;inset:0;background:rgba(5,10,12,.85);align-items:center;justify-content:center}
#card{width:min(640px,92%);max-height:92%;overflow:auto;background:#1a2227;border:1px solid #ffb020;border-radius:24px;padding:26px}
</style><div id="top"></div><div class="row" id="sides"></div><div id="pop"><div id="card" role="dialog"></div></div>
<script>
const D=__DATA__, N=Math.max(...D.sides.map(s=>s.cars.length)), inspect=D.mode==='inspect', $=i=>document.getElementById(i);
let k=inspect?N:0, sel=-1, timer;
function car(x,y,c,label){return `<g transform="translate(${x},${y})"><path d="M-15,-18h4v11h-4zM11,-18h4v11h-4zM-15,8h4v11h-4zM11,8h4v11h-4z" fill="#000"/>
<rect x="-12" y="-26" width="24" height="52" rx="10" fill="${c}"/><path d="M-8,-13Q0,-18 8,-13L7,-5H-7Z" fill="#e3f4f7"/><rect x="-7" y="14" width="14" height="6" rx="2" fill="#e3f4f7"/>
<text y="7" font-size="12" font-weight="800" fill="#06211d">${label}</text></g>`}
function lot(side){let out='';const shown=side.cars.slice(0,k);
 D.spaces.forEach(p=>{const x=28+p.x*36,y=215-p.y*80,i=shown.findIndex(c=>c.space===p.id);
  out+=`<rect x="${x-16}" y="${y-31}" width="32" height="70" rx="4" fill="none" stroke="#3a4850"/>`;
  if(i>=0)out+=`<g ${inspect?`tabindex="0" role="button" aria-label="Car ${shown[i].car_id}" style="cursor:pointer" onclick="openCar(${i})" onkeydown="if(event.key==='Enter')openCar(${i})"`:''}>${car(x,y,i===sel?'#ffb020':'#2dd4bf',shown[i].car_id)}</g>`;
  else if(side.init.includes(p.id))out+=car(x,y,'#76858d','');
  out+=`<text x="${x}" y="${y+37}" font-size="9" fill="#a9b8b6">${p.id}</text>`});
 [2,9,16,23].forEach((x,i)=>out+=`<text x="${28+x*36}" y="17" font-weight="700" fill="#e8eeed">SECTION ${'ABCD'[i]}</text>`);
 return `<svg class="lot" viewBox="0 0 956 262">${out}</svg>`}
function stats(s){const parked=s.cars.slice(0,k).filter(c=>c.space), walk=parked.length?(parked.reduce((t,c)=>t+c.walk,0)/parked.length).toFixed(1):'-';
 const used=s.init.concat(parked.map(c=>c.space));
 return `<div class="line">Average distance from space to door, cars parked so far<span class="big" style="margin-left:auto">${walk}</span></div>
 <div style="color:#a9b8b6">Grid units. Lower means drivers walk less.</div>`+[...'ABCD'].map(n=>{const v=used.filter(i=>i[0]===n).length;
 return `<div class="line">${n}<div class="bar"><div style="height:12px;border-radius:6px;width:${v/15*100}%;background:${v>=14?'#ffb020':'#2dd4bf'}"></div></div>${v}/15</div>`}).join('')+
 `<div style="color:#a9b8b6;margin-top:10px">Average of ${s.runs} saved runs: walk ${s.walk.toFixed(1)}, imbalance ${s.imb.toFixed(2)} (0 = even)</div>`}
function draw(){
 $('top').innerHTML=inspect?'<p style="color:#a9b8b6">Grey cars were already parked. Tap a teal car.</p>':`<p><button class="go" onclick="play()">Send ${N} cars</button> &nbsp;Car ${k} of ${N}</p>`;
 $('sides').innerHTML=D.sides.map(s=>`<div class="side"><h3>${s.name}</h3>${lot(s)}${inspect?'':stats(s)}</div>`).join('')}
function play(){clearInterval(timer);k=matchMedia('(prefers-reduced-motion: reduce)').matches?N:0;draw();timer=setInterval(()=>{if(k>=N)return clearInterval(timer);k++;draw()},550)}
function openCar(i){const s=D.sides[0],c=s.cars[i],n=s.cars.filter(x=>x.space).length;sel=i;draw();
 $('card').innerHTML=`<div class="line"><svg width="70" height="110" viewBox="-20 -30 40 60">${car(0,0,'#ffb020',c.car_id)}</svg><div style="flex:1">${s.name} &middot; car ${c.car_id}<div style="font-size:48px;font-weight:800">${c.space}</div></div><button onclick="shut()" aria-label="Close">Close</button></div>
 <div class="line" style="justify-content:space-between"><div>Walk<div class="big">${c.walk}</div></div><div>Heading to<div class="big">${c.door} door</div></div><div>Preference<div class="big">${c.pref}</div></div></div>
 <p style="background:#e8eeed;color:#12181c;border-radius:14px;padding:14px">${c.reason?c.reason.replace(/</g,'&lt;'):'No explanation is recorded for this choice.'}</p>
 <div class="line" style="justify-content:space-between"><button onclick="move(-1)">Previous car</button><button class="go" onclick="move(1)">Next car</button></div>`;
 $('pop').style.display='flex'}
function move(d){const a=D.sides[0].cars;let i=sel;do{i=(i+d+a.length)%a.length}while(!a[i].space);openCar(i)}
function shut(){sel=-1;$('pop').style.display='none';draw()}
document.onkeydown=e=>{if(e.key==='Escape')shut()};
draw();
</script>"""
