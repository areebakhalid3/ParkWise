"""SVG car-park view. All numbers and moves come from Python simulation output."""
import json
import statistics

import streamlit.components.v1 as components

from lot import SPACES, SECTIONS, BY_ID


def build_states(initial_occupied, decisions):
    """Lot metrics before any arrival, then after each arrival."""
    occupied = set(initial_occupied)

    def state():
        loads = {s: sum(BY_ID[i].section == s for i in occupied) for s in SECTIONS}
        return {
            "parked": len(occupied) - len(initial_occupied),
            "free": len(SPACES) - len(occupied),
            "pct": len(occupied) / len(SPACES),
            "loads": loads,
            "imbalance": statistics.pstdev(v / 15 for v in loads.values()),
        }

    states = [state()]
    for d in decisions:
        if d["parked"]:
            occupied.add(d["space"])
        states.append(state())
    return states


def payload(initial_occupied, decisions):
    return {
        "spaces": [{"id": s.id, "s": s.section, "x": s.x, "y": s.y} for s in SPACES],
        "initial": list(initial_occupied),
        "cars": [{"n": d["car_id"], "space": d["space"]} for d in decisions],
        "states": build_states(initial_occupied, decisions),
    }


def show_parking(initial_occupied, decisions=()):
    data = json.dumps(payload(initial_occupied, list(decisions))).replace("</", "<\\/")
    components.html(TEMPLATE.replace("__DATA__", data), height=760, scrolling=True)


TEMPLATE = """<!doctype html><meta charset="utf-8"><style>
body{margin:0;font:13px system-ui,sans-serif;color:#e8eeed;background:#12181c}
.bar{display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-bottom:8px}
button{border:1px solid #3a4850;background:#232e35;color:#e8eeed;border-radius:8px;padding:7px 14px;cursor:pointer}
button.on{background:#167a72;color:#fff;border-color:#167a72}
.kpi{display:flex;gap:8px;flex-wrap:wrap;margin-top:8px}
.kpi div{flex:1;min-width:110px;border:1px solid #2b373e;border-radius:10px;padding:8px 10px}
.kpi b{display:block;font-size:20px}
svg{width:100%;background:#1a2227;border-radius:14px}
text{fill:#e8eeed;font-family:system-ui,sans-serif;text-anchor:middle}
.key{display:inline-block;width:11px;height:11px;border-radius:3px;margin:0 4px 0 10px}
</style>
<div class="bar"><span id="ctl"><button id="play">Play</button> <button id="pause">Pause</button>
<button id="step">Step</button> <button id="reset">Reset</button></span>
<button id="v0" class="on">Space status</button><button id="v1">Section heatmap</button></div>
<div id="msg"></div>
<svg id="lot" viewBox="0 0 1000 560"></svg>
<div><i class="key" style="background:#8a949b"></i>Initially occupied<i class="key" style="background:#167a72"></i>New arrival
<i class="key" style="background:#e0982f"></i>Moving<i class="key" style="background:#fff;border:1px solid #9aa"></i>Available
&nbsp;&middot; Heatmap: darker = fuller section</div>
<div class="kpi" id="kpi"></div>
<script>
const D=__DATA__, svg=document.getElementById('lot'), NS='http://www.w3.org/2000/svg';
const X=x=>47+x*36, Y=y=>330-y*96, BY=Object.fromEntries(D.spaces.map(s=>[s.id,s]));
let k=0, heat=false, playing=false, raf=0, mover=null;
function el(tag,a,parent=svg,text){const e=document.createElementNS(NS,tag);
  for(const n in a)e.setAttribute(n,a[n]); if(text!=null)e.textContent=text; parent.appendChild(e); return e}
function car(x,y,color,label){const g=el('g',{transform:`translate(${x},${y})`});
  [[-16,-20],[11,-20],[-16,10],[11,10]].forEach(([a,b])=>el('rect',{x:a,y:b,width:5,height:12,rx:2,fill:'#1d2327'},g));
  el('path',{d:'M-12,-22Q-12,-29 0,-29Q12,-29 12,-22L13,22Q12,29 0,29Q-12,29 -13,22Z',fill:color},g);
  el('path',{d:'M-9,-13Q0,-18 9,-13L8,-5L-8,-5Z',fill:'#dcebf2'},g);
  el('path',{d:'M-8,13L8,13L9,19Q0,22 -9,19Z',fill:'#dcebf2'},g);
  [-8,8].forEach(a=>el('circle',{cx:a,cy:-25,r:2.2,fill:'#fff3b0'},g));
  if(label!=null)el('text',{y:8,fill:'#fff','font-size':12,'font-weight':700},g,label); return g}
function draw(){
  svg.innerHTML=''; const st=D.states[k], done={};
  D.cars.slice(0,k).forEach(c=>{if(c.space)done[c.space]=c.n});
  [...'ABCD'].forEach((s,i)=>{const xs=D.spaces.filter(p=>p.s===s).map(p=>X(p.x)), a=Math.min(...xs)-19, w=Math.max(...xs)+19-a, f=st.loads[s]/15;
    el('rect',{x:a,y:88,width:w,height:290,rx:10,fill:heat?`rgba(22,122,114,${.08+.85*f})`:'#232e35'});
    el('text',{x:a+w/2,y:80,'font-weight':700},svg,`SECTION ${s} · ${st.loads[s]}/15`);
    if(heat)el('text',{x:a+w/2,y:408,'font-size':20,'font-weight':700},svg,Math.round(f*100)+'%')});
  D.spaces.forEach(p=>{const x=X(p.x), y=Y(p.y), init=D.initial.includes(p.id), n=done[p.id];
    const g=el('g',{}); el('title',{},g,`${p.id}: ${init?'initially occupied':n!=null?'arrival '+n:'available'}`);
    el('rect',{x:x-17,y:y-38,width:34,height:78,fill:'none',stroke:'#3a4850'},g);
    if(!heat&&(init||n!=null))g.appendChild(car(x,y-3,init?'#8a949b':'#167a72',n));
    el('text',{x:x,y:y+38,'font-size':9,fill:'#a9b8b6'},g,p.id)});
  el('text',{x:45,y:30,'font-weight':700},svg,'GATE ▼'); el('rect',{x:20,y:40,width:960,height:24,rx:6,fill:'#2b373e'});
  [[2,'WEST DOOR'],[12.5,'MAIN ENTRANCE'],[23,'EAST DOOR']].forEach(([x,t])=>{
    el('rect',{x:X(x)-68,y:500,width:136,height:30,rx:7,fill:'#344f61'}); el('text',{x:X(x),y:520,fill:'#fff','font-weight':700},svg,t)});
  const items=[['Vehicles parked',st.parked],['Available spaces',st.free],['Occupancy',Math.round(st.pct*100)+'%'],
    ['Section imbalance',st.imbalance.toFixed(3)],['A / B / C / D',Object.values(st.loads).join(' / ')]];
  document.getElementById('kpi').innerHTML=items.map(([a,b])=>`<div>${a}<b>${b}</b></div>`).join('');
  const c=D.cars[k-1];
  document.getElementById('msg').textContent=!D.cars.length?'Simulated starting occupancy.':!c?`${D.cars.length} vehicles waiting at the gate.`:
    c.space?`Vehicle ${c.n} parked in ${c.space} (${k} of ${D.cars.length})`:`Vehicle ${c.n}: lot full, not parked (${k} of ${D.cars.length})`}
function stop(){playing=false; cancelAnimationFrame(raf); draw()}
function advance(){
  if(k>=D.cars.length){playing=false;return}
  const c=D.cars[k];
  if(!c.space){k++;draw();if(playing)setTimeout(()=>{if(playing)advance()},500);return}
  draw(); const p=BY[c.space], tx=X(p.x), ty=Y(p.y)-3, path=[[45,52],[tx,52],[tx,ty]];
  const len=[Math.abs(tx-45),Math.abs(ty-52)], total=len[0]+len[1]; let t0=null;
  mover=car(45,52,'#e0982f',c.n); document.getElementById('msg').textContent=`Vehicle ${c.n} driving to ${c.space}`;
  const frame=t=>{t0??=t; const d=Math.min(1,(t-t0)/900)*total, first=d<len[0], a=path[first?0:1], b=path[first?1:2];
    const f=first?d/len[0]:(d-len[0])/len[1], turn=first?(tx>45?90:-90):180;
    mover.setAttribute('transform',`translate(${a[0]+(b[0]-a[0])*f},${a[1]+(b[1]-a[1])*f}) rotate(${turn})`);
    if(d<total)raf=requestAnimationFrame(frame); else{k++;draw();if(playing)advance()}};
  raf=requestAnimationFrame(frame)}
const on=(id,f)=>document.getElementById(id).onclick=f;
on('play',()=>{if(playing)return;stop();if(k>=D.cars.length)k=0;playing=true;advance()});
on('pause',stop); on('step',()=>{stop();advance()}); on('reset',()=>{k=0;stop()});
[0,1].forEach(i=>on('v'+i,()=>{heat=!!i;document.getElementById('v0').className=i?'':'on';
  document.getElementById('v1').className=i?'on':'';stop()}));
if(!D.cars.length)document.getElementById('ctl').style.display='none';
draw();
</script>"""
