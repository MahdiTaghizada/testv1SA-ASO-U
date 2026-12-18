"""Canlı proqnozun interaktiv izahı: ağacın budaqları boyunca addım-addım səyahət."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from src.data_prep import BAKU_CENTER
from src.labels import FEATURE_AZ

ROOT = Path(__file__).resolve().parent
FONTS = "https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans+Condensed:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap"
# 2D kəsikdə göstərilə bilən xüsusiyyətlər (nöqtələr üçün məlumat var)
PT_COLS = ["area_m2", "rooms", "lat", "lng", "dist_center_km", "cat_new_build", "cat_old_stock", "cat_house_villa"]
FIXED = {"floor": (1, 25), "total_floors": (1, 30), "floor_ratio": (0, 1), "land_sot": (0, 15)}


@st.cache_data
def points(n: int = 2500) -> dict:
    d = np.load(ROOT / "results" / "plot_data.npz", allow_pickle=True)
    idx = d["eda_idx"]
    lat, lng = d["eda_lat"], d["eda_lng"]
    area, rooms, cat = d["eda_area"][idx], d["eda_rooms"][idx], d["eda_cat"][idx]
    ppm = d["eda_price"][idx] / area
    dist = np.hypot((lat - BAKU_CENTER[0]) * 111.2, (lng - BAKU_CENTER[1]) * 111.2 * np.cos(np.radians(BAKU_CENTER[0])))
    M = np.c_[area, rooms, lat, lng, dist, cat == "new_build", cat == "old_stock", cat == "house_villa"].astype(float)
    ok = np.isfinite(M).all(1) & np.isfinite(ppm)
    M, ppm = M[ok], ppm[ok]
    pick = np.random.default_rng(7).choice(len(M), min(n, len(M)), replace=False)
    rng = {c: [float(np.quantile(M[:, j], .02)), float(np.quantile(M[:, j], .96))] for j, c in enumerate(PT_COLS)}
    return {"cols": PT_COLS, "rows": np.round(np.c_[M[pick], ppm[pick]], 4).tolist(), "range": rng}


def _walk(tree, x, names, kind):
    val = (lambda i: float(np.exp(tree._value[i]))) if kind == "reg" else (lambda i: float(tree._proba[i, 1]))
    out = []
    for node, f, thr, left, n in tree.decision_path(x)[:-1]:
        sib = int(tree._right[node] if left else tree._left[node])
        out.append({"f": names[f], "thr": thr, "left": left, "n": n, "v": val(node),
                    "sn": int(tree._n_samples[sib]), "sv": val(sib)})
    leaf = tree.decision_path(x)[-1]
    return {"steps": out, "leaf": {"n": leaf[4], "v": val(leaf[0])}}


def payload(P, frame, model: str, mode: str = "full") -> dict:
    x = P.vector(frame)
    names = P.names
    reg, cls = P.b["tree_reg"], P.b["tree_cls"]
    paths = {"reg": _walk(reg, x[0], names, "reg"), "cls": _walk(cls, x[0], names, "cls")}
    used = {s["f"] for p in paths.values() for s in p["steps"]}
    pts = points()
    feats = {}
    for f in used:
        j = names.index(f)
        binary = all(abs(s["thr"] - .5) < 1e-9 for p in paths.values() for s in p["steps"] if s["f"] == f)
        lo, hi = (0, 1) if binary else pts["range"].get(f, FIXED.get(f, (0, 1)))
        feats[f] = {"name": FEATURE_AZ.get(f, f), "x": float(x[0, j]), "lo": lo, "hi": hi, "bin": binary}
    forest = None
    if model == "forest":
        forest = [float(np.exp(t.predict(x)[0])) for t in P.b["rf_reg"].estimators_]
    me = {c: float(x[0, names.index(c)]) for c in PT_COLS}
    return {"paths": paths, "feats": feats, "me": me, "pts": pts, "forest": forest if mode == "full" else None,
            "thr": float(P.threshold), "mode": mode}


HTML = r"""<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" href="__FONTS__"><style>
:root{--bg:#08101c;--p:#0e1829;--p2:#132036;--l:#203250;--fg:#dce6f4;--mu:#8aa0c0;--cy:#4cc9f0;--vi:#b79cff;--am:#ffd166;--gd:#43d17c}
*{box-sizing:border-box}body{margin:0;background:transparent;color:var(--fg);font:13px/1.45 "IBM Plex Sans",system-ui,sans-serif}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:10px}
.seg{display:inline-flex;border:1px solid var(--l);border-radius:9px;overflow:hidden}
button{font:inherit;color:var(--fg);background:var(--p);border:1px solid var(--l);border-radius:9px;padding:6px 12px;cursor:pointer}
.seg button{border:0;border-radius:0;border-right:1px solid var(--l)}.seg button:last-child{border-right:0}
.seg button[aria-pressed=true]{background:var(--cy);color:#04202b;font-weight:600}
button:hover{border-color:var(--cy)}button:focus-visible{outline:2px solid var(--cy);outline-offset:2px}
#step{font:500 12px "IBM Plex Mono",monospace;color:var(--mu);margin-left:auto}
input[type=range]{accent-color:var(--cy);width:160px}
.grid{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:12px}
.card{background:linear-gradient(160deg,rgba(19,32,54,.92),rgba(14,24,41,.92));border:1px solid var(--l);border-radius:14px;padding:12px 14px;min-width:0}
.card h4{margin:0 0 2px;font:600 14px "IBM Plex Sans Condensed",sans-serif;color:#eef5ff}.card .s{color:var(--mu);font-size:11.5px;margin-bottom:6px}
#treeWrap{height:712px;overflow:auto;scroll-behavior:smooth}
.right{display:flex;flex-direction:column;gap:12px}
svg text{font-family:"IBM Plex Sans",sans-serif}
.nd rect{fill:#132036;stroke:#2a4268;transition:all .35s}.nd.on rect{stroke:var(--cy);fill:#10304a;filter:drop-shadow(0 0 8px rgba(76,201,240,.6))}
.g{transition:opacity .45s}.hide{opacity:0}.dim{opacity:.32}
.edge{fill:none;stroke-width:2.4;stroke-linecap:round}
.mono{font-family:"IBM Plex Mono",monospace}
#ball{transition:transform .5s cubic-bezier(.4,0,.2,1)}
@keyframes ring{from{r:7;opacity:.9}to{r:20;opacity:0}}.pulse{animation:ring 1.4s infinite}
.now{border-color:rgba(255,209,102,.45);box-shadow:inset 3px 0 0 #ffd166;min-height:92px}
.now .k{font:600 10.5px "IBM Plex Mono",monospace;letter-spacing:.14em;color:#ffd166}.now .q{font:600 15px "IBM Plex Sans Condensed",sans-serif;color:#fff;margin:3px 0}
.now .a{color:#cfe0f5;font-size:12.5px}.now .a b{color:#4cc9f0}
body.mini .full{display:none!important}body.mini .grid{grid-template-columns:1fr}body.mini #treeWrap{height:auto;overflow:visible}
@media(max-width:760px){.grid{grid-template-columns:1fr}#treeWrap{height:460px}}
@media(prefers-reduced-motion:reduce){*{transition:none!important;animation:none!important}}
</style></head><body>
<div class="bar"><div class="seg" id="task"><button data-k="reg" aria-pressed="true">Qiymət ağacı</button><button data-k="cls" aria-pressed="false">Premium ağacı</button></div>
<button id="play">▶ Yenidən oynat</button><button id="prev" aria-label="Əvvəlki addım">‹</button><button id="next" aria-label="Növbəti addım">›</button>
<input id="scrub" type="range" min="0" value="0" aria-label="Addım"><span id="step"></span></div>
<div id="forest"></div>
<div class="card full" id="convCard" style="margin-bottom:12px"><h4 id="convT"></h4><div class="s">Hər sualdan sonra düyündəki elanlar azalır, proqnoz dəqiqləşir</div><svg id="conv" height="140" width="100%"></svg></div>
<div class="grid"><div class="card"><h4>Ağacın budaqları ilə səyahət</h4><div class="s">Hər düyündə bir sual. Cavab «hə» olsa sola (≤), «yox» olsa sağa (&gt;) gedir. Solğun budaq getmədiyimiz yoldur.</div>
<div id="treeWrap"><svg id="tree"></svg></div></div>
<div class="right full"><div class="card now" id="now"></div>
<div class="card"><h4>n ölçülü məkanda bölgə</h4><div class="s">Hər ox bir xüsusiyyətdir. Sarı ox indiki sualdır, xətt isə ağacın qoyduğu sərhəd; zolaq qalan bölgə, nöqtə sizin elanınız</div><svg id="pc" height="215" width="100%"></svg></div>
<div class="card"><h4 id="slT"></h4><div class="s" id="slS"></div><svg id="sl" height="270" width="100%"></svg></div></div></div>
<script>
const D=__DATA__,MINI=D.mode=="mini",NS="http://www.w3.org/2000/svg",$=s=>document.querySelector(s);
const el=(t,a,p)=>{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e;};
const fmtA=v=>Math.round(v).toLocaleString("en").replace(/,/g," ")+" AZN",fmtK=v=>v>=1e6?(v/1e6).toFixed(2)+"M":v>=1e3?Math.round(v/1e3)+"k":Math.round(v);
const nf=n=>n.toLocaleString("en").replace(/,/g," ");
let task="reg",cur=0,timer=null;
const LG=new Set(["area_m2","dist_center_km","land_sot"]),tf=(f,v)=>LG.has(f)?Math.log(Math.max(v,0)+1):v;
const fv=(f,v)=>(D.feats[f]||{}).bin?(v>.5?"bəli":"xeyr"):(f=="lat"||f=="lng"?v.toFixed(4):(+v.toPrecision(4)).toString());
const valTxt=v=>task=="reg"?fmtK(v)+" AZN":Math.round(v*100)+"% premium";
const colV=v=>task=="reg"?(v>D.thr?"#ffd166":"#4cc9f0"):(v>.5?"#ffd166":"#4cc9f0");
function path(){return D.paths[task];}
/* ---------- ağac ---------- */
function drawTree(){const P=path(),S=P.steps,svg=$("#tree");svg.innerHTML="";
 const W=$("#treeWrap").clientWidth-6,NW=Math.min(250,W*.52),dy=MINI?70:86,top=26;let dx=46,xs=[0];
 S.forEach(s=>xs.push(xs[xs.length-1]+(s.left?-dx:dx)));
 const span=Math.max(...xs)-Math.min(...xs),room=W-NW-170;if(span>room&&span>0){const k=room/span;xs=xs.map(v=>v*k);}
 const off=W/2-(Math.max(...xs)+Math.min(...xs))/2;xs=xs.map(v=>v+off);
 svg.setAttribute("width",W);svg.setAttribute("height",top+(S.length+1)*dy+60);
 const gE=el("g",{},svg),gN=el("g",{},svg);
 S.forEach((s,k)=>{const x=xs[k],y=top+k*dy,nx=xs[k+1],ny=y+dy,sx=Math.max(66,Math.min(W-66,x+(s.left?1:-1)*(NW/2+40))),sy=y+dy*.62;
  const g=el("g",{class:"g step",id:"st"+k},gE);
  el("path",{class:"edge",d:`M${x},${y+20} C${x},${y+50} ${nx},${ny-46} ${nx},${ny-20}`,stroke:colV(S[k+1]?S[k+1].v:P.leaf.v)},g);
  const sib=el("g",{class:"dim"},g);el("path",{class:"edge",d:`M${x},${y+20} Q${sx},${y+30} ${sx},${sy-12}`,stroke:"#3a5480","stroke-dasharray":"4 5"},sib);
  el("rect",{x:sx-62,y:sy-12,width:124,height:34,rx:8,fill:"#0e1829",stroke:"#2a4268"},sib);
  const t1=el("text",{x:sx,y:sy+2,"text-anchor":"middle","font-size":10.5,fill:"#8aa0c0"},sib);t1.textContent=(s.left?"yox → ":"hə → ")+nf(s.sn)+" elan";
  const t2=el("text",{x:sx,y:sy+15,"text-anchor":"middle","font-size":10.5,fill:colV(s.sv),class:"mono"},sib);t2.textContent=valTxt(s.sv);
  const lb=el("text",{x:(x+nx)/2+(s.left?-10:10),y:y+dy/2+10,"text-anchor":s.left?"end":"start","font-size":11,fill:"#4cc9f0","font-weight":600},g);lb.textContent=s.left?"hə · ≤":"yox · >";});
 const box=(k,x,y,l1,l2,leaf)=>{const g=el("g",{class:"g nd",id:"nd"+k},gN);
  el("rect",{x:x-NW/2,y:y-20,width:NW,height:leaf?52:42,rx:10},g);
  const a=el("text",{x,y:y-3,"text-anchor":"middle","font-size":12.5,fill:"#eef5ff","font-weight":600},g);a.textContent=l1;
  const b=el("text",{x,y:y+13,"text-anchor":"middle","font-size":10.5,fill:"#8aa0c0",class:"mono"},g);b.textContent=l2;return g;};
 S.forEach((s,k)=>{const F=D.feats[s.f],q=F.bin?F.name+"?":F.name+" ≤ "+fv(s.f,s.thr)+"?";
  box(k,xs[k],top+k*dy,q.length>34?q.slice(0,33)+"…":q,"sizin: "+fv(s.f,F.x)+" · "+nf(s.n)+" elan · "+valTxt(s.v));});
 const L=box(S.length,xs[S.length],top+S.length*dy,"Yarpaq: "+valTxt(P.leaf.v),nf(P.leaf.n)+" oxşar təlim elanı",1);L.querySelector("rect").setAttribute("stroke",colV(P.leaf.v));
 const ball=el("g",{id:"ball"},svg);el("circle",{r:7,fill:"#4cc9f0",class:"pulse"},ball);el("circle",{r:6,fill:"#e8fbff",stroke:"#4cc9f0","stroke-width":2},ball);
 svg._xs=xs;svg._top=top;svg._dy=dy;}
/* ---------- yaxınlaşma qrafiki ---------- */
function drawConv(){const P=path(),svg=$("#conv"),W=svg.clientWidth||400,H=140,m=[12,12,24,54];svg.innerHTML="";
 $("#convT").textContent=task=="reg"?"Qiymət necə formalaşır":"Premium ehtimalı necə formalaşır";
 const vals=P.steps.map(s=>s.v).concat(P.leaf.v),ns=P.steps.map(s=>s.n).concat(P.leaf.n),K=vals.length;
 let lo=Math.min(...vals),hi=Math.max(...vals);if(task=="reg"){lo=Math.min(lo,D.thr);hi=Math.max(hi,D.thr);lo*=.9;hi*=1.08;}else{lo=0;hi=1;}
 const X=i=>m[3]+i*(W-m[1]-m[3])/Math.max(1,K-1),Y=v=>m[0]+(1-(v-lo)/(hi-lo))*(H-m[0]-m[2]),nmax=Math.log(ns[0]+1);
 ns.forEach((n,i)=>el("rect",{x:X(i)-5,y:H-m[2]-Math.log(n+1)/nmax*40,width:10,height:Math.log(n+1)/nmax*40,fill:"#203250",class:"g cb",id:"cb"+i},svg));
 const ty=task=="reg"?D.thr:.5;el("line",{x1:m[3],x2:W-m[1],y1:Y(ty),y2:Y(ty),stroke:"#ffd166","stroke-dasharray":"3 4",opacity:.6},svg);
 const tl=el("text",{x:W-m[1],y:Y(ty)-4,"text-anchor":"end","font-size":10,fill:"#ffd166"},svg);tl.textContent=task=="reg"?"premium həddi":"50%";
 [lo,(lo+hi)/2,hi].forEach(v=>{const t=el("text",{x:m[3]-6,y:Y(v)+3,"text-anchor":"end","font-size":10,fill:"#8aa0c0",class:"mono"},svg);t.textContent=task=="reg"?fmtK(v):Math.round(v*100)+"%";});
 const pl=el("polyline",{fill:"none",stroke:"#4cc9f0","stroke-width":2.2,id:"cline"},svg);
 const d=el("circle",{r:5,fill:"#e8fbff",stroke:"#4cc9f0","stroke-width":2,id:"cdot"},svg);
 const lab=el("text",{"font-size":11,fill:"#eef5ff",class:"mono",id:"clab"},svg);
 const bt=el("text",{x:m[3],y:H-6,"font-size":10,fill:"#8aa0c0"},svg);bt.textContent="kök → yarpaq   (sütunlar: düyündəki elan sayı)";
 svg._f=i=>{pl.setAttribute("points",vals.slice(0,i+1).map((v,j)=>X(j)+","+Y(v)).join(" "));d.setAttribute("cx",X(i));d.setAttribute("cy",Y(vals[i]));
  const nr=X(i)>W-150;lab.setAttribute("x",nr?X(i)-10:X(i)+8);lab.setAttribute("text-anchor",nr?"end":"start");lab.setAttribute("y",Y(vals[i])-8);lab.textContent=valTxt(vals[i])+" · "+nf(ns[i])+" elan";
  ns.forEach((_,j)=>svg.querySelector("#cb"+j).setAttribute("fill",j<=i?"#2c5a7c":"#1a2a44"));};}
/* ---------- sərhədlər ---------- */
function bounds(i){const B={};path().steps.slice(0,i).forEach(s=>{const b=B[s.f]||(B[s.f]=[-Infinity,Infinity]);if(s.left)b[1]=Math.min(b[1],s.thr);else b[0]=Math.max(b[0],s.thr);});return B;}
function drawPC(){const svg=$("#pc"),W=svg.clientWidth||400,H=215,fs=[...new Set(path().steps.map(s=>s.f))].slice(0,10);svg.innerHTML="";
 const X=j=>30+j*(W-60)/Math.max(1,fs.length-1),T=22,Bt=H-44,Y=(f,v)=>{const F=D.feats[f],t=(tf(f,v)-tf(f,F.lo))/(tf(f,F.hi)-tf(f,F.lo)||1);return Bt-Math.max(0,Math.min(1,t))*(Bt-T);};
 fs.forEach((f,j)=>{const x=X(j);el("line",{x1:x,x2:x,y1:T,y2:Bt,stroke:"#2a4268","stroke-width":2},svg);
  el("rect",{x:x-7,y:T,width:14,height:Bt-T,rx:4,fill:"#4cc9f0",opacity:.22,id:"pb"+j,style:"transition:all .45s"},svg);
  const t=el("text",{x,y:H-26,"text-anchor":"middle","font-size":10,fill:"#cfe0f5"},svg);const nm=D.feats[f].name.replace(/ \(.*\)/,"");t.textContent=nm.length>11?nm.slice(0,10)+"…":nm;
  const u=el("text",{x,y:H-13,"text-anchor":"middle","font-size":9.5,fill:"#8aa0c0",class:"mono"},svg);u.textContent=fv(f,D.feats[f].x);});
 el("polyline",{fill:"none",stroke:"#e8fbff","stroke-width":1.6,opacity:.8,points:fs.map((f,j)=>X(j)+","+Y(f,D.feats[f].x)).join(" ")},svg);
 fs.forEach((f,j)=>el("circle",{cx:X(j),cy:Y(f,D.feats[f].x),r:4.5,fill:"#e8fbff",stroke:"#4cc9f0","stroke-width":2},svg));
 const tk=el("line",{stroke:"#ffd166","stroke-width":3,"stroke-linecap":"round"},svg),tt=el("text",{"font-size":10.5,fill:"#ffd166",class:"mono"},svg);
 svg._f=i=>{const B=bounds(i),st=path().steps[i],cf=st?st.f:null,j=fs.indexOf(cf);
  if(j>=0){const x=X(j),y=Y(cf,st.thr);tk.setAttribute("x1",x-16);tk.setAttribute("x2",x+16);tk.setAttribute("y1",y);tk.setAttribute("y2",y);tk.style.display="";
   tt.setAttribute("x",x+(j>fs.length/2?-20:20));tt.setAttribute("y",y+(st.left?14:-6));tt.setAttribute("text-anchor",j>fs.length/2?"end":"start");
   tt.textContent=(st.left?"▼ ≤ ":"▲ > ")+fv(cf,st.thr);tt.style.display="";}else{tk.style.display="none";tt.style.display="none";}
  fs.forEach((f,j)=>{const b=B[f]||[-Infinity,Infinity],r=svg.querySelector("#pb"+j);
  const y1=Y(f,Math.min(b[1],D.feats[f].hi)),y0=Y(f,Math.max(b[0],D.feats[f].lo));r.setAttribute("y",y1);r.setAttribute("height",Math.max(3,y0-y1));
  r.setAttribute("fill",f==cf?"#ffd166":"#4cc9f0");r.setAttribute("opacity",f==cf?.55:(B[f]?.38:.12));});};}
/* ---------- 2D kəsik ---------- */
function drawSlice(){const svg=$("#sl"),W=svg.clientWidth||400,H=270,m=[22,10,30,46],C=D.pts.cols;svg.innerHTML="";
 const cnt={};path().steps.forEach(s=>{if(C.includes(s.f)&&!s.f.startsWith("cat_"))cnt[s.f]=(cnt[s.f]||0)+1;});
 let ax=Object.keys(cnt).sort((a,b)=>cnt[b]-cnt[a]);["area_m2","dist_center_km"].forEach(f=>{if(ax.length<2&&!ax.includes(f))ax.push(f);});ax=ax.slice(0,2);
 if(ax.includes("lat")&&ax.includes("lng"))ax=["lng","lat"];
 const [fx,fy]=ax,ix=C.indexOf(fx),iy=C.indexOf(fy),R=D.pts.range,nm=f=>(D.feats[f]||{name:f}).name;
 $("#slT").textContent="2D kəsik: "+nm(fx)+" × "+nm(fy);$("#slS").textContent="Yolda ən çox soruşulan iki xüsusiyyət. Parlaq nöqtələr bu ana qədərki bütün şərtlərə uyğun real elanlardır";
 const X=v=>m[3]+(tf(fx,v)-tf(fx,R[fx][0]))/(tf(fx,R[fx][1])-tf(fx,R[fx][0]))*(W-m[1]-m[3]),Y=v=>H-m[2]-(tf(fy,v)-tf(fy,R[fy][0]))/(tf(fy,R[fy][1])-tf(fy,R[fy][0]))*(H-m[0]-m[2]);
 const g=el("g",{},svg),dots=D.pts.rows.map(r=>{const c=el("circle",{cx:X(Math.max(R[fx][0],Math.min(R[fx][1],r[ix]))),cy:Y(Math.max(R[fy][0],Math.min(R[fy][1],r[iy]))),r:2,fill:r[8]>2500?"#ffd166":r[8]>1500?"#b79cff":"#4cc9f0",opacity:.7,style:"transition:opacity .4s"},g);return [c,r];});
 [[fx,X,0],[fy,Y,1]].forEach(([f,S,v])=>[R[f][0],R[f][1]].forEach(val=>{const t=el("text",{"font-size":9.5,fill:"#8aa0c0",class:"mono"},svg);t.textContent=fv(f,val);
  if(v){t.setAttribute("x",m[3]-4);t.setAttribute("y",S(val)+3);t.setAttribute("text-anchor","end");}else{t.setAttribute("x",S(val));t.setAttribute("y",H-m[2]+14);t.setAttribute("text-anchor","middle");}}));
 const box=el("rect",{fill:"rgba(76,201,240,.06)",stroke:"#4cc9f0","stroke-width":1.5,"stroke-dasharray":"5 4",rx:3,style:"transition:all .45s"},svg);
 const yx=X(D.me[fx]),yy=Y(D.me[fy]);
 el("circle",{cx:yx,cy:yy,r:8,fill:"none",stroke:"#e8fbff",class:"pulse"},svg);el("circle",{cx:yx,cy:yy,r:5,fill:"#e8fbff",stroke:"#4cc9f0","stroke-width":2},svg);
 const keep=el("rect",{fill:"rgba(255,209,102,.13)",style:"transition:all .45s"},svg),cut=el("line",{stroke:"#ffd166","stroke-width":2.5,style:"transition:all .45s"},svg);
 const note=el("text",{x:m[3]+6,y:m[0]+10,"font-size":10.5,fill:"#ffd166"},svg);
 const info=el("text",{x:W-m[1],y:m[0]+10,"text-anchor":"end","font-size":11,fill:"#eef5ff",class:"mono"},svg);
 svg._f=i=>{const B=bounds(i);let n=0;dots.forEach(([c,r])=>{const ok=Object.entries(B).every(([f,b])=>{const j=C.indexOf(f);return j<0||(r[j]>b[0]&&r[j]<=b[1]);});c.setAttribute("opacity",ok?.85:.07);n+=ok;});
  const bx=B[fx]||[-Infinity,Infinity],by=B[fy]||[-Infinity,Infinity],cl=(v,f)=>Math.max(R[f][0],Math.min(R[f][1],v));
  const x0=X(cl(bx[0],fx)),x1=X(cl(bx[1],fx)),y0=Y(cl(by[0],fy)),y1=Y(cl(by[1],fy));
  box.setAttribute("x",x0);box.setAttribute("width",Math.max(2,x1-x0));box.setAttribute("y",y1);box.setAttribute("height",Math.max(2,y0-y1));info.textContent=nf(n)+" / "+nf(dots.length)+" nöqtə";
  const st=path().steps[i],sh=v=>{[keep,cut].forEach(e=>e.style.display=v);};note.textContent="";
  if(!st){sh("none");return;}
  if(st.f==fx||st.f==fy){sh("");const t=st.f==fx?X(cl(st.thr,fx)):Y(cl(st.thr,fy));
   if(st.f==fx){cut.setAttribute("x1",t);cut.setAttribute("x2",t);cut.setAttribute("y1",y1);cut.setAttribute("y2",y0);
    keep.setAttribute("y",y1);keep.setAttribute("height",Math.max(2,y0-y1));keep.setAttribute("x",st.left?x0:t);keep.setAttribute("width",Math.max(2,st.left?t-x0:x1-t));}
   else{cut.setAttribute("y1",t);cut.setAttribute("y2",t);cut.setAttribute("x1",x0);cut.setAttribute("x2",x1);
    keep.setAttribute("x",x0);keep.setAttribute("width",Math.max(2,x1-x0));keep.setAttribute("y",st.left?t:y1);keep.setAttribute("height",Math.max(2,st.left?y0-t:t-y1));}
   note.textContent="kəsik: "+qOf(st)+" → "+(st.left?"hə":"yox");}
  else{sh("none");note.textContent="indiki sual ("+D.feats[st.f].name+") bu kəsikdə deyil, n ölçülü oxlara baxın";}};}
/* ---------- meşə ---------- */
function drawForest(){const F=D.forest,box=$("#forest");if(!F){box.innerHTML="";return;}
 box.innerHTML='<div class="card" style="margin-bottom:12px"><h4>Random Forest: 50 ağacın səsi</h4><div class="s">Hər nöqtə bir ağacın proqnozudur. Yekun qiymət onların ortasıdır; aşağıdakı səyahət isə izah üçün tək ağacın yoludur</div><svg id="fs" height="92" width="100%"></svg></div>';
 const svg=$("#fs"),W=svg.clientWidth||800,lo=Math.min(...F,D.thr)*.92,hi=Math.max(...F,D.thr)*1.06,X=v=>16+(Math.log(v)-Math.log(lo))/(Math.log(hi)-Math.log(lo))*(W-32);
 const mean=Math.exp(F.reduce((a,v)=>a+Math.log(v),0)/F.length);el("line",{x1:X(D.thr),x2:X(D.thr),y1:6,y2:70,stroke:"#ffd166","stroke-dasharray":"3 4"},svg);
 const s=[...F].sort((a,b)=>a-b),bins={};s.forEach((v,i)=>{const b=Math.round(X(v)/9);bins[b]=(bins[b]||0)+1;const c=el("circle",{cx:X(v),cy:-10,r:4.2,fill:v>D.thr?"#ffd166":"#4cc9f0",opacity:.9,style:`transition:cy .6s cubic-bezier(.3,1.4,.5,1) ${i*25}ms`},svg);requestAnimationFrame(()=>requestAnimationFrame(()=>c.setAttribute("cy",66-(bins[b]-1)*9)));});
 el("line",{x1:X(mean),x2:X(mean),y1:4,y2:72,stroke:"#e8fbff","stroke-width":2},svg);const t=el("text",{x:X(mean)+6,y:14,"font-size":11,fill:"#e8fbff",class:"mono"},svg);t.textContent="orta: "+fmtA(mean);
 const a=el("text",{x:16,y:88,"font-size":10,fill:"#8aa0c0",class:"mono"},svg);a.textContent=fmtA(lo);const b=el("text",{x:W-16,y:88,"text-anchor":"end","font-size":10,fill:"#8aa0c0",class:"mono"},svg);b.textContent=fmtA(hi);}
/* ---------- idarə ---------- */
function qOf(s){const F=D.feats[s.f];return F.bin?F.name+"?":F.name+" ≤ "+fv(s.f,s.thr)+"?";}
function drawNow(){const P=path(),K=P.steps.length,b=$("#now");if(!b)return;
 if(cur>=K){b.innerHTML=`<div class="k">YARPAQ</div><div class="q">${valTxt(P.leaf.v)}</div><div class="a">${nf(P.leaf.n)} oxşar təlim elanı. Proqnoz onların ${task=="reg"?"orta qiymətidir":"premium payıdır"}.</div>`;return;}
 const s=P.steps[cur],F=D.feats[s.f],nx=cur+1<K?P.steps[cur+1].n:P.leaf.n;
 b.innerHTML=`<div class="k">ADDIM ${cur+1} / ${K} · İNDİKİ BÖLÜNMƏ</div><div class="q">${qOf(s)}</div><div class="a">Sizin dəyər <b>${fv(s.f,F.x)}</b> → <b>${s.left?"hə, sola (≤)":"yox, sağa (&gt;)"}</b> · ${nf(s.n)} elan → ${nf(nx)} elan</div>`;}
function show(i){const P=path(),K=P.steps.length;cur=Math.max(0,Math.min(K,i));const svg=$("#tree"),xs=svg._xs;
 document.querySelectorAll("#tree .step").forEach((g,k)=>g.classList.toggle("hide",k>=cur));
 document.querySelectorAll("#tree .nd").forEach((g,k)=>{g.classList.toggle("hide",k>cur);g.classList.toggle("on",k==cur);});
 const y=svg._top+cur*svg._dy;$("#ball").setAttribute("transform",`translate(${xs[cur]},${y-26})`);
 const w=$("#treeWrap");if(!MINI)w.scrollTop=Math.max(0,y-w.clientHeight/2);
 ["#conv","#pc","#sl"].forEach(q=>{const e=$(q);if(e&&e._f&&!MINI)e._f(cur);});drawNow();$("#scrub").max=K;$("#scrub").value=cur;
 $("#step").textContent=cur<K?`addım ${cur+1} / ${K+1}`:"yarpaq · "+valTxt(P.leaf.v);}
function play(from){clearInterval(timer);show(from||0);if(matchMedia("(prefers-reduced-motion: reduce)").matches){show(99);return;}
 timer=setInterval(()=>{if(cur>=path().steps.length){clearInterval(timer);return;}show(cur+1);},650);}
function all(){drawTree();if(!MINI){drawConv();drawPC();drawSlice();}}
$("#task").addEventListener("click",e=>{const b=e.target.closest("button");if(!b)return;task=b.dataset.k;document.querySelectorAll("#task button").forEach(x=>x.setAttribute("aria-pressed",x==b));all();play(0);});
$("#play").onclick=()=>play(0);$("#prev").onclick=()=>{clearInterval(timer);show(cur-1);};$("#next").onclick=()=>{clearInterval(timer);show(cur+1);};
$("#scrub").oninput=e=>{clearInterval(timer);show(+e.target.value);};
addEventListener("resize",()=>{const c=cur;all();show(c);});
if(MINI)document.body.classList.add("mini");else drawForest();all();play(0);
</script></body></html>"""


def tree_journey(data: dict, height: int | None = None):
    if data.get("mode") == "mini":
        k = max(len(p["steps"]) for p in data["paths"].values())
        h = height or (150 + (k + 1) * 70 + 40)
    else:
        h = height or (1090 + (130 if data.get("forest") else 0))
    doc = HTML.replace("__FONTS__", FONTS).replace("__DATA__", json.dumps(data, separators=(",", ":")))
    components.html(doc, height=h, scrolling=False)
