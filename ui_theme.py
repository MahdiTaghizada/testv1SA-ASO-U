"""AY NEXUS üslubunda tünd «nəzarət otağı» teması və 3D Bakı qiymət şəhəri (hero)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
FONTS = "https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans+Condensed:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap"

CSS = """<style>
@import url('""" + FONTS + """');
:root{--bg:#08101c;--panel:#0e1829;--panel2:#132036;--line:#203250;--fg:#dce6f4;--muted:#8aa0c0;
--cy:#4cc9f0;--vi:#b79cff;--am:#ffd166;--good:#43d17c;--warn:#f2b84b;--bad:#ff5d6c;
--fb:"IBM Plex Sans",system-ui,"Segoe UI",sans-serif;--fh:"IBM Plex Sans Condensed","IBM Plex Sans",sans-serif;--fm:"IBM Plex Mono",ui-monospace,Consolas,monospace}
html,body,[class*="css"],.stMarkdown,p,li,label{font-family:var(--fb)}
h1,h2,h3,h4{font-family:var(--fh)!important;letter-spacing:.01em}
[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDeployButton"],#MainMenu,footer{display:none!important}
[data-testid="stAppViewContainer"]{background:radial-gradient(1200px 600px at 85% -10%,rgba(76,201,240,.08),transparent 60%),radial-gradient(900px 500px at -10% 110%,rgba(183,156,255,.06),transparent 60%),var(--bg);color:var(--fg)}
.block-container{max-width:1280px;padding-top:1rem;padding-bottom:4rem}
/* sidebar = NEXUS naviqasiyası */
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0a1322,#08101c);border-right:1px solid var(--line)}
[data-testid="stSidebar"] *{color:var(--fg)}
[data-testid="stSidebar"] [role="radiogroup"]{gap:4px}
[data-testid="stSidebar"] [role="radiogroup"] label{width:100%;padding:9px 12px;border-radius:9px;border:1px solid transparent;transition:background .2s,border-color .2s}
[data-testid="stSidebar"] [role="radiogroup"] label>div:first-child,[data-testid="stSidebar"] [role="radiogroup"] label>div>div:first-child:not([data-testid]){display:none}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:rgba(76,201,240,.06)}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked),[data-testid="stSidebar"] label[data-selected="true"]{background:linear-gradient(90deg,rgba(76,201,240,.16),rgba(76,201,240,.03));border-color:rgba(76,201,240,.45);box-shadow:inset 3px 0 0 var(--cy)}
.brand{display:flex;gap:12px;align-items:center;padding:6px 2px 16px}
.brand .logo{width:42px;height:42px;border-radius:12px;padding:2px;background:linear-gradient(135deg,#4cc9f0,#b79cff,#ff7a3d,#43d17c)}
.brand .logo i{display:grid;place-items:center;width:100%;height:100%;border-radius:10px;background:#07111e;font:700 18px var(--fh);font-style:normal}
.brand b{display:block;font:700 17px/1.1 var(--fh);letter-spacing:.06em}
.brand span{font:500 10px var(--fm);color:var(--cy);letter-spacing:.2em}
.sb-k{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:16px}
.sb-k div{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:9px 10px}
.sb-k small{display:block;color:var(--muted)!important;font-size:.66rem}
.sb-k b{font:600 1.05rem var(--fm)}
/* yuxarı status zolağı */
.status{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 14px}
.status span{display:inline-flex;align-items:center;gap:7px;padding:5px 12px;border:1px solid var(--line);border-radius:99px;background:rgba(14,24,41,.8);font:500 12px var(--fm);color:var(--fg)}
.status i{width:7px;height:7px;border-radius:50%;background:var(--good);box-shadow:0 0 0 0 rgba(67,209,124,.6);animation:pulse 2.2s infinite}
.status i.cy{background:var(--cy);animation-delay:.6s}.status i.vi{background:var(--vi);animation-delay:1.2s}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(76,201,240,.5)}70%{box-shadow:0 0 0 8px rgba(76,201,240,0)}100%{box-shadow:0 0 0 0 rgba(76,201,240,0)}}
@keyframes rise{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
@keyframes grow{from{width:0}}
/* kartlar */
.card,.metric-card,.result,.rule{animation:rise .5s ease-out both}
.card{background:linear-gradient(160deg,rgba(19,32,54,.92),rgba(14,24,41,.92));border:1px solid var(--line);border-radius:14px;padding:20px 24px;margin:10px 0 16px}
.card h2,.card h3,.card h4{color:#eef5ff;margin:0 0 .55rem}
.card p,.card li{color:#b4c4da;font-size:.95rem;line-height:1.7}
.card strong{color:#fff}
.card.accent{box-shadow:inset 3px 0 0 var(--cy)}.card.warn{box-shadow:inset 3px 0 0 var(--warn)}
.metric-card{position:relative;overflow:hidden;min-height:108px;border:1px solid var(--line);border-radius:12px;padding:14px 16px;background:var(--panel);margin-bottom:10px}
.metric-card:before{content:"";position:absolute;inset:0 0 auto;height:2px;background:linear-gradient(90deg,var(--cy),var(--vi),transparent)}
.metric-card .label{color:var(--muted);font:600 .68rem var(--fh);text-transform:uppercase;letter-spacing:.1em}
.metric-card .value{font:600 1.6rem/1.2 var(--fm);margin-top:.4rem;color:#fff;font-variant-numeric:tabular-nums}
.metric-card .sub{color:var(--muted);font-size:.78rem;margin-top:.25rem}
.metric-card.hi{border-color:rgba(76,201,240,.5);background:linear-gradient(160deg,rgba(76,201,240,.12),var(--panel) 60%);box-shadow:0 0 24px rgba(76,201,240,.12)}
.metric-card.hi .value{background:linear-gradient(90deg,#fff,#9be7ff);-webkit-background-clip:text;background-clip:text;color:transparent}
.section-head{margin:30px 0 10px}
.section-head h2{margin:0;font-size:1.6rem;font-weight:700;background:linear-gradient(90deg,#fff,#a9e8ff 70%);-webkit-background-clip:text;background-clip:text;color:transparent}
.section-head p{color:var(--muted);margin:.25rem 0}
.pills{margin-top:16px;display:flex;flex-wrap:wrap;gap:7px}
.pill{border:1px solid var(--line);background:rgba(19,32,54,.85);color:#cfe0f5;border-radius:99px;padding:4px 12px;font-size:.78rem;font-weight:500}
.pill.blue{border-color:rgba(76,201,240,.4);color:#9be7ff}.pill.gray{color:var(--muted)}
/* qrafiklər */
.chart-box{background:#0b1524;border:1px solid var(--line);border-radius:14px 14px 0 0;padding:12px 12px 6px;margin-top:14px;transition:border-color .25s}
.chart-box:hover{border-color:rgba(76,201,240,.5)}
.chart-box img{width:100%;height:auto;display:block;border-radius:8px;background:#0d1927}
.chart-explain{background:var(--panel);border:1px solid var(--line);border-top:0;border-radius:0 0 14px 14px;padding:16px 22px 18px;margin:0 0 26px;box-shadow:inset 3px 0 0 var(--cy)}
.chart-explain h3{margin:0 0 6px;font-size:1.05rem;color:#eef5ff}
.chart-explain p{color:#b4c4da;font-size:.95rem;line-height:1.7;margin:.3rem 0}
.chart-explain strong{color:var(--cy)}
/* qərar yolu: addımlar ardıcıl açılır, ağacın kökdən yarpağa getdiyi kimi */
.step{display:flex;gap:14px;align-items:flex-start;padding:9px 0;border-bottom:1px dashed var(--line);animation:rise .45s ease-out both}
""" + "".join(f".step:nth-child({i}){{animation-delay:{i*0.12:.2f}s}}" for i in range(1, 16)) + """
.step:last-child{border-bottom:0}
.step .n{flex:0 0 28px;height:28px;border-radius:8px;background:rgba(76,201,240,.12);border:1px solid rgba(76,201,240,.35);color:var(--cy);font:600 .8rem var(--fm);display:flex;align-items:center;justify-content:center}
.step .q{color:#eef5ff;font-weight:600;font-size:.95rem}.step .a{color:var(--cy);font-weight:700;margin-left:6px}.step .m{color:var(--muted);font-size:.78rem}
.step.leaf .n{background:var(--cy);color:#04202b;box-shadow:0 0 16px rgba(76,201,240,.6)}
.result{position:relative;overflow:hidden;border:1px solid rgba(76,201,240,.4);border-radius:18px;padding:26px 30px;margin:14px 0;background:linear-gradient(135deg,rgba(76,201,240,.1),rgba(14,24,41,.95) 55%);box-shadow:0 0 40px rgba(76,201,240,.12)}
.result:after{content:"";position:absolute;inset:0;background:linear-gradient(100deg,transparent 30%,rgba(155,231,255,.08) 50%,transparent 70%);transform:translateX(-100%);animation:sweep 1.6s .3s ease-out}
@keyframes sweep{to{transform:translateX(100%)}}
.result .big{font:600 2.7rem/1.1 var(--fm);background:linear-gradient(90deg,#fff,#9be7ff);-webkit-background-clip:text;background-clip:text;color:transparent}
.result .lab{color:var(--muted);font:600 .7rem var(--fh);text-transform:uppercase;letter-spacing:.1em}
.result .range{color:var(--muted);font-size:.88rem;margin-top:.3rem}
.badge{display:inline-block;border-radius:99px;padding:5px 15px;font-weight:700;font-size:.88rem}
.badge.prem{background:rgba(255,209,102,.12);color:var(--am);border:1px solid rgba(255,209,102,.45)}
.badge.std{background:rgba(76,201,240,.12);color:#9be7ff;border:1px solid rgba(76,201,240,.45)}
.bar{height:10px;border-radius:99px;background:var(--line);overflow:hidden;margin-top:8px}
.bar>div{height:100%;border-radius:99px;background:linear-gradient(90deg,#4cc9f0,#b79cff,#ffd166);animation:grow 1.2s cubic-bezier(.2,.8,.2,1) both}
.rule{border:1px solid var(--line);border-radius:12px;padding:12px 16px;margin:8px 0;background:var(--panel);transition:transform .2s,border-color .2s}
.rule:hover{transform:translateX(4px);border-color:rgba(76,201,240,.4)}
.rule .t{color:#cfe0f5;font-size:.9rem;line-height:1.65}.rule .t b{color:#9be7ff}.rule .r{margin-top:6px;font-weight:700;font-size:.86rem}
.rule.prem{box-shadow:inset 3px 0 0 var(--am)}.rule.prem .r{color:var(--am)}
.rule.std{box-shadow:inset 3px 0 0 var(--cy)}.rule.std .r{color:#9be7ff}
.stButton>button{min-height:46px;border-radius:10px;background:linear-gradient(135deg,#4cc9f0,#3aa3d8);border:0;color:#04202b!important;font-weight:700;box-shadow:0 6px 24px rgba(76,201,240,.25);transition:transform .15s,box-shadow .2s}
.stButton>button:hover{transform:translateY(-1px);box-shadow:0 10px 30px rgba(76,201,240,.4)}
[data-testid="stDataFrame"]{border-radius:12px;border:1px solid var(--line);overflow:hidden}
div[data-baseweb="select"]>div,div[data-baseweb="input"]>div{border-radius:9px!important;background:var(--panel)!important;border-color:var(--line)!important}
[data-testid="stSlider"] [role="slider"]{box-shadow:0 0 0 4px rgba(76,201,240,.2)}
iframe{border-radius:18px}
.stHeadingAnchor,a[href^="#"]{display:none!important}
button[title="View fullscreen"]{display:none!important}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>"""


def brand() -> str:
    return ('<div class="brand"><div class="logo"><i>🌳</i></div><div><b>BAKI ƏMLAK</b>'
            '<span>QƏRAR AĞACLARI</span></div></div>')


def status_bar(rows: int, f1: float, r2: float) -> str:
    n = f"{rows:,}".replace(",", " ")
    return (f'<div class="status"><span><i></i>Modellər hazırdır</span><span><i class="cy"></i>{n} elan</span>'
            f'<span><i class="vi"></i>Random Forest · F1 {f1:.3f} · R² {r2:.3f}</span></div>')


LAT0, LNG0 = 40.42, 49.95
KX, KZ = 111.32 * np.cos(np.radians(LAT0)), 110.57


def _xz(lat, lng):
    return (np.asarray(lng) - LNG0) * KX, -(np.asarray(lat) - LAT0) * KZ


@st.cache_data
def geo_cells(cell_km: float = 0.6) -> dict:
    """Real elan koordinatlarını Abşeron üzərində xanalara yığır: [x_km, z_km, say, median AZN/m²] + sahil xətti."""
    d = np.load(ROOT / "results" / "plot_data.npz", allow_pickle=True)
    idx = d["eda_idx"]
    lat, lng = d["eda_lat"], d["eda_lng"]
    ppm = d["eda_price"][idx] / d["eda_area"][idx]
    keep = (lat > 40.15) & (lat < 40.7) & (lng > 49.4) & (lng < 50.5) & np.isfinite(ppm)
    x, z = _xz(lat[keep], lng[keep])
    gx, gz = np.floor(x / cell_km).astype(int), np.floor(z / cell_km).astype(int)
    out = {}
    for a, b, p in zip(gx, gz, ppm[keep]):
        out.setdefault((a, b), []).append(p)
    cells = [[round((a + .5) * cell_km, 2), round((b + .5) * cell_km, 2), len(ps), round(float(np.median(ps)))]
             for (a, b), ps in out.items()]
    coast = []
    cpath = ROOT / "assets" / "baku_coast.json"
    if cpath.exists():          # Natural Earth 1:10m sahil xətti (ictimai domen)
        for seg in json.loads(cpath.read_text()):
            a = np.array(seg)
            if np.allclose(a[0], a[-1]):
                ring = a
            else:               # materik: qərb kənarı ilə bağlanır
                ring = np.vstack([a, [[49.3, a[-1, 1]], [49.3, a[0, 1]]]])
            cx, cz = _xz(ring[:, 1], ring[:, 0])
            coast.append(np.round(np.c_[cx, cz], 2).tolist())
    return {"cells": cells, "coast": coast}


HERO = r"""<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" href="__FONTS__">
<style>
html,body{margin:0;height:100%;background:#050b18;overflow:hidden;font-family:"IBM Plex Sans",system-ui,sans-serif;color:#dce6f4}
#c{position:absolute;inset:0;cursor:grab}#c:active{cursor:grabbing}
.ov{position:absolute;left:0;top:0;bottom:0;width:min(560px,62%);padding:38px 40px;box-sizing:border-box;pointer-events:none;
 background:linear-gradient(90deg,rgba(5,11,24,.94) 55%,transparent)}
.k{font:600 11px "IBM Plex Mono",monospace;letter-spacing:.24em;color:#4cc9f0;animation:in .7s .1s both}
h1{font:700 44px/1.05 "IBM Plex Sans Condensed",sans-serif;margin:14px 0;background:linear-gradient(90deg,#fff,#9be7ff 80%);-webkit-background-clip:text;background-clip:text;color:transparent;animation:in .7s .25s both}
p{color:#a9bdd8;font-size:15px;line-height:1.65;margin:0;animation:in .7s .4s both}
.chips{display:flex;flex-wrap:wrap;gap:7px;margin-top:18px;animation:in .7s .55s both}
.chips span{border:1px solid #203250;background:rgba(19,32,54,.8);border-radius:99px;padding:4px 11px;font-size:12px}
.lg{position:absolute;right:22px;bottom:18px;font:500 11px "IBM Plex Mono",monospace;color:#8aa0c0;text-align:right}
.lg i{display:block;width:180px;height:6px;border-radius:3px;margin:6px 0 4px auto;background:linear-gradient(90deg,#1f7a8c,#4cc9f0,#b79cff,#ffd166)}
.hint{position:absolute;right:22px;top:18px;font:500 11px "IBM Plex Mono",monospace;color:#8aa0c0;border:1px solid #203250;border-radius:99px;padding:4px 10px;background:rgba(7,14,26,.7)}
.lab{position:absolute;left:0;top:0;pointer-events:none;transform:translate(-50%,-100%);font:600 10px "IBM Plex Sans Condensed",sans-serif;letter-spacing:.08em;
 color:#cfe3ff;background:rgba(7,14,26,.78);border:1px solid #203250;border-radius:5px;padding:2px 7px;white-space:nowrap;opacity:0;transition:opacity .6s}
.brk{position:absolute;width:18px;height:18px;border:2px solid rgba(76,201,240,.5)}
.tl{left:10px;top:10px;border-right:0;border-bottom:0}.br{right:10px;bottom:10px;border-left:0;border-top:0}
@keyframes in{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:none}}
@media(max-width:700px){.ov{width:100%;background:linear-gradient(180deg,rgba(5,11,24,.95) 45%,transparent)}h1{font-size:30px}.lg{display:none}}
</style></head><body>
<canvas id="c"></canvas><div id="labels"></div>
<div class="ov"><div class="k">BINA.AZ · __ROWS__ ELAN · SAF NUMPY</div>
<h1>Qərar ağacları və Bakı əmlak bazarı</h1>
<p>Real elan koordinatları Abşeron sahil xəttinin üzərində: hər sütun 600×600 m-lik xanadır, hündürlüyü elan sayı, rəngi orta qiymət/m².</p>
<div class="chips"><span>CART · Gini / entropiya / MSE</span><span>Budama (CCP)</span><span>Random Forest · OOB</span><span>scikit-learn ilə yoxlanıb</span></div></div>
<div class="hint">sürüşdürərək fırladın</div>
<div class="lg">orta qiymət, AZN/m²<i></i>__LO__ — __HI__</div>
<div class="brk tl"></div><div class="brk br"></div>
__THREE__
<script>
const G=__DATA__,D=G.cells, cv=document.getElementById('c');
if(!window.THREE){document.querySelector('.hint').textContent='3D üçün internet lazımdır';}else{
const R=new THREE.WebGLRenderer({canvas:cv,antialias:true});R.setPixelRatio(Math.min(devicePixelRatio,2));
const S=new THREE.Scene();S.fog=new THREE.FogExp2(0x050b18,0.011);
const C=new THREE.PerspectiveCamera(42,1,.1,400);
S.add(new THREE.HemisphereLight(0x9bd8ff,0x0a1426,.9));const dl=new THREE.DirectionalLight(0xffffff,.7);dl.position.set(10,30,12);S.add(dl);
const g=new THREE.GridHelper(140,70,0x13233c,0x0d1a2e);g.position.y=-.02;S.add(g);
const landM=new THREE.MeshStandardMaterial({color:0x0b1628,roughness:1,emissive:0x050c18}),coastM=new THREE.LineBasicMaterial({color:0x4cc9f0,transparent:true,opacity:.75});
G.coast.forEach(r=>{const sh=new THREE.Shape(r.map(p=>new THREE.Vector2(p[0],-p[1])));const m=new THREE.Mesh(new THREE.ShapeGeometry(sh),landM);m.rotation.x=-Math.PI/2;S.add(m);
 S.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(r.map(p=>new THREE.Vector3(p[0],.03,p[1]))),coastM));});
const ps=D.map(d=>d[3]).sort((a,b)=>a-b),q=f=>ps[Math.floor(f*(ps.length-1))],lo=q(.05),hi=q(.95);
const stops=[[0,0x1f7a8c],[.35,0x4cc9f0],[.7,0xb79cff],[1,0xffd166]].map(([t,c])=>[t,new THREE.Color(c)]);
const col=v=>{const t=Math.max(0,Math.min(1,(v-lo)/(hi-lo)));for(let i=1;i<stops.length;i++)if(t<=stops[i][0]){const a=stops[i-1],b=stops[i];return a[1].clone().lerp(b[1],(t-a[0])/(b[0]-a[0]));}return stops[3][1].clone();};
const geo=new THREE.BoxGeometry(.5,1,.5);geo.translate(0,.5,0);
const M=new THREE.InstancedMesh(geo,new THREE.MeshStandardMaterial({roughness:.45,metalness:.15,emissive:0x0a2a3a,emissiveIntensity:.5}),D.length);
const H=D.map(d=>.12+Math.sqrt(d[2])*.42),del=D.map(d=>Math.hypot(d[0]+7,d[1]-2)*.035),o=new THREE.Object3D();
D.forEach((d,i)=>M.setColorAt(i,col(d[3])));S.add(M);
const ring=new THREE.Mesh(new THREE.RingGeometry(.96,1,96),new THREE.MeshBasicMaterial({color:0x4cc9f0,transparent:true,side:THREE.DoubleSide}));ring.rotation.x=-Math.PI/2;S.add(ring);
const LM=[["MƏRKƏZ",40.375,49.845],["NƏRİMANOV",40.405,49.872],["YASAMAL",40.385,49.805],["ƏHMƏDLİ",40.385,49.955],["BİNƏQƏDİ",40.462,49.823],["SABUNÇU",40.443,49.948],["XIRDALAN",40.448,49.756],["MƏRDƏKAN",40.493,50.145],["XƏZƏR DƏNİZİ",40.30,50.05]];
const L=document.getElementById('labels'),lab=LM.map(([n,la,ln])=>{const e=document.createElement('div');e.className='lab';e.textContent=n;L.appendChild(e);
 return{e,p:new THREE.Vector3((ln-__LNG0__)*__KX__,1.6,-(la-__LAT0__)*__KZ__)};});
let az=1.25,el=.7,dist=50,drag=null,t0=performance.now(),auto=true;
cv.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY];auto=false;cv.setPointerCapture(e.pointerId);});
cv.addEventListener('pointermove',e=>{if(!drag)return;az-=(e.clientX-drag[0])*.006;el=Math.max(.25,Math.min(1.25,el+(e.clientY-drag[1])*.004));drag=[e.clientX,e.clientY];});
cv.addEventListener('pointerup',()=>{drag=null;setTimeout(()=>auto=true,2500);});
cv.addEventListener('wheel',e=>{e.preventDefault();dist=Math.max(18,Math.min(90,dist+e.deltaY*.02));},{passive:false});
const TX=innerWidth>700?-17:-4;const still=matchMedia('(prefers-reduced-motion: reduce)').matches;
function size(){const w=innerWidth,h=innerHeight;R.setSize(w,h,false);C.aspect=w/h;C.updateProjectionMatrix();}addEventListener('resize',size);size();
const v=new THREE.Vector3();
(function loop(now){const t=(now-t0)/1000;if(auto&&!still)az=1.25+Math.sin(t*.12)*.45;
 C.position.set(Math.cos(az)*Math.cos(el)*dist+TX,Math.sin(el)*dist,Math.sin(az)*Math.cos(el)*dist+2);C.lookAt(TX,0,2);
 D.forEach((d,i)=>{const k=still?1:Math.max(0,Math.min(1,(t-del[i])/1.1)),e=1-Math.pow(1-k,3);o.position.set(d[0],0,d[1]);o.scale.set(1,Math.max(.001,H[i]*e),1);o.updateMatrix();M.setMatrixAt(i,o.matrix);});
 M.instanceMatrix.needsUpdate=true;
 const r=(t*9)%40;ring.scale.set(r,r,1);ring.position.set(-6.8,.05,1.2);ring.material.opacity=.5*(1-r/40);
 lab.forEach(l=>{v.copy(l.p).project(C);l.e.style.left=((v.x+1)/2*innerWidth)+'px';l.e.style.top=((1-v.y)/2*innerHeight)+'px';l.e.style.opacity=(t>1.6&&v.z<1)?1:0;});
 R.render(S,C);requestAnimationFrame(loop);})(t0);}
</script></body></html>"""


@st.cache_data
def three_tag() -> str:
    """Yerli three.js (oflayn təqdimat üçün), yoxdursa CDN."""
    p = ROOT / "assets" / "three.min.js"
    if p.exists():
        return "<script>" + p.read_text(encoding="utf-8") + "</script>"
    return '<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>'


def city_hero(rows: int, height: int = 470):
    geo = geo_cells()
    p = sorted(c[3] for c in geo["cells"])
    lo, hi = p[int(.05 * (len(p) - 1))], p[int(.95 * (len(p) - 1))]
    doc = (HERO.replace("__FONTS__", FONTS).replace("__THREE__", three_tag()).replace("__DATA__", json.dumps(geo, separators=(",", ":"))).replace("__LNG0__", str(LNG0)).replace("__LAT0__", str(LAT0))
           .replace("__KX__", f"{KX:.3f}").replace("__KZ__", str(KZ))
           .replace("__ROWS__", f"{rows:,}".replace(",", " ")).replace("__LO__", f"{lo:,}".replace(",", " "))
           .replace("__HI__", f"{hi:,}".replace(",", " ")))
    components.html(doc, height=height)
