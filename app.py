"""
Bakı əmlak bazarı · qərar ağacları (Streamlit tətbiqi)

    streamlit run app.py

Əsas fokus: qərar ağacı (böyütmə, tənzimləmə, budama, izah) və onun ansamblı Random Forest.
SVM və Ridge yalnız müqayisə üçündür. Modellər layihənin öz NumPy implementasiyasıdır (src/).
Hazırlıq (bir dəfə):  python -m src.run_all  →  python -m src.plots  →  python -m src.build_app_model
Bütün rəqəmlər results/ qovluğundan oxunur (tətbiqdə əl ilə yazılmış nəticə yoxdur).
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.labels import CATEGORY_AZ, FEATURE_AZ, model_az
from src.predict import BUNDLE_PATH, YESNO, Predictor
from ui_theme import CSS, brand, city_hero, status_bar
from tree_view import payload, tree_journey

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = ROOT / "figures"
DARK = FIG / "dark"

SECTIONS = ["01 · Layihə və məlumat", "02 · Ağacın öyrədilməsi", "03 · Ağacın quruluşu", "04 · Random Forest",
            "05 · Müqayisə və xətalar", "06 · Qərar yolu (interaktiv)", "07 · Canlı proqnoz"]



# ------------------------------------------------------------------ loading ----
@st.cache_resource(show_spinner="Modellər yüklənir…")
def load_predictor() -> Predictor:
    return Predictor.load(str(ROOT / BUNDLE_PATH))


@st.cache_data
def load_results() -> dict:
    return json.loads((RES / "results.json").read_text(encoding="utf-8"))


@st.cache_data
def load_notes() -> dict:
    return json.loads((FIG / "figure_notes.json").read_text(encoding="utf-8"))


@st.cache_data
def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(RES / f"{name}.csv")


@st.cache_data
def load_tree_json(name: str) -> dict:
    return json.loads((RES / name).read_text(encoding="utf-8"))


@st.cache_data
def img_b64(path: str) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode()


# --------------------------------------------------------------- html helpers ----
def azn(x: float) -> str:
    return f"{x:,.0f} AZN".replace(",", " ")


def num(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ")


def html(s: str):
    st.markdown(s, unsafe_allow_html=True)


def strong(text: str) -> str:
    return re.sub(r"<b>(.*?)</b>", r"<strong>\1</strong>", text)


def mcard(label: str, value: str, sub: str = "", hi: bool = False) -> str:
    return (f'<div class="metric-card{" hi" if hi else ""}"><div class="label">{label}</div>'
            f'<div class="value">{value}</div><div class="sub">{sub}</div></div>')


def card(inner: str, kind: str = "") -> str:
    return f'<div class="card {kind}">{inner}</div>'


def head(title: str, sub: str = ""):
    html(f'<div class="section-head"><h2>{title}</h2><p>{sub}</p></div>')


def cards_row(items):
    cols = st.columns(len(items))
    for col, it in zip(cols, items):
        col.markdown(mcard(*it[:3], hi=bool(it[3]) if len(it) > 3 else False), unsafe_allow_html=True)


def figure(fid: str, notes: dict, number: int | None = None) -> str:
    """One chart in its own box with its explanation underneath (dark-theme image, base64-embedded)."""
    path = DARK / f"{fid}.png"
    if not path.exists():
        return card(f"<p>{fid}.png tapılmadı. Əvvəlcə <code>python -m src.plots</code> işlədin.</p>", "warn")
    n = f"{number} · " if number else ""
    return (f'<div class="chart-box"><img src="data:image/png;base64,{img_b64(str(path))}"/></div>'
            f'<div class="chart-explain"><h3>{n}{notes[fid]["title"]}</h3><p>{strong(notes[fid]["note"])}</p></div>')


def show_figures(ids, notes, cols=1, start=1):
    if cols == 1:
        for i, fid in enumerate(ids):
            html(figure(fid, notes, start + i))
        return
    for r in range(0, len(ids), cols):
        cs = st.columns(cols)
        for c, (j, fid) in zip(cs, enumerate(ids[r:r + cols])):
            c.markdown(figure(fid, notes, start + r + j), unsafe_allow_html=True)


def rules_from_tree(tree: dict, names: dict) -> list:
    """Every root-to-leaf path of the stored top of the tree as a readable IF-rule."""
    out = []

    def cond(feat, thr, left):
        name = names.get(feat, feat)
        if abs(thr - 0.5) < 1e-9:
            return f"<b>{name}</b> = {'xeyr' if left else 'bəli'}"
        v = f"{thr:.4f}" if feat in ("lat", "lng") else f"{thr:.4g}"
        return f"<b>{name}</b> {'≤' if left else '>'} {v}"

    def rec(nd, path):
        if "left" not in nd:
            out.append((path, nd))
            return
        rec(nd["left"], path + [cond(nd["feature"], nd["threshold"], True)])
        rec(nd["right"], path + [cond(nd["feature"], nd["threshold"], False)])

    rec(tree, [])
    return out


# ============================================================== section 01 ====
def sec_overview(R, notes):
    d, B, A = R["data"], R["test_taskB"], R["test_taskA"]
    rf = [k for k in B if "random forest" in k][0]
    city_hero(d["rows"])
    cards_row([("Təmizlənmiş elan", num(d["rows"]), "100 775 xam sətirdən"), ("Xüsusiyyət", str(d["n_features"]), "sahə, məkan, bina, status"),
               ("Premium həddi", azn(d["tier_threshold_azn"]), "təlim medianı"),
               ("Ən yaxşı model", f"R² {A[rf]['r2_log']:.3f}", f"Random Forest · F1 {B[rf]['f1']:.3f}", True)])

    head("İki tapşırıq, bir model ailəsi", "Qərar ağacı həm təsnifat, həm də reqressiya üçün işləyir")
    a, b = st.columns([1.15, .85])
    a.markdown(card("<h3>Nə proqnozlaşdırılır?</h3>"
                    "<p><strong>A · Reqressiya:</strong> elanın qiyməti (log miqyasda). Yarpaq həmin qrupdakı elanların orta qiymətini verir.</p>"
                    f"<p><strong>B · Təsnifat:</strong> elan {azn(d['tier_threshold_azn'])}-dan bahadırmı (<em>premium</em>) yoxsa yox (<em>standart</em>)? "
                    "Yarpaq çoxluq sinfini verir.</p>"
                    "<p><strong>Əsas model:</strong> qərar ağacı. <strong>Genişlənmələr:</strong> budanmış ağac və Random Forest. "
                    "SVM və Ridge yalnız ağacların nə qədər yaxşı olduğunu göstərmək üçün müqayisəyə qoyulub.</p>"), unsafe_allow_html=True)
    b.markdown(card("<h3>Ağac necə düşünür?</h3>"
                    "<p>Hər düyündə <strong>bir sual</strong> verir: «sahə ≤ 90 m²?». Bütün (xüsusiyyət, hədd) cütləri arasından elanları ən yaxşı ayıranı seçir "
                    "(ən böyük natəmizlik azalması). Sonra hər alt qrupu eyni qaydada bölür. Dayanma qaydaları (dərinlik, yarpaq ölçüsü) və budama onun "
                    "həddindən artıq böyüməsinin qarşısını alır.</p>", "accent"), unsafe_allow_html=True)

    head("Məlumatın kəşfiyyatı", "Hər qrafik ayrıca göstərilir, altında nə demək istədiyi izah olunur")
    show_figures(["eda_price", "eda_log_price", "eda_area_price", "eda_location"], notes, cols=2)

    head("Məlumatın təmizlənməsi", "Sızmanın qarşısını almaq üçün təlimdə öyrənilən hər şey yalnız təlim hissəsindən hesablanır")
    labels = ["Xam sətirlər", "Eyni elanın təkrar skreypinqləri", "Qeyri-yaşayış obyektləri (torpaq, qaraj, ofis, kommersiya)",
              "Sahə 15–1000 m² xaricində", "Qiymət 5k–10M AZN xaricində", "Qiymət/m² 200–15k AZN xaricində",
              "Koordinatlar Azərbaycandan kənarda", "Yaxın təkrar elanlar"]
    log = pd.DataFrame({"Addım": labels, "Silinən": [None] + [c["before"] - c["after"] for c in R["cleaning_log"][1:]],
                        "Qalan": [c["after"] for c in R["cleaning_log"]]})
    c1, c2 = st.columns([1.3, .7])
    c1.dataframe(log, hide_index=True)
    c2.markdown(card("<h3>Sızma yoxdur</h3><ul><li>Qiymətdən törəyən sütunlar çıxarılıb.</li><li>Premium həddi və boş dəyərlərin medianı yalnız təlimdən hesablanır.</li>"
                     "<li>Hiperparametrlər validasiyada seçilir, test yalnız bir dəfə hesablanır.</li></ul>"), unsafe_allow_html=True)


# ============================================================== section 02 ====
def sec_training(R, notes):
    html('<div class="section-head"><h2>Ağacın öyrədilməsi</h2><p>Ağac nə qədər dərin olmalıdır? Dərinlik artdıqca nə baş verir?</p></div>')
    html(card("<h3>Overfitting laboratoriyası</h3><p>Dərinliyi dəyişin: <strong>təlim</strong> göstəricisi sonsuz yaxşılaşır, "
              "<strong>validasiya</strong> göstəricisi isə bir nöqtədən sonra dayanır. Aralarındakı boşluq ağacın əzbərlədiyini göstərir.</p>", "accent"))
    T = load_csv("tree_cls_depth_sweep")
    c1, c2 = st.columns([1, 2])
    crit = c1.radio("Bölgü meyarı", ["gini", "entropy"], horizontal=True)
    sub = T[T.criterion == crit].reset_index(drop=True)
    labels = [("∞" if m < 0 else str(int(m))) for m in sub.max_depth]
    pick = c2.select_slider("max_depth", options=labels, value=labels[min(7, len(labels) - 1)])
    r = sub.iloc[labels.index(pick)]
    gap = r.train_f1 - r.val_f1
    cards_row([("Yarpaq sayı", num(r.leaves), "ağacın ölçüsü"), ("Təlim F1", f"{r.train_f1:.3f}", ""),
               ("Validasiya F1", f"{r.val_f1:.3f}", "yeni elanlarda", True),
               ("Boşluq (overfitting)", f"{gap:.3f}", "nə qədər böyükdürsə, bir o qədər əzbərləyir")])
    best = sub.loc[sub.val_f1.idxmax()]
    html(card(f"<p>Ən yüksək validasiya F1 dərinlik <strong>{'∞' if best.max_depth < 0 else int(best.max_depth)}</strong> ətrafındadır ({best.val_f1:.3f}). "
              f"Ondan sonra ağac böyüsə də yeni elanlarda yaxşılaşmır, yalnız {num(sub.leaves.iloc[-1])} yarpağa qədər şişir.</p>"))
    show_figures(["tree_depth_cls", "tree_depth_reg"], notes, cols=2)

    head("Dayanma qaydaları", "Hər qayda ağacı fərqli şəkildə məhdudlaşdırır")
    S = load_csv("tree_stopping_rules").rename(columns={"setting": "Qayda", "depth": "Dərinlik", "leaves": "Yarpaq", "val_f1": "Val F1"})
    S["Qayda"] = S["Qayda"].replace({"none (full tree)": "yoxdur (tam ağac)"})
    st.dataframe(S, hide_index=True)
    show_figures(["tree_leaf_cls", "tree_leaf_reg", "tree_learning_curve"], notes, cols=2, start=3)

    head("Budama (cost-complexity)", "Tam ağac böyüdülür, sonra ən zəif budaqlar kəsilir")
    html(card("<p>Hər budağın «xeyri» onun gətirdiyi natəmizlik azalmasının yarpaq başına düşən payıdır. α-dan kiçik xeyri olan budaq yarpağa çevrilir. "
              "α böyüdükcə ağac kiçilir. α validasiya çoxluğunda seçilir.</p>"))
    P = load_csv("tree_cls_pruning_path")
    P = P[P.alpha > 0].reset_index(drop=True)
    alphas = [f"{a:.1e}" for a in P.alpha]
    chosen = R["pruning"]["cls_alpha"]
    default = int((P.alpha - chosen).abs().idxmin())
    pa = st.select_slider("α (budama gücü)", options=alphas, value=alphas[default])
    pr = P.iloc[alphas.index(pa)]
    cards_row([("Yarpaq sayı", num(pr.leaves), f"tam ağac: {num(R['pruning']['cls_leaves'][0])}"), ("Dərinlik", str(int(pr.depth)), ""),
               ("Validasiya F1", f"{pr.val_f1:.3f}", "", True), ("Seçilmiş α", f"{chosen:.1e}", "validasiya qaydası ilə")])
    show_figures(["tree_pruning_cls", "tree_pruning_reg"], notes, cols=2, start=6)
    B, A = R["test_taskB"], R["test_taskA"]
    html(card(f"<h3>Budama nə verdi?</h3><p>Təsnifatda ağac {num(R['pruning']['cls_leaves'][0])} yarpaqdan {R['pruning']['cls_leaves'][1]} yarpağa enir və dəqiqlik "
              f"eyni qalır (test F1 {B['Ours: pruned tree (CCP)']['f1']:.3f}). Reqressiyada isə testdə fayda vermədi (RMSE {A['Ours: pruned tree (CCP)']['rmse_log']:.3f} "
              f"qarşı {A['Ours: decision tree']['rmse_log']:.3f}): validasiyadakı kiçik üstünlük təsadüf idi. Budama ağacı <strong>sadələşdirir</strong>, dəqiqlik qazandırmır. "
              "Dispersiyanı əsl azaldan ansambldır (bölmə 04).</p>", "warn"))

    head("Əlavə xüsusiyyətlər kömək edirmi?", "Sınadıq, qəbul etmədik: yalnız validasiya çoxluğunda yoxlanılıb")
    F = load_csv("feature_ablation").rename(columns={"variant": "Variant", "n_features": "Xüsusiyyət", "val_rmse_log": "Val RMSE (log)",
                                                    "val_r2_log": "Val R² (log)", "val_f1": "Val F1"})
    st.dataframe(F.style.format({"Val RMSE (log)": "{:.4f}", "Val R² (log)": "{:.4f}", "Val F1": "{:.4f}"}), hide_index=True)
    html(card("<p>Nisbətlər və rayon/şəbəkə üzrə orta qiymət (hədəf kodlaşdırması, sızmasız) F1-i yaxşılaşdırmır. Ağac enlik və uzunluq üzrə bölgülərlə məkanı artıq "
              "tutur, ona görə əsas 25 xüsusiyyət saxlanılıb.</p>"))


# ============================================================== section 03 ====
def sec_structure(R, notes):
    html('<div class="section-head"><h2>Ağacın quruluşu</h2><p>Qərar ağacının əsas üstünlüyü: onu oxumaq olur</p></div>')
    show_figures(["tree_diagram_cls"], notes, start=1)

    head("Ağacdan çıxan qaydalar", "Budanmış ağacın ilk üç səviyyəsindəki hər yarpaq bir qaydadır")
    tree = load_tree_json("tree_top_cls.json")
    rules = rules_from_tree(tree, FEATURE_AZ)
    rules.sort(key=lambda t: t[1]["proba"][1], reverse=True)
    big = [r for r in rules if r[1]["n"] >= 500]
    c1, c2 = st.columns(2)
    for col, title, items, kind in [(c1, "Ən «premium» qaydalar", big[:4], "prem"), (c2, "Ən «standart» qaydalar", big[::-1][:4], "std")]:
        col.markdown(f"<h4>{title}</h4>", unsafe_allow_html=True)
        for path, nd in items:
            share = nd["proba"][1] if kind == "prem" else nd["proba"][0]
            col.markdown(f'<div class="rule {kind}"><div class="t">ƏGƏR {" VƏ ".join(path)}</div>'
                         f'<div class="r">→ {"premium" if kind == "prem" else "standart"} · {share * 100:.0f}% · {num(nd["n"])} təlim elanı</div></div>',
                         unsafe_allow_html=True)
    show_figures(["tree_diagram_reg"], notes, start=2)

    head("Hansı xüsusiyyətlər vacibdir?", "Xüsusiyyətin əhəmiyyəti = onun bölgülərinin ümumi natəmizlik azalmasındakı payı")
    show_figures(["importance_cls", "importance_reg"], notes, cols=2, start=3)


# ============================================================== section 04 ====
def sec_forest(R, notes):
    A, B, RF = R["test_taskA"], R["test_taskB"], R["random_forest"]
    rf = [k for k in B if "random forest" in k][0]
    html('<div class="section-head"><h2>Random Forest</h2><p>Çoxlu ağac, bir qərar: dispersiyanı azaldan ansambl</p></div>')
    a, b, c = st.columns(3)
    a.markdown(card("<h3>1 · Bootstrap</h3><p>Hər ağac təlim məlumatından <strong>təkrar seçmə</strong> ilə yaradılmış fərqli nümunədə öyrənir.</p>"), unsafe_allow_html=True)
    b.markdown(card("<h3>2 · Təsadüfi sual</h3><p>Hər düyündə yalnız <strong>təsadüfi xüsusiyyət alt çoxluğuna</strong> baxılır: ağaclar bir-birinə oxşamır.</p>"), unsafe_allow_html=True)
    c.markdown(card("<h3>3 · Orta</h3><p>Reqressiyada proqnozların <strong>ortası</strong>, təsnifatda sinif ehtimallarının ortası. Səhvlər bir-birini ləğv edir.</p>"), unsafe_allow_html=True)

    head("Ağac sayı və dəqiqlik", "Sürgü ilə forest-in ağac sayını dəyişin")
    ns = RF["n_trees"]
    n = st.select_slider("Ağacların sayı", options=ns, value=ns[-1])
    i = ns.index(n)
    t_f1, t_rm = B["Ours: decision tree"]["f1"], A["Ours: decision tree"]["rmse_log"]
    cards_row([("Test F1 (B)", f"{RF['test_f1'][i]:.3f}", f"tək ağac: {t_f1:.3f}", True), ("ROC-AUC (B)", f"{RF['test_auc'][i]:.3f}", ""),
               ("Test RMSE log (A)", f"{RF['test_rmse_log'][i]:.3f}", f"tək ağac: {t_rm:.3f}", True),
               ("OOB RMSE log (son)", f"{RF['oob_rmse_log']:.3f}", "test məlumatına toxunmadan")])
    first_better = next((x for x in ns if RF["test_rmse_log"][ns.index(x)] < t_rm), ns[-1])
    html(card(f"<p>Cəmi <strong>{first_better} ağac</strong> artıq tək ağacdan yaxşı reqressiya verir. "
              "Ağac sayı artdıqca qazanc azalır (ilk 10–20 ağac əsas faydanı verir). OOB qiymətləndirməsi hər sətri onu görməyən ağaclarla proqnozlaşdırır və "
              "test nəticəsini təsdiqləyir.</p>"))
    show_figures(["rf_curve_reg", "rf_curve_cls"], notes, cols=2)
    show_figures(["pred_vs_actual", "pred_vs_actual_rf"], notes, cols=2, start=3)

    head("Nəyi qazanırıq, nəyi itiririk?")
    t_s = B["Ours: decision tree"]["fit_s"]
    errs_t = R["confusion"]["tree_cls"][0][1] + R["confusion"]["tree_cls"][1][0]
    errs_f = R["confusion"]["rf"][0][1] + R["confusion"]["rf"][1][0]
    c1, c2, c3 = st.columns(3)
    c1.markdown(card(f"<h3>Dəqiqlik ↑</h3><p>Qiymət RMSE-si {100 * (1 - A[rf]['rmse_azn'] / A['Ours: decision tree']['rmse_azn']):.0f}% aşağı, "
                     f"yanlış təsnif edilən elanlar {num(errs_t)}-dən {num(errs_f)}-ə.</p>"), unsafe_allow_html=True)
    c2.markdown(card("<h3>İzah ↓</h3><p>Tək ağacın qərar yolunu oxumaq olur. 50 ağacın orta səsini isə qaydalarla izah etmək çətindir.</p>", "warn"), unsafe_allow_html=True)
    c3.markdown(card(f"<h3>Vaxt ↑</h3><p>Təlim təxminən ağac sayı qədər bahadır (tək ağac {t_s:.1f} s, forest {B[rf]['fit_s']:.0f} s); "
                     "ağaclar müstəqil olduğu üçün çoxnüvəli kompüterdə paralel öyrədilir.</p>", "warn"), unsafe_allow_html=True)
    html(card("<p>Ortaq məhdudiyyət: hər iki model təlimdə görmədiyi qiymət səviyyəsinə çıxa bilmir, ona görə ən bahalı elanlar hələ də aşağı qiymətləndirilir (bölmə 05).</p>"))


# ============================================================== section 05 ====
def sec_compare(R, notes):
    B, A = R["test_taskB"], R["test_taskA"]
    html('<div class="section-head"><h2>Müqayisə və xətalar</h2><p>Ağaclar başqa modellərə qarşı və modellərin səhv etdiyi yerlər</p></div>')
    html(card("<p>SVM və Ridge burada <strong>yalnız ölçü çubuğu</strong> rolundadır: qiymət əlaqəsi sahə və məkanın qeyri-xətti qarşılıqlı təsirindən asılı olduğu üçün "
              "xətti sərhəd ağaclardan xeyli zəif çıxır.</p>", "accent"))
    keep = lambda k: not k.startswith("Baseline")
    tb = pd.DataFrame([{"Model": model_az(k), "F1": v["f1"], "Dəqiqlik": v["accuracy"], "ROC-AUC": v["roc_auc"], "Təlim (s)": v["fit_s"]}
                       for k, v in B.items() if keep(k)])
    ta = pd.DataFrame([{"Model": model_az(k), "R² (log)": v["r2_log"], "RMSE (AZN)": v["rmse_azn"], "MAE (AZN)": v["mae_azn"]}
                       for k, v in A.items() if keep(k)])
    c1, c2 = st.columns(2)
    c1.markdown("**B · premium / standart**")
    c1.dataframe(tb.style.format({"F1": "{:.3f}", "Dəqiqlik": "{:.3f}", "ROC-AUC": "{:.3f}", "Təlim (s)": "{:.2f}"}), hide_index=True)
    c2.markdown("**A · qiymət**")
    c2.dataframe(ta.style.format({"R² (log)": "{:.3f}", "RMSE (AZN)": "{:,.0f}", "MAE (AZN)": "{:,.0f}"}), hide_index=True)
    show_figures(["model_cmp_cls", "model_cmp_reg"], notes, cols=2)
    show_figures(["roc"], notes, start=3)
    show_figures(["confusion_tree", "confusion_pruned", "confusion_rf"], notes, cols=3, start=4)

    head("Model harada səhv edir?", "Ağac əsaslı modellərin ortaq zəifliyi və etiketin təbiəti")
    show_figures(["bias_decile", "error_threshold", "error_category", "error_district"], notes, cols=2, start=7)
    show_figures(["geo_map", "geo_errors"], notes, cols=2, start=11)
    show_figures(["fit_time"], notes, start=13)


# ============================================================== section 06 ====
def run_prediction(P: Predictor, inputs: dict, model: str):
    frame = P.frame(**inputs)
    pr = P.predict(frame, model)
    return {"pr": pr, "inputs": inputs, "model": model, "journey": payload(P, frame, model, mode="mini")}


def render_prediction(res: dict, R: dict, thr: float):
    pr = res["pr"]
    for w in pr.warnings:
        html(card(f"<p>⚠ {w}</p>", "warn"))
    rng = (f'<div class="range">Ağacların 80% aralığı: {azn(pr.low)} – {azn(pr.high)}</div>' if pr.low is not None
           else f'<div class="range">Tipik xəta ≈ ±{100 * R["errors_A"]["median_ape_overall"]:.0f}% (test medianı)</div>')
    badge = '<span class="badge prem">Premium</span>' if pr.tier else '<span class="badge std">Standart</span>'
    html(f'<div class="result"><div style="display:flex;flex-wrap:wrap;gap:40px;align-items:flex-end">'
         f'<div><div class="lab">Təxmini qiymət · {"Random Forest" if pr.model == "forest" else "Qərar ağacı"}</div><div class="big">{azn(pr.price)}</div>{rng}</div>'
         f'<div style="min-width:260px;flex:1"><div class="lab">Premium ehtimalı</div><div style="display:flex;align-items:center;gap:14px;margin-top:6px">{badge}'
         f'<b style="font-size:1.4rem">{100 * pr.p_premium:.0f}%</b></div><div class="bar"><div style="width:{max(2, 100 * pr.p_premium):.0f}%"></div></div>'
         f'<div class="range">Hədd: {azn(thr)} (təlim medianı)</div></div></div></div>')
    if (pr.price > thr) != bool(pr.tier):
        html(card(f"<p><strong>Qeyd:</strong> qiymət modeli ({azn(pr.price)}) və sinif modeli bir-birinə zidd çıxdı. Bunlar iki ayrı ağacdır; elanın qiyməti "
                  f"həddə ({azn(thr)}) yaxın olduqda belə hal normaldır (xətaların təxminən yarısı məhz həddin ±10%-i daxilindədir).</p>", "warn"))
    head("Ağac bu proqnoza necə gəldi?", "Kökdən yarpağa: hər düyündə bölünmə və elanınızın getdiyi şaxə")
    tree_journey(res["journey"])
    html(card("<p>Hər bölünmənin n ölçülü məkanda və 2D kəsikdə necə göründüyünə <strong>06 · Qərar yolu</strong> bölməsində baxın: "
              "orada bu elan addım-addım açılır.</p>", "accent"))


def listing_inputs(s: dict) -> dict:
    return dict(area_m2=s["area_m2"], rooms=s["rooms"], floor=s["floor"], total_floors=s["total_floors"],
                land_sot=s["land_sot"] if s["land_sot"] == s["land_sot"] else 0.0, lat=s["lat"], lng=s["lng"],
                category=s["category"], district=s["location"], repaired=s["repaired"], has_mortgage=s["has_mortgage"],
                has_bill_of_sale=s["has_bill_of_sale"], is_owner=s["is_owner"])


def sec_journey(P: Predictor, R):
    head("Qərar yolu: ağacın içində səyahət", "Bir elanın kökdən yarpağa yolu, hər bölünmə n ölçülü məkanda və 2D kəsikdə")
    html(card("<p>Solda ağacın budaqları, sağda isə <strong>indiki bölünmə</strong>: sarı ox həmin sualın xüsusiyyətidir, sarı xətt həddir, "
              "rəngli zolaq ağacın elanı saxladığı bölgədir. Addımları ‹ › düymələri və ya zolaqla gəzin.</p>", "accent"))
    has_live = st.session_state.get("pred") is not None
    c1, c2, c3 = st.columns([1.4, 1, 0.8])
    src = c1.radio("Elan", ["Canlı proqnozdakı elan", "Test hissəsindən real elan"], index=0 if has_live else 1, horizontal=True)
    model = c2.radio("Model", ["Qərar ağacı", "Random Forest"], horizontal=True)
    real = None
    if src.startswith("Canlı") and has_live:
        inputs = st.session_state["pred"]["inputs"]
    else:
        if src.startswith("Canlı"):
            html('<p style="color:#8aa0c0;font-size:.85rem">Canlı proqnoz hələ açılmayıb, ona görə test hissəsindən real elan göstərilir.</p>')
        if c3.button("Başqa elan") or "jrn" not in st.session_state:
            st.session_state["jrn"] = int(np.random.default_rng().integers(0, 10_000))
        real = P.sample_listing(st.session_state["jrn"])
        inputs = listing_inputs(real)
    frame = P.frame(**inputs)
    m = "forest" if model == "Random Forest" else "tree"
    pr = P.predict(frame, m)
    items = [("Proqnoz", azn(pr.price), "Random Forest" if m == "forest" else "Qərar ağacı", True),
             ("Premium ehtimalı", f"{100 * pr.p_premium:.0f}%", "premium" if pr.tier else "standart"),
             ("Sahə", f"{inputs['area_m2']:.0f} m²", CATEGORY_AZ.get(inputs["category"], ""))]
    if real is not None:
        items.append(("Real qiymət", azn(real["price"]), f"{100 * (pr.price - real['price']) / real['price']:+.0f}% fərq"))
    cards_row(items)
    tree_journey(payload(P, frame, m))
    head("Sahə dəyişdikcə qiymət", "Eyni elan, yalnız sahə dəyişir")
    a = float(inputs["area_m2"])
    st.line_chart(P.curve(inputs, "area_m2", np.round(np.linspace(max(20.0, a * 0.4), a * 2.2, 30), 1)).set_index("area_m2"))
    st.caption("Qərar ağacı pilləli proqnoz verir (hər yarpaq sabit qiymətdir), Random Forest isə daha hamar.")


def sec_predict(P: Predictor, R, notes):
    html('<div class="section-head"><h2>Canlı proqnoz</h2><p>Elanın xüsusiyyətlərini daxil edin: model qiyməti və premium/standart sinfini proqnozlaşdırır</p></div>')
    thr = P.threshold
    left, right = st.columns([3, 1.25])
    with left:
        c1, c2 = st.columns(2)
        category = c1.selectbox("Əmlak növü", list(CATEGORY_AZ), format_func=lambda k: CATEGORY_AZ[k])
        names = ["— digər / koordinatları özüm yazıram —"] + P.district_names()
        district = c2.selectbox("Ərazi (metro / rayon / qəsəbə)", names)
        auto = P.district_coords(district) if district != names[0] else None
        key = district if auto else "manual"
        c3, c4 = st.columns(2)
        lat = c3.number_input("Enlik", 40.0, 41.0, float(auto[0]) if auto else 40.3953, 0.001, format="%.4f", key=f"lat_{key}")
        lng = c4.number_input("Uzunluq", 49.0, 51.0, float(auto[1]) if auto else 49.8822, 0.001, format="%.4f", key=f"lng_{key}")
        c5, c6, c7 = st.columns(3)
        area = c5.number_input("Sahə (m²)", 10.0, 1500.0, 75.0, 1.0)
        rooms = c6.number_input("Otaq sayı", 1, 10, 3, 1)
        house = category == "house_villa"
        land = c7.number_input("Torpaq sahəsi (sot)", 0.0, 500.0, 4.0 if house else 0.0, 0.5, disabled=not house)
        c8, c9 = st.columns(2)
        floor = c8.number_input("Mərtəbə", 1, 60, 5, 1, disabled=house)
        total = c9.number_input("Binanın mərtəbə sayı", 1, 60, 9, 1, disabled=house)
        c10, c11, c12, c13 = st.columns(4)
        rep = c10.selectbox("Təmirli", list(YESNO), index=0)
        mort = c11.selectbox("İpoteka", list(YESNO), index=1)
        bill = c12.selectbox("Çıxarış", list(YESNO), index=0)
        owner = c13.selectbox("Mülkiyyətçi", list(YESNO), index=1)
    with right:
        model = st.radio("Model", ["tree", "forest"], format_func=lambda m: "Qərar ağacı · izah olunan" if m == "tree" else "Random Forest · daha dəqiq")
        A, B = R["test_taskA"], R["test_taskB"]
        rf = [k for k in A if "forest" in k][0]
        k_ = rf if model == "forest" else "Ours: decision tree"
        html(mcard("Test nəticəsi", f"R² {A[k_]['r2_log']:.3f}", f"F1 {B[k_]['f1']:.3f}"))
        html('<p style="color:#8aa0c0;font-size:.82rem">Hər dəyişiklik dərhal yenidən hesablanır və ağacın yolu yenidən çəkilir.</p>')

    inputs = dict(area_m2=area, rooms=rooms, floor=floor, total_floors=total, land_sot=land, lat=lat, lng=lng, category=category,
                  district="" if district == names[0] else district, repaired=YESNO[rep], has_mortgage=YESNO[mort],
                  has_bill_of_sale=YESNO[bill], is_owner=YESNO[owner])
    st.session_state["pred"] = run_prediction(P, inputs, model)
    if st.session_state.get("pred"):
        render_prediction(st.session_state["pred"], R, thr)

    head("Real elanla yoxla", "Test hissəsindən (modelin təlimdə görmədiyi) təsadüfi real elan")
    if st.button("Təsadüfi real elan götür"):
        st.session_state["real"] = int(np.random.default_rng().integers(0, 10_000))
    if st.session_state.get("real") is not None:
        s = P.sample_listing(st.session_state["real"])
        frame = P.frame(**listing_inputs(s))
        a, b = P.predict(frame, "tree"), P.predict(frame, "forest")
        rooms_txt = "" if s["rooms"] != s["rooms"] else f" · {s['rooms']:.0f} otaq"
        html(f'<div class="pills" style="margin:6px 0 12px"><span class="pill">{CATEGORY_AZ[s["category"]]}</span><span class="pill blue">{s["location"]}</span>'
             f'<span class="pill gray">{s["area_m2"]:.0f} m²{rooms_txt}</span></div>')
        err = lambda p: f"{100 * (p - s['price']) / s['price']:+.0f}% real qiymətdən"
        cards_row([("Real qiymət", azn(s["price"]), "premium" if s["price"] > thr else "standart", True),
                   ("Qərar ağacı", azn(a.price), err(a.price)), ("Random Forest", azn(b.price), err(b.price))])


# ------------------------------------------------------------------------ main ----
def main():
    st.set_page_config(page_title="Bakı əmlak · qərar ağacları", page_icon="🌳", layout="wide", initial_sidebar_state="expanded")
    html(CSS)
    missing = [p for p in (RES / "results.json", FIG / "figure_notes.json", DARK, ROOT / BUNDLE_PATH) if not Path(p).exists()]
    if missing:
        html(card("<h3>Hazırlıq lazımdır</h3><p>Əvvəlcə işlədin: <code>python -m src.run_all</code> → <code>python -m src.plots</code> → "
                  "<code>python -m src.build_app_model</code></p>", "warn"))
        return
    R, notes, P = load_results(), load_notes(), load_predictor()
    B, A = R["test_taskB"], R["test_taskA"]
    rf = [k for k in B if "random forest" in k][0]
    with st.sidebar:
        html(brand())
        section = st.radio("Bölmələr", SECTIONS, label_visibility="collapsed")
        k = lambda l, v: f'<div><small>{l}</small><b>{v}</b></div>'
        html('<div class="sb-k">' + k("Ağac F1", f'{B["Ours: decision tree"]["f1"]:.3f}') + k("Forest F1", f"{B[rf]['f1']:.3f}")
             + k("Ağac R²", f'{A["Ours: decision tree"]["r2_log"]:.3f}') + k("Forest R²", f"{A[rf]['r2_log']:.3f}")
             + '</div><p style="color:#8aa0c0;font-size:.72rem;margin-top:14px">Test çoxluğu · hiperparametrlər validasiyada seçilib.</p>')
    html(status_bar(R["data"]["rows"], B[rf]["f1"], A[rf]["r2_log"]))

    if section == SECTIONS[0]:
        sec_overview(R, notes)
    elif section == SECTIONS[1]:
        sec_training(R, notes)
    elif section == SECTIONS[2]:
        sec_structure(R, notes)
    elif section == SECTIONS[3]:
        sec_forest(R, notes)
    elif section == SECTIONS[4]:
        sec_compare(R, notes)
    elif section == SECTIONS[5]:
        sec_journey(P, R)
    else:
        sec_predict(P, R, notes)


main()
