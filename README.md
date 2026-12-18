# Bakı əmlak qiymətləri: qərar ağacları

Bina.az satış elanları (57 619 təmizlənmiş elan) üzərində **qərar ağaclarının sıfırdan, yalnız NumPy ilə** yazılmış implementasiyası və praktiki tətbiqi, interaktiv tünd dizaynlı veb tətbiqlə.

- **A tapşırığı:** qiymətin proqnozu (reqressiya, `log(qiymət)`);
- **B tapşırığı:** elanın «premium» (təlim medianından bahalı) olub-olmaması (təsnifat).

**Fokus:** CART qərar ağacı (Gini / entropiya / MSE), cost-complexity budaması və Random Forest (OOB ilə). SVM (Pegasos) və Ridge yalnız müqayisə üçündür. scikit-learn modellərimizin içində istifadə olunmur, yalnız ağacın düzgünlüyünü yoxlamaq üçün baza kimi.

## Nəticələr (test çoxluğu)

| Model | B: F1 | B: ROC-AUC | A: R² (log) | A: RMSE (AZN) |
|---|---|---|---|---|
| Qərar ağacı | 0.923 | 0.964 | 0.859 | 133 878 |
| Budanmış ağac | 0.926 | 0.961 | 0.851 | 138 665 |
| **Random Forest (50 ağac)** | **0.942** | **0.987** | **0.909** | **119 171** |
| *müqayisə:* RBF-SVM | 0.891 | 0.964 | – | – |
| *müqayisə:* xətti SVM | 0.866 | 0.942 | – | – |
| *müqayisə:* Ridge | – | – | 0.755 | 149 168 |

Bizim ağac scikit-learn ağacı ilə eyni dəqiqliyi verir (F1 0.923 qarşı 0.922). Rəqəmlər `results/results.json`-dandır; tətbiq də yalnız oradan oxuyur.

## Tətbiq (frontend)

`streamlit run app.py` altı bölmə açır:

1. **Layihə və məlumat:** məqsəd, kəşfiyyat qrafikləri, məlumatın təmizlənməsi.
2. **Ağacın öyrədilməsi:** *overfitting laboratoriyası* (dərinlik sürgüsü: təlim və validasiya F1), dayanma qaydaları, **budama sürgüsü**, sınanıb qəbul edilməyən xüsusiyyətlər.
3. **Ağacın quruluşu:** ağac diaqramı, ağacdan çıxan **«ƏGƏR … → premium» qaydaları**, xüsusiyyət əhəmiyyəti.
4. **Random Forest:** ağac sayı sürgüsü (tək ağacla müqayisə), OOB, nəyi qazanıb nəyi itiririk.
5. **Müqayisə və xətalar:** cədvəllər, ROC, qarışıqlıq matrisləri, ən bahalı elanların niyə aşağı qiymətləndirilməsi, həddə yaxın xətalar, coğrafi təhlil.
6. **Canlı proqnoz:** qiymət, premium ehtimalı, **qərar yolu** (ağac hansı suallara necə cavab verdi), «sahə dəyişdikcə qiymət» əyrisi (ağac pilləli, forest hamar), test elanı ilə yoxlama.

Hər qrafik ayrıca göstərilir və altında nə demək istədiyi izah olunur. Qrafiklər tünd dizayna uyğun ayrıca çəkilir (`figures/dark/`).

## Quraşdırma və işə salma

Python 3.10+ lazımdır.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

Hazır nəticələr (`results/`, `figures/`, `models/app_bundle.joblib`) layihə ilə birlikdə gəlir, ona görə tətbiq məlumat faylı olmadan da açılır. Hər şeyi yenidən yaratmaq üçün `data/house_sale.csv` faylını qoyun (`data/README.md`) və:

```bash
python -m src.run_all          # bütün təcrübələr (~4 dəq tək nüvədə; --quick: sınaq)
python -m src.plots            # 35 qrafik, hər biri açıq və tünd temada (~1 dəq)
python -m src.build_app_model  # tətbiq modelləri (hesabatdakı nəticələrlə eyniliyini yoxlayır)
python -m tests.run_tests      # 37 test
```

## Quruluş

```
app.py                     Streamlit tətbiqi
final_project.ipynb        izahlı icmal (kodu src/-dən çağırır)
.streamlit/config.toml     tünd tema
src/
  decision_tree.py         CART: təsnifat/reqressiya, budama (ccp_alpha), max_features, qərar yolu
  bonuses.py               Random Forest (OOB, paralel), Ridge, K-Means, PCA
  svm.py                   Pegasos SVM (yalnız müqayisə)
  data_prep.py             yükləmə, təmizləmə, xüsusiyyətlər, bölgü, imputasiya
  evaluate.py              metriklər, ROC, bootstrap EA, çarpaz yoxlama
  run_all.py               bütün təcrübələr -> results/ (--resume dəstəyi)
  ablation.py              əlavə xüsusiyyətlər təcrübəsi (yalnız validasiya)
  plots.py                 hər qrafik ayrıca + avtomatik izah (Azərbaycanca)
  predict.py               proqnoz modulu (Streamlit-dən asılı deyil)
  build_app_model.py       tətbiq modelləri
  labels.py                Azərbaycanca adlar
tests/                     37 test (_reference_tree.py = sürətli ağacın müqayisə etdiyi sadə versiya)
results/  figures/  models/  data/
```

## Backend necə optimallaşdırılıb

- **Ağac:** hər xüsusiyyət **bir dəfə** sıralanır, uşaq düyünlər sıralamanı stabil bölgü ilə miras alır; bütün xüsusiyyətlər üçün bölgü axtarışı **vektorlaşdırılıb** və hər düyündə impurity/qiymət bir keçidlə hesablanır. Nəticə sadə istinad implementasiyası ilə **eynidir** (testlə yoxlanılır), vaxt tək nüvədə təxminən 1.3× azalıb.
- **Random Forest:** ağaclar müstəqildir, `n_jobs=-1` ilə çoxnüvəli paralel öyrədilir. Təsadüfilik əvvəlcədən çəkildiyi üçün nəticə `n_jobs`-dan asılı deyil (testlə yoxlanılır).
- **Pipeline:** SVM yalnız müqayisə səviyyəsinə endirildi (kiçik şəbəkə, çarpaz yoxlama yalnız ağaclar üçün): tam icra 8.3 dəqiqədən 3.6 dəqiqəyə düşdü.
- **Tətbiq modeli:** ağaclar yalnız massivlərə sıxılıb (`compact()`), 50 ağaclı forest ilə birlikdə 14 MB.

## Dizayn qərarları və məhdudiyyətlər

- **Sızma yoxdur:** təkrar elanlar silinir, qiymətdən törəyən sütunlar çıxarılır, median/premium həddi və imputasiya yalnız təlim hissəsindən öyrənilir. Hiperparametrlər validasiyada seçilir, test bir dəfə hesablanır. Seed = 42.
- **Mənfi nəticələr yazılır:** rayon/şəbəkə hədəf kodlaşdırması və nisbət xüsusiyyətləri fayda vermədi; budama reqressiyada testdə fayda vermədi.
- Elan qiyməti real satış qiyməti deyil. Ağac əsaslı modellər təlim diapazonundan kənara çıxa bilmir: ən bahalı elanlar sistematik aşağı qiymətləndirilir. «Premium» həddi medianda olduğu üçün xətaların təxminən yarısı həddə yaxın elanlardadır.
