# Orijinal variantdan nə dəyişdi

**Düzəldilən səhvlər**
- *Random Forest səhv idi:* xüsusiyyət alt çoxluğu hər ağac üçün bir dəfə seçilirdi, nəticədə forest tək ağacdan pis idi (F1 0.860 qarşı 0.923). İndi hər düyündə seçilir: F1 0.942, R² 0.909.
- *`app.py` işləmirdi:* canlı proqnoz modelin gözlədiyi xüsusiyyətləri vermirdi, log-qiyməti AZN kimi göstərirdi, mövcud olmayan açarlara müraciət edirdi, 877 yarpaqlı ağacı `plot_tree` ilə çəkirdi, nəticələr əl ilə yazılmışdı, UI modelləri layihənin modelləri deyil, scikit-learn modelləri idi.
- *Notebook* `src/`-in köhnə surətini saxlayırdı; indi `src/`-dən çağırır.

**Yeni**
- Frontend yenidən quruldu (orijinal tünd dizayn saxlanıldı və genişləndirildi): interaktiv öyrənmə və budama sürgüləri, ağac qaydaları, qərar yolu, ağac/forest əyrisi. Hər qrafik ayrıca və izahlı.
- Budama (`ccp_alpha`), `max_features`, `decision_path`, paralel forest, OOB.
- Backend sürətləndirmə (bax README), 37 test.

**Silinən**
- `.venv`, `tectonic.exe`, `__pycache__`, LaTeX aralıq faylları, köhnə model faylları, dublikat qrafiklər.
- Hesabat (`report/`), prezentasiya, `contribution_report.md` və izah sənədləri: tətbiq bu məzmunu özündə daşıdığı üçün çıxarıldı.
- SVM-in ətraflı tədqiqatı (λ/γ cədvəlləri, addım cədvəlləri, SVM qrafikləri): SVM yalnız müqayisə üçün qaldı.

**Dürüst qeyd:** Streamlit sandbox-da quraşdırıla bilmədi; tətbiq saxta `streamlit` modulu ilə bütün bölmələrdə icra olunub və yaranan HTML statik olaraq render edilib, lakin canlı səhifəni öz maşınınızda açıb yoxlayın.
