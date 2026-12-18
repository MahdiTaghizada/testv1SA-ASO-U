"""
Smoke test of app.py WITHOUT Streamlit: a recording fake `streamlit` module runs the whole script
(all 6 sections, both models, flat / house / manual coordinates, the interactive sliders) and fails on any
exception. It does not check how the page LOOKS - only that every code path runs and produces HTML.
"""
import os
import runpy
import sys
import types
import unittest

NEEDED = ("results/results.json", "models/app_bundle.joblib", "figures/figure_notes.json", "figures/dark")


class FakeSt:
    def __init__(self, overrides=None):
        self.overrides, self.calls, self.html = overrides or {}, [], []
        self.session_state = {}

    sidebar = property(lambda self: self)

    def __getattr__(self, name):                       # any other st.* call is recorded and ignored
        def f(*a, **k):
            self.calls.append(name)
            return self
        return f

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        return iter([self] * 4)

    def cache_resource(self, *a, **k):
        return a[0] if a and callable(a[0]) else (lambda fn: fn)

    cache_data = cache_resource

    def markdown(self, body="", *a, **k):
        self.calls.append("markdown")
        self.html.append(str(body))
        return self

    def columns(self, spec, **k):
        n = spec if isinstance(spec, int) else len(spec)
        return [self] * n

    def tabs(self, names):
        return [self] * len(names)

    def selectbox(self, label, options, index=0, **k):
        options = list(options)
        return self.overrides.get(label, options[index])

    def radio(self, label, options, **k):
        options = list(options)
        return self.overrides.get(label, options[0])

    def select_slider(self, label, options=(), value=None, **k):
        options = list(options)
        v = self.overrides.get(label, value if value is not None else options[0])
        return v

    def number_input(self, label, min_value=None, max_value=None, value=None, *a, **k):
        return self.overrides.get(label, value)

    def button(self, *a, **k):
        return True


def _run(overrides=None):
    for f in NEEDED:
        if not os.path.exists(f):
            raise unittest.SkipTest(f"{f} missing")
    fake = FakeSt(overrides)
    mod = types.ModuleType("streamlit")
    names = ("cache_resource", "cache_data", "columns", "tabs", "selectbox", "radio", "select_slider", "number_input", "button",
             "markdown", "sidebar", "session_state")
    mod.__dict__.update({n: getattr(fake, n) for n in names})
    mod.__getattr__ = lambda name: getattr(fake, name)
    old = sys.modules.get("streamlit")
    sys.modules["streamlit"] = mod
    try:
        runpy.run_path("app.py", run_name="__main__")
    finally:
        if old is None:
            sys.modules.pop("streamlit", None)
        else:
            sys.modules["streamlit"] = old
    return fake


def _sections():
    import re
    src = open("app.py", encoding="utf-8").read()
    block = src.split("SECTIONS = [")[1].split("]\n")[0]
    return re.findall(r'"([^"]+)"', block)


def test_every_section_renders_html():
    secs = _sections()
    assert len(secs) == 6
    for s in secs:
        f = _run({"Bölmələr": s})
        assert sum(len(h) for h in f.html) > 2000, f"section {s!r} rendered almost nothing"
        assert not any("tapılmadı" in h for h in f.html), f"missing figure in section {s!r}"


def test_prediction_section_flat_forest_and_tree():
    last = _sections()[-1]
    for model in ("forest", "tree"):
        f = _run({"Bölmələr": last, "Model": model})
        joined = "".join(f.html)
        assert "AZN" in joined and "Premium ehtimalı" in joined
        if model == "tree":
            assert "Ağac bu qərara necə gəldi" in joined and 'class="step' in joined
        assert "line_chart" in f.calls


def test_prediction_section_house_and_manual_coordinates():
    last = _sections()[-1]
    f = _run({"Bölmələr": last, "Əmlak növü": "house_villa", "Ərazi (metro / rayon / qəsəbə)": "— digər / koordinatları özüm yazıram —"})
    assert "Təxmini qiymət" in "".join(f.html)


def test_training_and_forest_sliders_use_saved_results():
    secs = _sections()
    f = _run({"Bölmələr": secs[1], "Bölgü meyarı": "entropy", "max_depth": "∞"})
    assert "Overfitting laboratoriyası" in "".join(f.html)
    f = _run({"Bölmələr": secs[3], "Ağacların sayı": 1})
    assert "Random Forest" in "".join(f.html)
