"""After an in-place redeploy the current display rules apply, not those of the previous version."""
import importlib
import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import display_reset
import project_modules

ROOT = Path(__file__).resolve().parents[1]
NOTICE = "Yapay veri: maddeler R2 puanlayıcısına tanımı gereği atanmıştır"
PROBE = f"""
import pandas as pd, streamlit as st
from ui.presentation import essential
st.info(essential({NOTICE!r}))
st.dataframe(pd.DataFrame({{"Birey": ["B1", "B2"], "Yetenek (θ)": [0.1, 0.2], "Model": ["2PL", "2PL"]}}))
"""


@pytest.fixture
def restore_modules():
    names = (*project_modules.ROOTS, "display_headings")
    saved = {n: m for n, m in sys.modules.items() if n.split(".")[0] in names}
    yield
    for name in [n for n in sys.modules if n.split(".")[0] in names]:
        del sys.modules[name]
    sys.modules.update(saved)
    display_reset.release()
    importlib.import_module("display_headings").install()
    importlib.import_module("ui.presentation").install()


def _run(tmp_path):
    entry = tmp_path / "entry.py"
    entry.write_text((ROOT / "app.py").read_text(encoding="utf-8") + PROBE, encoding="utf-8")
    at = AppTest.from_file(str(entry), default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    shown = [e.value for kind in ("caption", "info", "warning") for e in getattr(at, kind)]
    return NOTICE in shown, [list(d.value.columns) for d in at.dataframe if "Yetenek (θ)" in d.value.columns][-1]


def _redeploy(monkeypatch):
    """The previous version showed every column; its modules are then dropped, as after a pull on the host."""
    old = importlib.import_module("ui.presentation")
    monkeypatch.setattr(old, "clean_frame", lambda data, *args, **kwargs: data)  # undone: other tests share it
    for name in [n for n in sys.modules if n.split(".")[0] in (*project_modules.ROOTS, "display_headings")]:
        del sys.modules[name]


def test_redeploy_applies_current_rules(tmp_path, restore_modules, monkeypatch):
    monkeypatch.chdir(ROOT)
    assert _run(tmp_path) == (True, ["Birey", "Yetenek (θ)"])
    _redeploy(monkeypatch)
    with monkeypatch.context() as patch:  # the reported failure: old rules stay, essential notices disappear
        patch.setattr(display_reset, "release", lambda: [])
        assert _run(tmp_path) == (False, ["Birey", "Yetenek (θ)", "Model"])
    _redeploy(monkeypatch)
    assert _run(tmp_path) == (True, ["Birey", "Yetenek (θ)"])
    assert display_reset.release() == []  # nothing to do while the version is unchanged


def test_release_restores_streamlit_methods(restore_modules, monkeypatch):
    import streamlit as st
    from streamlit.delta_generator import DeltaGenerator
    importlib.import_module("ui.academic_word")._install()
    _redeploy(monkeypatch)
    names = display_reset.release()
    assert {"dataframe", "caption", "download_button", "selectbox", "spinner"} <= set(names)
    for name in names:
        assert getattr(DeltaGenerator, name).__module__.startswith("streamlit.")
        assert getattr(st, name).__func__ is getattr(DeltaGenerator, name)


def test_both_entry_pages_release_before_the_display_layers():
    for path in (ROOT / "app.py", ROOT / "pages" / "90_Kayip_Veri_Analizi_ve_Atama.py"):
        text = path.read_text(encoding="utf-8")
        assert text.index("purge_stale()") < text.index("_release_display()") < text.index("from display_headings")


def test_scored_data_keeps_its_analysis_script(monkeypatch):
    """The group column is added after scoring; the script of the unchanged result stays available on reruns."""
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    items = ["M1", "M2", "M3"]
    raw = pd.DataFrame({"id": list("abcd"), "M1": list("ABAB"), "M2": list("BBCA"), "M3": list("CCCD"), "grup": list("RRFF")})
    for key, value in dict(nav_page="3. Puanlama & Veri Hazırlama", raw_df=raw, item_cols=items, id_col="id",
                           group_col="grup", answer_key=dict(zip(items, "ABC"))).items():
        at.session_state[key] = value
    at.run()
    next(b for b in at.button if "Cevap Anahtarına Göre Puanla" in b.label).click().run()
    assert not at.exception, [e.value for e in at.exception]
    scored = at.session_state["scored_df"]
    assert scored[items].to_numpy().tolist() == [[1, 1, 1], [0, 1, 1], [1, 0, 1], [0, 0, 0]] and list(scored["grup"]) == list("RRFF")
    at.run()  # any later interaction, for example a download
    calls = at.session_state["_repro_pages"]["3. Puanlama & Veri Hazırlama"].calls
    assert "score_dichotomous" in [call["function"] for call in calls]
