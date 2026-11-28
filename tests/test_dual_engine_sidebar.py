"""Navigation contracts: one analysis infrastructure, no engine-choice groups."""
import ast
from pathlib import Path

def test_engine_nav_routes_and_expanders():
    text=Path("app.py").read_text(encoding="utf-8")
    ast.parse(text)
    # Primary navigation is the top ribbon (keyed native popovers), not sidebar expanders.
    assert 'with st.popover("🧮 KTK", key=_ribbon_key("🧮 KTK")' in text
    assert 'with st.popover("📐 MTK", key=_ribbon_key("📐 MTK")' in text
    assert 'with st.expander("🧮 KTK Analizleri"' not in text and 'with st.sidebar.radio' not in text
    assert 'with st.expander("🔬 Ayrıntılı MTK Model Raporları"' not in text
    for retired in ("EserPsychometrics Yerel KTK Motoru", "Bağımsız KTK Motoru", "Python mirt Kütüphanesi — MTK",
                    '"MTK: İkili Rapor"'):
        assert retired not in text
    assert 'args=("KTK: Çift Motor Rapor",)' in text
    assert 'selected_page.startswith("MTK: Python mirt ")' in text
    assert 'for m in ("GRM","PCM","GPCM","NRM")' in text
    assert 'for m in ("Rasch","1PL","2PL","3PL","4PL")' in text
    assert 'args=(f"MTK: Python mirt {m}",)' in text
    assert "binary_irt_quick_model" not in text
    assert "binary_irt_quick_go" not in text

def test_library_render_imports():
    from ui.irt_python_library_view import MODELS,render
    assert len(MODELS)==9
    assert callable(render)
