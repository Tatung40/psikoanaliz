"""
PsikoAnaliz — Klasik Test Kuramı Analiz Platformu
Web Tabanlı Psikometrik Analiz, Çeldirici İnceleme ve Raporlama Sistemi
Geliştirici: Doç. Dr. Mehmet Taha Eser
Lisans: MIT (Açık Kaynak, 0 TL Bütçe)
"""

import io
import os

from project_modules import purge_stale, record_loaded
purge_stale()  # before any project import: no stale modules after an in-place redeploy
from display_reset import release as _release_display
_release_display()  # no display rules of the previous version either
from display_headings import install as _install_plain_headings
_install_plain_headings()  # before the ui package: affects displayed headings only
from r_runtime import ensure as _ensure_r_packages
_ensure_r_packages()  # pinned R packages provided by the server itself; never started or chosen by a visitor

import numpy as np
import pandas as pd
import streamlit as st

from core.reproducible import displayed as record_displayed, finish as finish_code_capture, public_call as record_public_call
from ui.reproducible_capture import begin as begin_code_capture, instrument as instrument_code_capture
from ui.academic_word import begin as begin_academic_screen, finish as finish_academic_screen
from ui.reproducible_view import render as render_reproducible_code
from ui.example_datasets_view import render as render_examples, own_file_changed, key_changed, discard_results
from core.answer_keys import validate_key, read_key

# Core Modülleri
from core.data_processing import (
    load_dataset,
    inspect_dataset,
    handle_missing_data,
    check_duplicate_participants
)
from core.scoring import (
    score_dichotomous,
    reverse_score_items,
    calculate_total_scores
)
from core.test_statistics import (
    compute_test_summary,
    compute_standard_scores,
    compute_frequency_distribution
)
from core.item_analysis import compute_item_statistics
from core.distractor_analysis import (
    analyze_distractors_for_item,
    compute_all_items_distractors
)
from core.reliability import compute_reliability_indices
from core.group_analysis import (
    compare_test_scores_by_group,
    compute_group_item_fairness
)
from core.validation import validate_analysis_inputs

# UI ve Raporlama Modülleri
from ui.components import (
    inject_custom_css,
    render_metric_card,
    render_apa_table_header,
    render_apa_table_footer
)
from ui.charts import (
    plot_score_histogram,
    plot_score_boxplot,
    plot_qq_normality,
    plot_item_difficulty_bar,
    plot_item_discrimination_bar,
    plot_difficulty_discrimination_scatter,
    plot_alpha_if_deleted,
    plot_distractor_bar,
    plot_upper_lower_options_comparison,
    plot_correlation_heatmap,
    plot_group_density_comparison,
    plot_missing_data_overview
)
from reports.excel_export import create_excel_report
from reports.word_export import create_word_report
from core.descriptives import describe_items, describe_total
from ui.rasch_view import (MNSQ_OPTIONS, METHOD_NOTE, screen_items, rasch_settings, run_rasch,
                           fingerprint as rasch_fingerprint, summary_rows as rasch_summary,
                           misfit_persons, wright_map, DIF_NOTE, Q3_NOTE, group_candidates,
                           dif_figure, q3_heatmap, raw_score_figure, run_global_fit, m2_rows, run_q3,
                           run_dif, dif_summary_rows)


# =============================================================================
# SAYFA VE DURUM YAPILANDIRMASI
# =============================================================================
st.set_page_config(
    page_title="PsikoAnaliz — Psikometrik Analiz Platformu",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="auto"
)
from ui import design as _design
from ui.i18n import install as _install_i18n
_install_i18n()  # innermost presentation-only TR/EN layer (before presentation and academic capture)
from ui.presentation import install as _install_presentation, essential as _essential
_install_presentation()  # clean user-facing screens; technical notes: docs/UI_TECHNICAL_NOTES.md
from ui.i18n import render_language_selector
_topbar = st.container(key="ep_topbar", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center")
_menu_slot = _topbar.container(key="ep_menu", width="content")
_crumb_slot = _topbar.container(key="ep_crumb", width="content")
_tools = _topbar.container(horizontal=True, vertical_alignment="center", width="content")
with _tools:
    _ui_locale = render_language_selector(st)


def download_table_pair(frame, basename, label, key):
    """Present consistent CSV and Excel exports for a tabular result."""
    table = pd.DataFrame(frame)
    left, right = st.columns(2)
    with left:
        st.download_button(
            f"⬇️ {label} — CSV",
            data=table.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{basename}.csv", mime="text/csv",
            key=f"{key}_csv", use_container_width=True)
    with right:
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            table.to_excel(writer, index=False, sheet_name="Sonuclar")
        st.download_button(
            f"⬇️ {label} — Excel (.xlsx)",
            data=buffer.getvalue(),
            file_name=f"{basename}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"{key}_xlsx", use_container_width=True)


inject_custom_css()

PRIVACY_DISCLOSURE = (
    "Yüklediğiniz veriler etkin oturumda analiz için işlenir. Uygulama kalıcı bir kullanıcı veri arşivi tutmayı amaçlamaz. "
    "Verilerinizi oturumdan temizlemek için Oturum Verilerini Temizle düğmesini kullanın. "
    "Barındırma sağlayıcısının teknik kayıtları, tarayıcı önbelleği ve geçici sunucu kopyaları "
    "bu işlemle garanti olarak silinemez. Kimlik belirleyici bilgileri yüklemeden önce anonimleştirin." 
)

def clear_active_analysis_session():
    next_nonce = int(st.session_state.get('privacy_upload_nonce', 0)) + 1
    for name in list(st.session_state.keys()):
        if name not in ('nav_page', 'privacy_upload_nonce', '_presentation_locale'):
            del st.session_state[name]
    st.session_state['privacy_upload_nonce'] = next_nonce

# Session State Başlatma
if "raw_df" not in st.session_state:
    st.session_state.raw_df = None
if "scored_df" not in st.session_state:
    st.session_state.scored_df = None
if "item_cols" not in st.session_state:
    st.session_state.item_cols = []
if "id_col" not in st.session_state:
    st.session_state.id_col = None
if "group_col" not in st.session_state:
    st.session_state.group_col = None
if "answer_key" not in st.session_state:
    st.session_state.answer_key = {}
if "is_dichotomous" not in st.session_state:
    st.session_state.is_dichotomous = True
if "test_summary" not in st.session_state:
    st.session_state.test_summary = {}
if "item_summary" not in st.session_state:
    st.session_state.item_summary = None
if "reliability_data" not in st.session_state:
    st.session_state.reliability_data = {}
if "distractor_data" not in st.session_state:
    st.session_state.distractor_data = {}


# =============================================================================
# ANA MENÜ (SIDEBAR; PHONES: MENU BUTTON)
# =============================================================================
# Kategori bazlı gezinme: seçili sayfa oturum boyunca korunur.
if "nav_page" not in st.session_state:
    # A new server session (reconnect, idle timeout or app restart) restores the page
    # from the URL instead of silently jumping to the home page. Data are never stored there.
    _restored_page = st.query_params.get("sayfa")
    st.session_state.nav_page = _restored_page or "1. Ana Sayfa"
    st.session_state["_session_restored"] = bool(_restored_page and _restored_page != "1. Ana Sayfa")

RIBBON_MENUS = ("Ana Sayfa", "Veri Yönetimi", "Klasik Test Kuramı", "Madde Tepki Kuramı", "Değişen Madde Fonksiyonu Analizleri", "Çok Boyutlu Madde Tepki Kuramı", "Test Eşitleme", "Genellenebilirlik Kuramı", "Puanlayıcı Güvenirliği", "Raporlar ve Dışa Aktarma", "Kullanım Kılavuzu", "Menü", "Oturum")
NAV_ICONS = dict(zip(RIBBON_MENUS, ("home", "database", "functions", "show_chart", "balance", "hub", "swap_horiz", "account_tree",
                                    "groups", "description", "menu_book", "menu", "lock")))


def _ribbon_key(label):
    # The generation changes on every navigation, so each menu is a fresh widget that renders closed.
    return f"ribbon_menu_{RIBBON_MENUS.index(label)}_{st.session_state.get('_ribbon_generation', 0)}"


def navigate_to(page):
    st.session_state.nav_page = page
    # A new generation renders the phone menu closed, so it never covers the analysis workspace
    # (native keyed widgets; no DOM manipulation).
    st.session_state["_ribbon_generation"] = st.session_state.get("_ribbon_generation", 0) + 1

# Researcher-oriented navigation: each entry is one analysis family; related screens share a family
# selector at the top of the page (existing routes and views are reused unchanged).
NAV_GROUPS = {
    "Ana Sayfa": [("Ana Sayfa", [("Ana Sayfa", "1. Ana Sayfa")])],
    "Veri Yönetimi": [("Veri Yükleme", [("Veri Yükleme", "2. Veri Yükleme")]),
               ("Veri Hazırlama ve Betimleme", [("Puanlama ve Kayıp Veri", "3. Puanlama & Veri Hazırlama"),
                                                ("Betimsel İstatistikler", "3B. Betimsel İstatistikler")]),
               ("Boyutluluk ve Model Varsayımları", [("Boyutluluk ve Faktör Analizi", "Boyutluluk ve Faktör Analizi"),
                                                    ("Yerel Bağımsızlık ve Madde Uyumu", "Yerel Bağımsızlık ve Madde Uyumu"),
                                                    ("MTK Varsayım Denetimi", "MTK: Varsayım Denetimi")])],
    "Klasik Test Kuramı": [("Test ve Madde Analizi", [("Test İstatistikleri", "4. Test İstatistikleri"), ("Madde Analizi", "5. Madde Analizi"),
                                          ("Çeldirici Analizi", "6. Çeldirici Analizi"),
                                          ("Alfa ve Madde Karşılaştırması", "KTK: Çift Motor Rapor")]),
              ("Güvenirlik ve Ölçme Hatası", [("Güvenirlik ve Ölçme Hatası", "7. Güvenirlik & Ölçme Hatası")]),
              ("Grup Karşılaştırmaları ve Grafikler", [("Grup Karşılaştırmaları", "8. Grup Bazlı Analizler"),
                                                       ("Grafikler", "9. Bilimsel Grafikler")])],
    "Madde Tepki Kuramı": [("İki Kategorili Modeller", [(m, f"MTK: Python mirt {m}") for m in ("Rasch", "1PL", "2PL", "3PL", "4PL")]
                + [("Model Karşılaştırması", "MTK: Karşılaştırma")]),
              ("Çok Kategorili Modeller", [(m, f"MTK: Python mirt {m}") for m in ("GRM", "PCM", "GPCM", "NRM")]
                + [("RSM", "MTK: RSM"), ("Model Karşılaştırması", "MTK: Çok Kategorili B14")]),
              ("Çok Yüzeyli Rasch (MFRM)", [("MML kestirimi", "MTK: Çok Yüzeyli Rasch (MFRM)"),
                                            ("Bileşik olabilirlik kestirimi", "MTK: RaschPy MFRM (Deneysel)")])],
    "Değişen Madde Fonksiyonu Analizleri": [("Klasik DIF Analizleri", [("Mantel–Haenszel ve Lojistik Regresyon", "MTK: Gözlenen Puan DIF")]),
              ("İki Kategorili MTK DIF", [("DIF Analiz Merkezi", "MTK: DIF Analiz Merkezi"),
                                          ("Olabilirlik Oranı DIF", "MTK: Python mirt DIF"),
                                          ("3PL/4PL Bootstrap LR", "MTK: 3PL/4PL Bootstrap DIF"),
                                          ("Çok Modelli Ön Tarama", "MTK: Çok Modelli DIF Taraması")]),
              ("Çok Kategorili MTK DIF", [("GRM DIF", "MTK: GRM Formel DIF"),
                                          ("PCM/GPCM/RSM/NRM DIF", "MTK: Çok Kategorili Formel DIF")])],
    "Çok Boyutlu Madde Tepki Kuramı": [("Çok Boyutlu MTK", [("Çok Boyutlu MTK", "Çok Boyutlu MTK (MIRT)")])],
    "Test Eşitleme": [("Test Linking" if st.session_state.get("_presentation_locale") == "en" else "Test Bağlama",
                         [("MTK", "Test Eşitleme: MTK Bağlantılama")]),
                        ("Test Equating" if st.session_state.get("_presentation_locale") == "en" else "Test Eşitleme",
                         [("KTK Eşitleme", "Test Eşitleme: KTK"), ("MTK Puan Eşitleme", "Test Eşitleme: MTK Puan Eşitleme")])],
    "Genellenebilirlik Kuramı": [("G ve D Çalışmaları", [("G ve D Çalışmaları", "Genellenebilirlik Kuramı (G ve D Çalışmaları)")])],
    "Puanlayıcı Güvenirliği": [("Puanlayıcı Güvenirliği ve Uyum", [("Puanlayıcı Güvenirliği ve Uyum", "Puanlayıcı Güvenirliği ve Uyum")])],
    "Raporlar ve Dışa Aktarma": [("Raporlama", [("Raporlama", "10. Raporlama")])],
    "Kullanım Kılavuzu": [("Kullanım Kılavuzu", [("Kullanım Kılavuzu", "12. Kullanım Kılavuzu")]),
                         ("Formüller ve Yöntemler", [("Formüller ve Yöntemler", "11. Formüller ve Yöntemler")]),
                         ("Lisanslar ve Akademik Atıflar", [("Lisanslar ve Akademik Atıflar", "13. Lisanslar ve Akademik Atıflar")])],
}


def _nav_family(page):
    for menu, entries in NAV_GROUPS.items():
        for label, members in entries:
            if any(p == page for _, p in members):
                return menu, label, members
    return None


def _render_navigation(prefix):
    """One section list for the sidebar and the phone menu. Sections with a single screen open it directly."""
    current = _nav_family(st.session_state.nav_page)
    for menu, entries in NAV_GROUPS.items():
        icon, active = f":material/{NAV_ICONS[menu]}:", bool(current) and current[0] == menu
        if len(entries) == 1:
            route = entries[0][1][0][1]
            st.button(_design.tx(menu), key=f"{prefix}{route}", icon=icon, use_container_width=True,
                      type="primary" if active else "tertiary", on_click=navigate_to, args=(route,))
            continue
        # Expanders are frontend-only: opening a section does not rerun the script.
        with st.expander(_design.tx(menu), key=prefix + _ribbon_key(menu), icon=icon, expanded=active):
            for label, members in entries:
                st.button(label, key=f"{prefix}{members[0][1]}", use_container_width=True,
                          type="primary" if active and current[1] == label else "tertiary",
                          on_click=navigate_to, args=(members[0][1],))


with st.sidebar:
    _design.brand()
    with st.container(key="ep_nav"):
        _render_navigation("nav_")
# Popovers are frontend-only too; the generation key closes them after navigation.
with _menu_slot:
    with st.popover(_design.tx("Menü"), key=_ribbon_key("Menü"), icon=":material/menu:"):
        with st.container(key="ep_nav_m", gap="xsmall"):
            _render_navigation("mnav_")
with _tools:
    with st.popover(_design.tx("Oturum"), key=_ribbon_key("Oturum"), icon=":material/lock:"):
        st.caption(_essential(PRIVACY_DISCLOSURE))   # privacy notice: functional, not theory
        if st.button("🗑️ Oturum Verilerini Temizle", key="clear_privacy_session", use_container_width=True):
            clear_active_analysis_session()
            st.rerun()
        st.markdown("### 📊 Mevcut Veri Durumu")
        if st.session_state.scored_df is not None:
            n_rows = len(st.session_state.scored_df)
            k_items = len(st.session_state.item_cols)
            st.success(_essential(f"Aktif Veri: N={n_rows}, k={k_items}"))
            st.caption(_essential(f"Veri Tipi: {'İkili (0/1)' if st.session_state.is_dichotomous else 'Çok Kategorili (Likert/Rubrik)'}"))
        else:
            st.info(_essential("Henüz analiz için veri yüklenmedi."))

selected_page = st.session_state.nav_page
# Location line: section, screen family and screen.
import re as _nav_re
_fam = _nav_family(selected_page)
_trail = [_fam[0], _fam[1], next(m for m, p in _fam[2] if p == selected_page)] if _fam \
    else [_nav_re.sub(r"^\d+[A-Z]?\.\s*", "", selected_page)]
with _crumb_slot:
    _design.breadcrumb([p for n, p in enumerate(_trail) if p not in _trail[:n]])
if st.query_params.get("sayfa") != selected_page:
    st.query_params["sayfa"] = selected_page
_family = _nav_family(selected_page)
if _family and len(_family[2]) > 1:
    _labels = [m for m, _ in _family[2]]
    _current = next(m for m, p in _family[2] if p == selected_page)
    _fkey = f"nav_family_{_family[1]}_{st.session_state.get('_ribbon_generation', 0)}"
    _on = lambda: navigate_to(dict(_family[2])[st.session_state[_fkey]]) if st.session_state.get(_fkey) else None
    if hasattr(st, "segmented_control"):
        st.segmented_control(_family[1], _labels, default=_current, key=_fkey, on_change=_on)
    else:
        st.radio(_family[1], _labels, index=_labels.index(_current), key=_fkey, horizontal=True, on_change=_on)

# =============================================================================
# SAYFA 1: ANA SAYFA
# =============================================================================
if selected_page == "1. Ana Sayfa":
    _design.hero()
# Shared lazy teaching-data library precedes every routed screen.
render_examples(selected_page)
if st.session_state.pop("_example_loaded_notice", False):
    st.success("Sentetik örnek gerçek yükleyiciye aktarıldı; alanlar eşlendi. Analiz ayarlarını kontrol edin.")
begin_code_capture(selected_page, globals(), st.session_state.get("_repro_pages", {}).get(selected_page, st.session_state.get("_repro_history")),
                   tuple(st.session_state.get("_repro_pages", {}).values()))
begin_academic_screen(selected_page, st.session_state.get('raw_df'), st.session_state.get('scored_df'), st.session_state.get('item_cols', ()))
from ui.missing_advisor_view import banner as missing_banner, global_panel as missing_global_panel
missing_banner()                    # applied missing-data method (original data kept, revertible)
_missing_rule_ok = missing_global_panel(selected_page)  # advice; False while a scoring/sample-changing engine rule awaits approval
from ui.validation_details import begin as begin_validation_details, end as end_validation_details
begin_validation_details(selected_page)  # global clean presentation (ui.presentation); technical notes in docs/UI_TECHNICAL_NOTES.md


def end_page_code_capture():
    """Finish the run's recording, keep it as page history and render the shared Python code panel."""
    record_loaded()
    recorder = finish_code_capture()
    st.session_state["_repro_history"] = recorder
    st.session_state.setdefault("_repro_pages", {})[selected_page] = recorder
    finish_academic_screen(recorder)
    render_reproducible_code(recorder)
    end_validation_details()


def stop_page():
    """st.stop() that still closes code capture, so stopped pages keep a correct code panel."""
    end_page_code_capture()
    st.stop()


def ctt_identity():
    from ui.answer_key_view import fingerprint
    state = st.session_state
    return (tuple(fingerprint(d, state.item_cols) if d is not None else None
                  for d in (state.raw_df, state.scored_df)),
            state.get("_ctt_format"), state.get("_ctt_scale"),
            tuple(sorted((state.get("answer_key") or {}).items())))


def ctt_context(frame, items):
    from ui.answer_key_view import current_scale
    try:
        binary, low, high, limits = current_scale(st.session_state, frame, items)
    except (ValueError, TypeError, KeyError):
        st.error("Madde puanlarını, ondalık ayırıcıyı ve kuramsal sınırları kontrol edin.")
        stop_page()
    st.session_state.is_dichotomous = binary
    if low is None:
        st.text("Normalize güçlük, D ve sınır etkileri için Veri Yükleme sayfasında kuramsal sınırları belirtin.")
    return dict(is_dichotomous=binary, theoretical_min_item=low, theoretical_max_item=high), limits


def ctt_reliability(frame, items, options):
    with st.spinner("Güvenirlik katsayıları hesaplanıyor…"):
        result = compute_reliability_indices(frame, items, is_dichotomous=options["is_dichotomous"])
    st.session_state.reliability_data = result
    return result


def ctt_summary(frame, items, totals, limits):
    if totals.notna().sum() == 0:
        st.warning("Geçerli toplam puan bulunamadı.")
        stop_page()
    if (frame[items].isna().any(axis=1) & totals.notna()).any():
        # Partial totals have no common full-test denominator.
        limits = (None, None)
    return compute_test_summary(totals, len(items), *limits)


# A blocked input must never leave an older report in session state.
if selected_page.startswith(("4. ", "5. ", "7. ", "8. ", "9. ", "10. ")):
    st.session_state.test_summary = {}
    st.session_state.item_summary = None
    st.session_state.reliability_data = {}

if not _missing_rule_ok:
    stop_page()

if st.session_state.pop("_session_restored", False) and st.session_state.raw_df is None:
    st.warning("Sunucu oturumu yenilendi (bağlantı kesintisi, uzun hareketsizlik veya uygulamanın yeniden "
               "başlatılması). Bulunduğunuz sayfa korundu; gizlilik gereği veriler ve analiz sonuçları sunucuda "
               "saklanmadığı için veriyi yeniden yükleyip analizi tekrar çalıştırın.")

if selected_page == "1. Ana Sayfa":
    _design.home(NAV_GROUPS, navigate_to)
    with st.expander(_design.copy("home.about")):
        st.markdown("""
    ### 🎯 Platform Hakkında ve Amaç

    **PsikoAnaliz**, eğitim ve psikoloji alanlarında kullanılan ölçme araçlarının
    geliştirilmesi, analizi ve psikometrik özelliklerinin değerlendirilmesi amacıyla
    tasarlanmış web tabanlı bir psikometrik analiz platformudur.

    Platform, **Klasik Test Kuramı (KTK)** kapsamında madde ve test istatistikleri,
    madde güçlüğü ve ayırt ediciliği, çeldirici analizi, güvenirlik ve ölçme hatası
    kestirimleri ile grup bazlı karşılaştırmaları sunmaktadır. Analiz sonuçları,
    bilimsel görselleştirmeler ve akademik raporlarla desteklenmektedir.

    **Madde Tepki Kuramı (MTK)** bölümünde Rasch, 1PL, 2PL, 3PL, 4PL ve
    çok kategorili modeller için yerel ve Python kütüphane tabanlı analiz yolları
    bulunmaktadır. Modellerin destek kapsamı, yakınsama durumu ve bilimsel
    doğrulama düzeyi farklıdır. Bazı DIF yöntemleri deneysel olup 4PL formel
    DIF çıkarımı güvenilir koşullar sağlanana kadar kapalıdır.

    **Genellenebilirlik Kuramı (GK)** kapsamında G çalışmalarıyla ölçme sonuçlarındaki
    varyans bileşenleri ve farklı hata kaynakları incelenebilmekte; D çalışmalarıyla
    alternatif ölçme desenleri için genellenebilirlik (Eρ²) ve mutlak karar (Φ)
    katsayıları değerlendirilebilmektedir. Bu bölüm, desteklenen dengeli ve rastgele
    yüzeyli desenlerle sınırlıdır; doğrulanmamış desenler analiz kapsamı dışındadır.

    PsikoAnaliz, psikometrik analiz süreçlerinin anlaşılır, bütünleşik ve
    yeniden üretilebilir bir ortamda yürütülmesini amaçlamaktadır.

    **Doç. Dr. Mehmet Taha Eser**  
    Aydın Adnan Menderes Üniversitesi  
    Eğitim Fakültesi  
    *Eğitimde Ölçme ve Değerlendirme Anabilim Dalı*
    """)


# =============================================================================
# SAYFA 2: VERİ YÜKLEME VE ÖNİZLEME
# =============================================================================
elif selected_page == "2. Veri Yükleme":
    st.subheader("📁 Veri Yükleme ve Örnek Veri Setleri")
    st.info(PRIVACY_DISCLOSURE)

    tab_upload, tab_sample = st.tabs(["📤 Kendi Verinizi Yükleyin", "🧪 Örnek Veri Setleri ile Deneyin"])

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Veri dosyanızı seçin (CSV, Excel .xlsx, TXT, TSV)",
            type=["csv", "xlsx", "txt", "tsv"],
            key=f"private_file_upload_{st.session_state.get('privacy_upload_nonce', 0)}",
            on_change=own_file_changed, args=(f"private_file_upload_{st.session_state.get('privacy_upload_nonce', 0)}",)
        )

        col_enc, col_sep = st.columns(2)
        with col_enc:
            enc_opt = st.selectbox("Karakter Kodlaması (Encoding)", ["Otomatik Algıla", "utf-8", "windows-1254", "iso-8859-9", "latin1"])
        with col_sep:
            sep_opt = st.selectbox("CSV Ayırıcı (Delimiter)", ["Otomatik Algıla", ",", ";", "\\t"])

        decimal_mark = st.selectbox("CSV ondalık ayırıcı", [".", ","])
        if uploaded_file is not None:
            enc_param = None if enc_opt == "Otomatik Algıla" else enc_opt
            sep_param = None if sep_opt == "Otomatik Algıla" else sep_opt
            file_ext = uploaded_file.name.split(".")[-1].lower()

            try:
                df_loaded, meta = load_dataset(uploaded_file, file_type="csv" if file_ext in ("txt","tsv") else file_ext, encoding=enc_param, delimiter=sep_param, decimal=decimal_mark)
                if st.session_state.raw_df is not None and not df_loaded.equals(st.session_state.raw_df):
                    from ui.example_datasets_view import discard_results
                    discard_results(st.session_state)
                if decimal_mark == "." and any(
                        df_loaded[c].astype(str).str.fullmatch(r"[+-]?\d+,\d+").any()
                        for c in df_loaded.select_dtypes(exclude="number")):
                    st.text("Ondalık virgüllü değerler bulundu. Sayısal puanlar için CSV ondalık ayırıcı olarak virgül seçin.")
                st.session_state.raw_df = df_loaded
                st.success(f"✅ '{uploaded_file.name}' başarıyla yüklendi! ({len(df_loaded)} satır, {len(df_loaded.columns)} sütun)")
            except Exception as e:
                st.session_state.raw_df = st.session_state.scored_df = None
                st.error(f"Dosya okunurken hata oluştu: {str(e)}")

    with tab_sample:
        st.info("Tüm analizlere uygun örnekler ve CSV/XLSX/TSV indirmeleri sayfanın üstündeki ortak Örnek Veri Setleri bölümündedir.")

    # Veri Önizleme ve Değişken Seçimi
    if st.session_state.raw_df is not None:
        df = st.session_state.raw_df
        st.markdown("---")
        st.subheader("🔍 Veri Seti Önizleme ve Değişken Tanımlama")

        col_id, col_grp, col_type = st.columns(3)
        cols_all = list(df.columns)

        with col_id:
            id_opts = ["(Yok)"] + cols_all
            default_id_idx = id_opts.index(st.session_state.id_col) if st.session_state.id_col in id_opts else 0
            sel_id = st.selectbox("Katılımcı ID Sütunu (Opsiyonel)", id_opts, index=default_id_idx)
            st.session_state.id_col = None if sel_id == "(Yok)" else sel_id

        with col_grp:
            grp_opts = ["(Yok)"] + cols_all
            default_grp_idx = grp_opts.index(st.session_state.group_col) if st.session_state.group_col in grp_opts else 0
            sel_grp = st.selectbox("Grup / Alt Grup Değişkeni (Cinsiyet, Şube vb.)", grp_opts, index=default_grp_idx)
            st.session_state.group_col = None if sel_grp == "(Yok)" else sel_grp

        # Madde Sütunlarını Seçme
        excluded = [c for c in [st.session_state.id_col, st.session_state.group_col] if c is not None]
        suggested_items = [c for c in cols_all if c not in excluded]

        sel_items = st.multiselect(
            "Analiz Edilecek Madde Sütunlarını Seçin",
            options=cols_all,
            default=[c for c in st.session_state.item_cols if c in cols_all] or suggested_items
        )
        if sel_items != st.session_state.item_cols and st.session_state.get("answer_key"):
            st.session_state.scored_df = None
        st.session_state.item_cols = sel_items

        from ui.answer_key_view import FORMATS, MC, render_answer_key, sync_state
        sync_state(df, sel_items)   # format follows detection only when data/items change; user choice persists
        with col_type:
            st.radio("Veri Formatı ve Puanlama Durumu", FORMATS, key="data_format")
        from ui.answer_key_view import declare_scale
        declare_scale(df, sel_items)
        st.session_state.is_dichotomous = bool(sel_items and
            (df[sel_items].isin([0, 1]) | df[sel_items].isna()).all().all())
        if st.session_state.data_format == MC:
            st.markdown("#### Cevap Anahtarı")
            render_answer_key(df, sel_items, prefix="ak2")

        st.dataframe(df.head(10), use_container_width=True)

        # Temel Bilgi
        info = inspect_dataset(df)
        c_i1, c_i2, c_i3 = st.columns(3)
        c_i1.metric("Toplam Katılımcı (Satır)", info["total_rows"])
        c_i2.metric("Toplam Değişken (Sütun)", info["total_cols"])
        c_i3.metric("Kayıp Hücre Oranı", f"%{info['missing_pct']:.2f}")


# =============================================================================
# SAYFA 3: PUANLAMA VE VERİ HAZIRLAMA
# =============================================================================
elif selected_page == "3. Puanlama & Veri Hazırlama":
    st.subheader("⚙️ Puanlama Motoru ve Veri Hazırlama")

    if st.session_state.raw_df is None or not st.session_state.item_cols:
        st.warning("Lütfen önce 'Veri Yükleme' sekmesinden bir veri seti yükleyin ve maddeleri seçin.")
    else:
        df = st.session_state.raw_df
        item_cols = st.session_state.item_cols

        tab_key, tab_rev, tab_missing = st.tabs([
            "🔑 Çoktan Seçmeli Cevap Anahtarı", 
            "🔄 Ters Kodlama (Reverse Scoring)", 
            "❓ Kayıp Veri Protokolü"
        ])

        with tab_key:
            from ui.answer_key_view import render_answer_key
            render_answer_key(df, item_cols, prefix="ak3")

        with tab_rev:
            st.markdown("#### Kuramsal Sınırlara Dayalı Ters Kodlama")
            st.markdown("""
            > [!IMPORTANT]
            > PsikoAnaliz, ölçek güvenliğini korumak için ampirik min/max değerlerini **kullanmaz**. 
            > Ters kodlama daima kuramsal formüle dayanır: $X_{yeni} = Min_{teorik} + Max_{teorik} - X_{eski}$.
            """)
            col_rmin, col_rmax = st.columns(2)
            with col_rmin:
                t_min = st.number_input("Kuramsal Minimum Puan (Örn: 1)", value=1.0)
            with col_rmax:
                t_max = st.number_input("Kuramsal Maksimum Puan (Örn: 5)", value=5.0)

            rev_items = st.multiselect("Ters Kodlanacak Maddeleri Seçin", options=item_cols)

            if st.button("🔄 Seçili Maddeleri Ters Kodla") and rev_items:
                base_df = st.session_state.scored_df if st.session_state.scored_df is not None else df
                try:
                    rev_res, rev_report = reverse_score_items(base_df, rev_items, t_min, t_max)
                except (TypeError, ValueError):
                    st.error("Ters kodlama için geçerli sayısal puanlar ve sınırlar gerekir.")
                    stop_page()
                st.session_state.scored_df = rev_res
                st.session_state.is_dichotomous = False
                st.success(f"Seçilen {len(rev_items)} madde kuramsal sınırlara dayalı olarak ters kodlandı!")
                if rev_report["out_of_bounds_warnings"]:
                    st.warning(f"Sınır dışı değer uyarısı: {rev_report['out_of_bounds_warnings']}")

        with tab_missing:
            st.markdown("#### Kayıp Veri Yönetimi")
            m_method = st.selectbox(
                "Kayıp Veri Protokolü",
                ["keep (Olduğu gibi bırak / NaN)", "listwise (Kayıp verisi olan katılımcıyı tamamen sil)", "zero (Boş maddeleri 0 yap)", "mean (Madde ortalaması ata)"]
            )
            clean_btn = st.button("Uygula")
            if clean_btn:
                base_df = st.session_state.scored_df if st.session_state.scored_df is not None else df
                method_code = m_method.split()[0]
                cleaned, m_info = handle_missing_data(base_df, method=method_code, item_columns=item_cols)
                st.session_state.scored_df = cleaned
                st.success(f"Kayıp veri kuralı ({method_code}) uygulandı. Kalan katılımcı: {m_info['final_rows']}")

        # Puanlanmış Veri Tablosu ve İndirme
        if st.session_state.scored_df is not None:
            st.markdown("---")
            st.subheader("📋 Puanlanmış Veri Matrisi")
            _by_key = st.session_state.get("_scored_by_key") or (None, None)
            record_displayed(_by_key[0] if _by_key[1] is st.session_state.scored_df else st.session_state.scored_df)
            st.dataframe(st.session_state.scored_df.head(10), use_container_width=True)

            download_table_pair(st.session_state.scored_df,
                                "psikoanaliz_puanlanmis_veri",
                                "Puanlanmış Veri Seti", "scored")


# =============================================================================
# BETİMSEL İSTATİSTİKLER — ANALİZDEN ÖNCE VERİ KONTROLÜ
# =============================================================================
elif selected_page == "3B. Betimsel İstatistikler":
    st.subheader("📋 Betimsel İstatistikler")
    st.caption("KTK veya MTK analizi seçmeden önce veriyi inceleyebilirsiniz. "
               "Bu ekran model kestirimi yapmaz.")
    raw=st.session_state.raw_df
    scored=st.session_state.scored_df
    if raw is None and scored is None:
        st.warning("Önce Veri Yükleme bölümünden veri seti yükleyin.")
    else:
        choices={}
        if scored is not None:
            choices["Puanlanmış / hazırlanmış veri"]=scored
        if raw is not None:
            choices["Ham veri"]=raw
        selected=st.radio("İncelenecek veri",list(choices),horizontal=True)
        df=choices[selected]
        defaults=[c for c in st.session_state.item_cols if c in df.columns]
        if not defaults:
            defaults=[c for c in df.columns
                      if c not in (st.session_state.id_col,st.session_state.group_col)]
        selected_cols=st.multiselect("İncelenecek madde/değişken sütunları",
                                     list(df.columns),default=defaults)
        if not selected_cols:
            st.info("İstatistikleri hesaplamak için en az bir sütun seçin.")
        else:
            subset=df.loc[:,selected_cols]
            numeric=subset.apply(pd.to_numeric,errors="coerce")
            invalid=[c for c in selected_cols
                     if numeric[c].notna().sum()<subset[c].notna().sum()]
            if invalid:
                st.warning("Sayısal olmayan yanıtlar istatistik hesabına alınmaz: "
                           +", ".join(str(c) for c in invalid[:20])
                           +". Ham kategorik cevaplara ait frekansları "
                           "aşağıdaki dağılım sekmesinden inceleyin.")
            total_nonempty=int(subset.notna().sum().sum())
            a,b,c,d=st.columns(4)
            a.metric("Katılımcı",len(df))
            b.metric("Seçili sütun",len(selected_cols))
            c.metric("Eksik hücre",int(subset.isna().sum().sum()))
            d.metric("Doluluk %",f"{100*total_nonempty/subset.size:.1f}" if subset.size else "—")
            tab1,tab2,tab3,tab4=st.tabs([
                "Madde İstatistikleri","Toplam Puan","Dağılımlar","Eksik Veri"])
            with tab1:
                item_summary=describe_items(numeric)
                st.dataframe(item_summary.round(3),hide_index=True,
                             use_container_width=True)
                st.caption("SS ve varyans örneklem esaslıdır (ddof=1). "
                           "0/1 sütunlarında ortalama madde doğru yanıt oranıdır. "
                           "Çarpıklık ve basıklık tanımlayıcıdır.")
                download_table_pair(item_summary,"psikoanaliz_betimsel_maddeler",
                                    "Madde Betimsel İstatistikleri","desc_item")
            with tab2:
                complete,stats=describe_total(numeric)
                if stats is None:
                    st.info("Eksiksiz sayısal satır bulunamadı; toplam puan üretilemedi.")
                else:
                    complete_binary=bool(numeric.notna().all().all() and
                                          numeric.isin([0,1]).all().all())
                    if not complete_binary:
                        st.warning("Toplam, seçili sayısal sütunların aritmetik toplamıdır; "
                                   "ham seçenek kodları, farklı ölçekler veya henüz "
                                   "puanlanmamış maddeler için psikometrik test puanı "
                                   "olarak yorumlanmamalıdır.")
                    st.caption("Herhangi bir seçili maddesi eksik/sayısal olmayan "
                               "katılımcı toplam puandan dışlanır; eksikler sıfır yapılmaz.")
                    total_table=pd.DataFrame([stats])
                    st.dataframe(total_table.round(3),hide_index=True,
                                 use_container_width=True)
                    st.bar_chart(complete.value_counts().sort_index().rename("Frekans"))
                    download_table_pair(total_table,"psikoanaliz_betimsel_toplam",
                                        "Toplam Puan Özeti","desc_total")
            with tab3:
                variable=st.selectbox("Dağılımı görüntülenecek değişken",
                                      selected_cols,key="desc_variable")
                counts=subset[variable].astype("string").fillna("(Eksik)").value_counts(
                    dropna=False).rename_axis("Değer").reset_index(name="Frekans")
                counts["Yüzde"]=100*counts["Frekans"]/len(df)
                st.dataframe(counts,hide_index=True,use_container_width=True)
                st.bar_chart(counts.set_index("Değer")["Frekans"])
                download_table_pair(counts,"psikoanaliz_betimsel_frekans",
                                    "Frekans Dağılımı","desc_freq")
            with tab4:
                missing=pd.DataFrame({"Değişken":selected_cols,
                                      "Eksik N":subset.isna().sum().values,
                                      "Eksik %":(100*subset.isna().mean()).values,
                                      "Geçerli N":subset.notna().sum().values})
                st.dataframe(missing.round(2),hide_index=True,use_container_width=True)
                st.caption("Eksik değerler ham veri üzerinden sayılmıştır. "
                           "Sayısal olmayan yanıtların sayısala dönüştürülmesi "
                           "sırasında oluşan eksikler madde istatistiğinde ayrıca dışlanır.")
                download_table_pair(missing,"psikoanaliz_betimsel_eksik",
                                    "Eksik Veri Özeti","desc_missing")


# =============================================================================
# SAYFA 4: TEST İSTATİSTİKLERİ
# =============================================================================
elif selected_page == "4. Test İstatistikleri":
    st.subheader("📊 Test Düzeyi Betimsel İstatistikler ve Normlar")

    target_df = st.session_state.scored_df if st.session_state.scored_df is not None else st.session_state.raw_df
    item_cols = st.session_state.item_cols

    if target_df is None or not item_cols:
        st.warning("Lütfen önce veri yükleyin ve puanlama işlemini tamamlayın.")
    else:
        # Toplam puan hesaplama
        total_scores = calculate_total_scores(target_df, item_cols)
        k_items = len(item_cols)
        _partial = int((target_df[item_cols].apply(pd.to_numeric, errors="coerce").isna().any(axis=1) & total_scores.notna()).sum())
        if _partial:
            st.warning(f"{_partial} katılımcının toplamı yalnız yanıtladığı maddelerin gözlenen toplamıdır (en az %80 yanıt; "
                       "%80'in altı hesaplanmadı). Bu kısmi toplamlar tam test puanlarıyla doğrudan karşılaştırılabilir değildir; "
                       "kayıp yanıtlar yanlış (0) sayılmaz.")
        _, limits = ctt_context(target_df, item_cols)
        summary = ctt_summary(target_df, item_cols, total_scores, limits)
        st.session_state.test_summary = summary

        # Metrik Kartları
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Katılımcı (N)", summary["n_examinees"])
        c2.metric("Madde Sayısı (k)", summary["k_items"])
        c3.metric("Puan Ortalaması", f"{summary['mean']:.2f}")
        c4.metric("Standart Sapma", f"{summary['std_dev']:.2f}")
        c5.metric("Medyan", f"{summary['median']:.2f}")
        c6.metric("Ortalama Güçlük", f"{summary['mean_difficulty']:.2f}" if pd.notna(summary["mean_difficulty"]) else "—")

        st.markdown("---")
        render_apa_table_header(1, "Test Toplam Puanlarına İlişkin Kapsamlı Betimsel İstatistikler")

        col_t1, col_t2 = st.columns(2)
        with col_t1:
            t1_df = pd.DataFrame([
                {"İstatistik": "Katılımcı Sayısı (N)", "Değer": summary["n_examinees"]},
                {"İstatistik": "Madde Sayısı (k)", "Değer": summary["k_items"]},
                {"İstatistik": "Ortalama (Mean)", "Değer": summary["mean"]},
                {"İstatistik": "Medyan (Ortanca)", "Değer": summary["median"]},
                {"İstatistik": "Mod (Tepe Değer)", "Değer": summary["mode"]},
                {"İstatistik": "Örneklem Varyansı (s²)", "Değer": summary["variance"]},
                {"İstatistik": "Standart Sapma (s)", "Değer": summary["std_dev"]},
                {"İstatistik": "Ortalamanın Standart Hatası (SE_M)", "Değer": summary["sem_mean"]}
            ])
            st.dataframe(t1_df, hide_index=True, use_container_width=True)

        with col_t2:
            t2_df = pd.DataFrame([
                {"İstatistik": "Gözlenen Minimum", "Değer": summary["min"]},
                {"İstatistik": "Gözlenen Maksimum", "Değer": summary["max"]},
                {"İstatistik": "Ranj (Aralık)", "Değer": summary["range"]},
                {"İstatistik": "Çarpıklık (Skewness)", "Değer": summary["skewness"]},
                {"İstatistik": "Basıklık (Kurtosis)", "Değer": summary["kurtosis"]},
                {"İstatistik": "Çeyrekler Arası Ranj (IQR)", "Değer": summary["iqr"]},
                {"İstatistik": "Taban Etkisi (Floor %)", "Değer": f"%{summary['floor_pct']:.2f}" if pd.notna(summary.get("floor_pct")) else "—"},
                {"İstatistik": "Tavan Etkisi (Ceiling %)", "Değer": f"%{summary['ceiling_pct']:.2f}" if pd.notna(summary.get("ceiling_pct")) else "—"}
            ])
            st.dataframe(t2_df, hide_index=True, use_container_width=True)

        render_apa_table_footer("Örneklem varyansı serbestlik derecesi düzeltmesi (ddof = 1) ile hesaplanmıştır. Basıklık değeri normal dağılım için 0 referanslıdır.")

        # Frekans Tablosu
        with st.expander("📑 Detaylı Puan Frekans Dağılımı ve Yüzdelik Sıralar"):
            freq_df = compute_frequency_distribution(total_scores)
            st.dataframe(freq_df, hide_index=True, use_container_width=True)


# =============================================================================
# SAYFA 5: MADDE ANALİZİ
# =============================================================================
elif selected_page == "5. Madde Analizi":
    st.subheader("🔍 Klasik Madde Analizi (Item Analysis)")

    target_df = st.session_state.scored_df if st.session_state.scored_df is not None else st.session_state.raw_df
    item_cols = st.session_state.item_cols

    if target_df is None or not item_cols:
        st.warning("Lütfen önce veri yükleyin ve puanlama işlemini tamamlayın.")
    else:
        # Toplam puana dayalı madde istatistikleri yalnız tam yanıtlı katılımcılarda (kısmi toplamlar tam test puanı değildir)
        total_scores = calculate_total_scores(target_df, item_cols, missing_rule="strict")
        n_partial = int(total_scores.isna().sum())
        if n_partial:
            st.warning(f"{n_partial} katılımcıda kayıp yanıt var: r_it, r_ir, %27 grupları ve 'silindiğinde' istatistikleri yalnız "
                       f"{int(total_scores.notna().sum())} tam yanıtlı katılımcıda hesaplandı; madde ortalaması/güçlüğü her maddenin "
                       "gözlenen yanıtlarından (N sütunu) hesaplanır. Kayıp yanıtlar yanlış (0) sayılmaz.")
        options, _ = ctt_context(target_df, item_cols)
        rel = ctt_reliability(target_df, item_cols, options)
        summary_df, meta = compute_item_statistics(
            target_df,
            item_columns=item_cols,
            total_scores=total_scores,
            overall_alpha=rel.get("cronbach_alpha"), **options
        )
        st.session_state.item_summary = summary_df

        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        col_m1.metric("Ortalama Güçlük (p)", f"{meta['mean_difficulty']:.2f}")
        col_m2.metric("Ortalama Ayırt Edicilik (r_ir)", f"{meta['mean_discrimination_rir']:.2f}")
        col_m3.metric("Ortalama D (%27)", f"{meta['mean_discrimination_D']:.2f}")
        col_m4.metric("İncelenmesi Gereken Madde", meta["problematic_items_count"])

        render_apa_table_header(2, "Klasik Madde İstatistikleri, Ayırt Edicilik ve Tanısal Bayraklar")

        # Filtreleme
        flag_filter = st.selectbox(
            "Madde Filtrele",
            ["Tüm Maddeler", "Yalnızca Sorunlu Maddeler (İnceleme Gerektirenler)", "İdeal / Kabul Edilebilir Maddeler"]
        )

        display_df = summary_df.copy()
        if flag_filter == "Yalnızca Sorunlu Maddeler (İnceleme Gerektirenler)":
            display_df = display_df[display_df["Tanısal Bayrak"] != "İdeal / Kabul Edilebilir"]
        elif flag_filter == "İdeal / Kabul Edilebilir Maddeler":
            display_df = display_df[display_df["Tanısal Bayrak"] == "İdeal / Kabul Edilebilir"]

        st.dataframe(display_df, use_container_width=True, hide_index=True)
        render_apa_table_footer(
            "r_it: Madde-toplam korelasyonu; r_ir: Düzeltilmiş (madde-kalan) korelasyon; "
            "r_pbis: Nokta-çift serili; r_bis: Çift-serili (normal ordinat bazlı); "
            "D (%27): Kelley üst-alt %27 grup ayırt ediciliği."
        )

        download_table_pair(summary_df, "madde_istatistikleri",
                            "Madde Analizi Tablosu", "item_stats")


# =============================================================================
# SAYFA 6: ÇELDİRİCİ ANALİZİ
# =============================================================================
elif selected_page == "6. Çeldirici Analizi":
    st.subheader("🎯 Çoktan Seçmeli Çeldirici ve Seçenek Analizi")

    if st.session_state.raw_df is None or not st.session_state.answer_key:
        st.warning("Çeldirici analizi için ham yanıtlar ve bir cevap anahtarı gereklidir. Lütfen 'Puanlama' sekmesinden cevap anahtarını giriniz.")
    else:
        raw_df = st.session_state.raw_df
        item_cols = st.session_state.item_cols
        total_scores = calculate_total_scores(st.session_state.scored_df if st.session_state.scored_df is not None else raw_df, item_cols, missing_rule="strict")
        if total_scores.isna().any():
            st.warning(f"{int(total_scores.isna().sum())} katılımcıda kayıp yanıt var; üst/alt gruplar yalnız tam yanıtlı katılımcılardan oluşturuldu (kısmi toplamlar karşılaştırılabilir değildir).")

        # Eşik belirleme
        col_th, col_sel = st.columns([1, 2])
        with col_th:
            thresh = st.slider("Çalışmayan Çeldirici Eşiği (%)", min_value=1.0, max_value=10.0, value=5.0, step=0.5)
        with col_sel:
            selected_item = st.selectbox("İncelenecek Maddeyi Seçin", item_cols)

        all_distractors = compute_all_items_distractors(
            raw_df=raw_df,
            item_columns=item_cols,
            answer_key=st.session_state.answer_key,
            total_scores=total_scores,
            scored_df=st.session_state.scored_df,
            threshold_pct=thresh
        )
        st.session_state.distractor_data = all_distractors
        st.session_state["_distractors_for"] = ctt_identity()

        item_dist = all_distractors.get(selected_item, {})
        if item_dist and "options_table" in item_dist:
            render_apa_table_header(3, f"{selected_item} Maddesi Seçenek Seçim Dağılımı ve Ayırt Edicilik İndeksleri")
            st.dataframe(item_dist["options_table"], hide_index=True, use_container_width=True)

            # Değerlendirme uyarısı
            eval_text = item_dist.get("overall_evaluation", "")
            if "KRİTİK SORUN" in eval_text:
                st.error(eval_text)
            elif "Zayıf" in eval_text:
                st.warning(eval_text)
            else:
                st.success(f"✅ {selected_item} maddesinde çeldiriciler beklenen şekilde çalışmaktadır.")

            col_g1, col_g2 = st.columns(2)
            with col_g1:
                fig1 = plot_distractor_bar(item_dist, selected_item)
                st.plotly_chart(fig1, use_container_width=True)
            with col_g2:
                fig2 = plot_upper_lower_options_comparison(item_dist, selected_item)
                st.plotly_chart(fig2, use_container_width=True)


# =============================================================================
# SAYFA 7: GÜVENİRLİK VE ÖLÇME HATASI
# =============================================================================
elif selected_page == "7. Güvenirlik & Ölçme Hatası":
    st.subheader("📐 Güvenirlik Kestirimi ve Ölçme Hatası")

    target_df = st.session_state.scored_df if st.session_state.scored_df is not None else st.session_state.raw_df
    item_cols = st.session_state.item_cols

    if target_df is None or not item_cols:
        st.warning("Lütfen önce veri yükleyin ve puanlama işlemini tamamlayın.")
    else:
        options, _ = ctt_context(target_df, item_cols)
        rel = ctt_reliability(target_df, item_cols, options)
        if "error" in rel:
            st.warning(rel["error"])
            stop_page()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Cronbach Alfa (α)", f"{rel.get('cronbach_alpha', 0.0):.4f}")
        if rel.get("kr20") is not None:
            c2.metric("KR-20 Katsayısı", f"{rel.get('kr20', 0.0):.4f}")
        else:
            c2.metric("McDonald Omega (ω_t)", f"{rel.get('mcdonald_omega', 0.0):.4f}" if rel.get('mcdonald_omega') else "-")
        c3.metric("Ölçmenin Standart Hatası (SEM)", f"{rel['sem']:.2f}" if pd.notna(rel["sem"]) else "—")
        c4.metric("1,96 × SEM", f"± {rel['ci_95_margin']:.2f}" if pd.notna(rel["sem"]) else "—")
        st.warning(rel.get("sem_margin_warning", "SEM hata marjı tek başına kapsama doğrulaması değildir."))

        # KR-20 ve Alfa Eşdeğerlik Kanıtı Bannerı
        if rel.get("alpha_kr20_difference") is not None:
            diff = rel["alpha_kr20_difference"]
            st.markdown(f"""
            <div class="success-card">
                <b>🧪 Matematiksel Doğrulama ve Eşdeğerlik Kanıtı:</b><br>
                İkili veri setinde örneklem varyansı (ddof=1) tutarlılığı sağlandığından:
                <br><b>Cronbach Alfa (α)</b> = {rel['cronbach_alpha']:.8f} | <b>KR-20</b> = {rel['kr20']:.8f}
                <br>Mutlak Fark: <b>{diff:.2e}</b> (Virgülden sonra 12+ basamak birebir özdeşlik sağlanmıştır).
            </div>
            """, unsafe_allow_html=True)

        render_apa_table_header(4, "Test Güvenirlik Katsayıları ve Standart Hata Kestirimleri")

        t4_data = [
            {"Metrik": "Cronbach Alfa (α)", "Değer": rel.get("cronbach_alpha"), "Açıklama": "İç tutarlık güvenirlik katsayısı"},
            {"Metrik": "Standartlaştırılmış Alfa", "Değer": rel.get("standardized_alpha"), "Açıklama": "Maddeler arası ortalama korelasyona dayalı katsayı"},
            {"Metrik": "KR-20 (Kuder-Richardson)", "Değer": rel.get("kr20") if rel.get("kr20") is not None else "Çok Kategorili Veri", "Açıklama": "İkili veriler için Cronbach Alfa ile tam özdeş"},
            {"Metrik": "KR-21 Katsayısı", "Değer": rel.get("kr21") if rel.get("kr21") is not None else "-", "Açıklama": "Maddelerin eşit güçlükte olduğu varsayımı altında alt sınır"},
            {"Metrik": "İki-Yarı (Tek-Çift) Spearman-Brown", "Değer": rel.get("spearman_brown_odd_even"), "Açıklama": "Test yarısı eşdeğerlik kestirimi"},
            {"Metrik": "Guttman Split-Half (λ4)", "Değer": rel.get("guttman_lambda4"), "Açıklama": "Yarı-test varyans temelli güvenirlik"},
            {"Metrik": "McDonald Omega (ω_t)", "Değer": rel.get("mcdonald_omega") if rel.get("mcdonald_omega") else "-", "Açıklama": "Standardize maddelerde tek faktörlü ML faktör analizi; Heywood/yakınsamama durumunda raporlanmaz. Sayısal; sertifikalı değildir"},
            {"Metrik": "McDonald Omega — ham toplam (ω_t)", "Değer": rel.get("mcdonald_omega_raw") if rel.get("mcdonald_omega_raw") is not None else "-", "Açıklama": "Tam yanıtların ham toplamına ait tek faktörlü omega; standartlaştırılmış omega ile farklıdır. Heywood/yakınsamama durumunda bastırılır; kategorik omega veya GA değildir."},
            {"Metrik": "Maddeler Arası Ort. Korelasyon", "Değer": rel.get("mean_inter_item_r"), "Açıklama": "Tüm madde ikililerinin Pearson korelasyon ortalaması"},
            {"Metrik": "Ölçmenin Standart Hatası (SEM)", "Değer": rel.get("sem"), "Açıklama": "Bireysel ölçüm hatası standart sapması"},
            {"Metrik": "Feldt (1969) %95 Alfa Güven Aralığı", "Değer": f"[{rel.get('alpha_ci_lower')}, {rel.get('alpha_ci_upper')}]", "Açıklama": rel.get("alpha_ci_assumptions", "Feldt model varsayımları sağlanmadan genel kapsama iddiası yoktur.")}
        ]
        st.dataframe(pd.DataFrame(t4_data), hide_index=True, use_container_width=True)
        render_apa_table_footer(f"Genel Değerlendirme: {rel.get('reliability_evaluation', '')}")


# =============================================================================
# SAYFA 8: GRUP BAZLI ANALİZLER
# =============================================================================
elif selected_page == "8. Grup Bazlı Analizler":
    st.subheader("👥 Gruplar Arası Karşılaştırmalar ve KTK Adillik Taraması")

    target_df = st.session_state.scored_df if st.session_state.scored_df is not None else st.session_state.raw_df
    item_cols = st.session_state.item_cols
    grp_col = st.session_state.group_col

    if target_df is None or not item_cols:
        st.warning("Lütfen önce veri yükleyiniz.")
    elif not grp_col or grp_col not in target_df.columns:
        st.info("Grup analizi için sol menüden 'Veri Yükleme' sekmesine gidip bir Grup Değişkeni (Cinsiyet, Şube vb.) seçiniz.")
    else:
        total_scores = calculate_total_scores(target_df, item_cols, missing_rule="strict")
        if total_scores.isna().any():
            st.warning(f"{int(total_scores.isna().sum())} katılımcıda kayıp yanıt var; grup karşılaştırmaları yalnız tam yanıtlı katılımcılarla yapıldı. "
                       "Tam-durum analizi, kayıp yanıtlar tamamen rastgele değilse yanlı olabilir.")
        options, _ = ctt_context(target_df, item_cols)
        grp_res = compare_test_scores_by_group(target_df, grp_col, total_scores)
        if "error" in grp_res:
            st.warning(grp_res["error"])
            stop_page()

        st.markdown(f"#### 📊 Grup Puan Karşılaştırması ({grp_col})")
        st.dataframe(grp_res["group_summary_table"], hide_index=True, use_container_width=True)

        if grp_res.get("comparison_type") == "2_groups_ttest":
            col_tt1, col_tt2, col_tt3 = st.columns(3)
            col_tt1.metric("Student t Değeri", f"{grp_res['student_t']:.3f} (p = {grp_res['student_p']:.4f})")
            col_tt2.metric("Welch t Değeri", f"{grp_res['welch_t']:.3f} (p = {grp_res['welch_p']:.4f})")
            if "effect_size_reason" in grp_res:
                col_tt3.markdown(grp_res["effect_size_reason"])
            else:
                col_tt3.metric("Cohen's d Etki Büyüklüğü", f"{grp_res['cohens_d']:.3f}", delta=grp_res["effect_size_interpretation"])
        else:
            col_an1, col_an2 = st.columns(2)
            col_an1.metric("ANOVA F Değeri", f"{grp_res.get('f_statistic', 0.0):.3f} (p = {grp_res.get('anova_p', 0.0):.4f})")
            col_an2.metric("Eta-kare (η²)", f"{grp_res.get('eta_squared', 0.0):.3f}")

        # KTK Madde Adillik Taraması
        st.markdown("---")
        st.markdown("#### ⚖️ KTK Düzeyinde Madde Güçlük Farkı (Δp) Taraması")
        st.markdown(r"""
        > [!NOTE]
        > Bu analiz Klasik Test Kuramı çerçevesinde tanımlayıcı bir ön taramadır ($\Delta p = p_{ref} - p_{focal}$). 
        > Yetenek düzeyini kontrol eden formel Değişen Madde Fonksiyonlaşması (DIF) analizlerinin yerine geçmez.
        """)
        if not options["is_dichotomous"]:
            st.text("İki oran karşılaştırması yalnızca 0/1 maddelerde kullanılabilir.")
            stop_page()
        fairness_df, f_meta = compute_group_item_fairness(target_df, grp_col, item_cols)
        if not fairness_df.empty:
            st.dataframe(fairness_df, hide_index=True, use_container_width=True)


# =============================================================================
# SAYFA 9: BİLİMSEL GRAFİKLER
# =============================================================================
elif selected_page == "9. Bilimsel Grafikler":
    st.subheader("📈 İnteraktif Bilimsel Görselleştirme Paneli (Plotly)")

    target_df = st.session_state.scored_df if st.session_state.scored_df is not None else st.session_state.raw_df
    item_cols = st.session_state.item_cols

    if target_df is None or not item_cols:
        st.warning("Lütfen önce veri yükleyiniz.")
    else:
        total_scores = calculate_total_scores(target_df, item_cols)
        options, limits = ctt_context(target_df, item_cols)
        rel = ctt_reliability(target_df, item_cols, options)
        st.session_state.item_summary, _ = compute_item_statistics(
            target_df, item_cols, calculate_total_scores(target_df, item_cols, missing_rule="strict"),
            overall_alpha=rel.get("cronbach_alpha"), **options)


        tab_g1, tab_g2, tab_g3, tab_g4 = st.tabs([
            "📊 Test Puan Dağılımı", 
            "📐 Madde Güçlük ve Ayırt Edicilik", 
            "🔄 Güvenirlik & Alfa Silindiğinde", 
            "🗺️ Korelasyon Isı Haritası"
        ])

        with tab_g1:
            c_g1, c_g2 = st.columns(2)
            with c_g1:
                st.plotly_chart(plot_score_histogram(total_scores), use_container_width=True)
            with c_g2:
                st.plotly_chart(plot_score_boxplot(total_scores), use_container_width=True)
            st.plotly_chart(plot_qq_normality(total_scores), use_container_width=True)

        with tab_g2:
            st.plotly_chart(plot_item_difficulty_bar(st.session_state.item_summary), use_container_width=True)
            st.plotly_chart(plot_item_discrimination_bar(st.session_state.item_summary), use_container_width=True)
            st.plotly_chart(plot_difficulty_discrimination_scatter(st.session_state.item_summary), use_container_width=True)

        with tab_g3:
            overall_alpha = rel.get("cronbach_alpha")
            if overall_alpha is not None and pd.notna(overall_alpha):
                st.plotly_chart(plot_alpha_if_deleted(st.session_state.item_summary, overall_alpha), use_container_width=True)

        with tab_g4:
            corr_mat = record_public_call("pandas", "DataFrame.corr",
                                          target_df[item_cols].apply(pd.to_numeric, errors="coerce"),
                                          method="pearson", min_periods=1, numeric_only=False)
            st.plotly_chart(plot_correlation_heatmap(corr_mat), use_container_width=True)


# =============================================================================
# SAYFA 10: RAPORLAMA
# =============================================================================
elif selected_page == "10. Raporlama":
    st.subheader("📄 Akademik Raporlama ve Dışa Aktarma")

    target_df = st.session_state.scored_df if st.session_state.scored_df is not None else st.session_state.raw_df
    item_cols = st.session_state.item_cols

    if target_df is None or not item_cols:
        st.warning("Lütfen önce veri yükleyin ve analizleri tamamlayın.")
    else:

        if st.session_state.get("_distractors_for") != ctt_identity():
            st.session_state.distractor_data = {}
        total_scores = calculate_total_scores(target_df, item_cols)
        options, limits = ctt_context(target_df, item_cols)
        rel = ctt_reliability(target_df, item_cols, options)
        st.session_state.item_summary, _ = compute_item_statistics(
            target_df, item_cols, calculate_total_scores(target_df, item_cols, missing_rule="strict"),
            overall_alpha=rel.get("cronbach_alpha"), **options)
        if "error" in rel:
            st.warning(rel["error"])
            stop_page()
        st.session_state.test_summary = ctt_summary(target_df, item_cols, total_scores, limits)
        freq_df = compute_frequency_distribution(total_scores)

        col_r1, col_r2 = st.columns(2)

        with col_r1:
            st.markdown("### 📗 Excel Çalışma Kitabı (.xlsx)")
            excel_bytes = create_excel_report(
                test_summary=st.session_state.test_summary,
                item_summary_df=st.session_state.item_summary,
                reliability_data=st.session_state.reliability_data,
                distractor_data=st.session_state.distractor_data if st.session_state.distractor_data else None,
                frequency_df=freq_df
            )
            st.download_button(
                "📥 Excel Raporunu İndir (.xlsx)",
                on_click="ignore",
                data=excel_bytes.getvalue(),
                file_name="PsikoAnaliz_Raporu.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary"
            )

        with col_r2:
            st.markdown("### 📘 Word Akademik Araştırma Raporu (.docx)")
            word_bytes = create_word_report(
                test_summary=st.session_state.test_summary,
                item_summary_df=st.session_state.item_summary,
                reliability_data=st.session_state.reliability_data,
                distractor_data=st.session_state.distractor_data if st.session_state.distractor_data else None
            )
            st.download_button(
                "📥 Word Raporunu İndir (.docx)",
                on_click="ignore",
                data=word_bytes.getvalue(),
                file_name="PsikoAnaliz_Akademik_Rapor.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                type="primary"
            )


# =============================================================================
# SAYFA 11: FORMÜLLER VE YÖNTEMLER
# =============================================================================
elif selected_page == "11. Formüller ve Yöntemler":
    st.subheader("📐 Matematiksel Formüller, Varsayımlar ve Yöntemler")

    st.markdown(r"""
    ### 1. Klasik Güvenirlik Formülleri ve KR-20 Eşdeğerliği

    #### Cronbach Alfa ($\alpha$)
    $$\alpha = \frac{k}{k - 1} \left( 1 - \frac{\sum_{i=1}^k s_i^2}{s_X^2} \right)$$
    - $k$: Madde sayısı.
    - $s_i^2$: $i$. maddenin örneklem varyansı ($ddof=1$).
    - $s_X^2$: Test toplam puanının örneklem varyansı ($ddof=1$).

    #### Kuder-Richardson 20 (KR-20)
    $$KR_{20} = \frac{k}{k - 1} \left( 1 - \frac{\frac{N}{N-1} \sum_{i=1}^k p_i q_i}{s_X^2} \right)$$
    **Önemli Kanıt:** İkili (0/1) yanıtlarda bir maddenin örneklem varyansı $s_i^2 = \frac{N}{N-1} p_i q_i$ olduğundan,
    örneklem varyansı esasına göre hesaplanan KR-20 formülü ile Cronbach Alfa formülü **matematiksel olarak birebir özdeştir**.

    #### Kuder-Richardson 21 (KR-21)
    $$KR_{21} = \frac{k}{k - 1} \left( 1 - \frac{\bar{X} (k - \bar{X})}{k \cdot s_X^2} \right)$$

    ---

    ### 2. Madde İstatistikleri Formülleri

    #### Düzeltilmiş Madde-Toplam Korelasyonu ($r_{ir}$ / Madde-Kalan)
    $$X_{kalan} = X_{toplam} - X_i$$
    $$r_{ir} = \frac{\text{Cov}(X_i, X_{kalan})}{s_i \cdot s_{kalan}}$$

    #### Çift-Serili Korelasyon ($r_{bis}$)
    $$r_{bis} = \frac{\bar{X}_1 - \bar{X}_0}{s_X} \cdot \frac{p \cdot q}{y}$$
    - $y$: Standart normal eğrinin $p$ kümülatif olasılığına karşılık gelen ordinat değeri.

    #### Üst-Alt %27 Grup Ayırt Ediciliği ($D$)
    $$D = p_{üst} - p_{alt}$$
    """)


# =============================================================================
# SAYFA 12: KULLANIM KILAVUZU
# =============================================================================
elif selected_page == "13. Lisanslar ve Akademik Atıflar":
    from ui.licenses_view import render as _render_licenses
    _render_licenses()

elif selected_page == "12. Kullanım Kılavuzu":
    st.subheader("📖 Kullanım Kılavuzu ve Sıkça Sorulan Sorular")

    st.markdown("""
    ### Adım Adım Analiz Rehberi
    1. **Verinizi Hazırlayın:** Veriniz CSV veya Excel formatında olmalıdır. Her satır bir katılımcıyı, her sütun bir maddeyi temsil etmelidir.
    2. **Veri Yükleme:** Sol menüden 'Veri Yükleme' sayfasına giderek dosyanızı yükleyin ve madde sütunlarını işaretleyin.
    3. **Puanlama:** Çoktan seçmeli bir test ise 'Puanlama' sekmesinden cevap anahtarını tanımlayın ve puanlama butonuna basın.
    4. **Sonuçları İnceleyin:** 'Madde Analizi' ve 'Güvenirlik' sekmelerinde tabloları ve pedagojik tanı bayraklarını değerlendirin.
    5. **Raporu İndirin:** 'Raporlama' sekmesinden APA 7 uyumlu Word belgenizi veya renkli Excel tablonuzu tek tıkla alın.

    ### Kayıp veri analizi ve atama
    Analiz ekranındaki **Kayıp Veri İşlemleri'ne git** bağlantısı aynı veriyle kayıp veri sayfasını açar.
    Önce kimlik ve grup sütunlarını dışarıda bırakarak değişkenlerinizi seçin.
    **Little MCAR** ve **EM ataması** yalnız sürekli değişken ve normal model beyanıyla çalışır;
    Little sonucunun anlamsız olması MCAR'ın kanıtlandığı anlamına gelmez.
    **Regresyon ataması** için sürekli hedefleri ve gözlenen yordayıcıları açıkça seçin.
    Nominal/sıralı kategorilere sayı veya başarı sırası uydurulmaz; kategori koruyan en sık değer işlemi kullanılabilir.
    Tamamen boş satırlar EM ile doldurulmaz. Sonuçları inceleyin; CSV/Excel/ZIP ve akademik raporda yöntem bilgileri korunur.
    Tek atama belirsizliği aktarmaz; çoklu atama ve Rubin birleştirmesi bu kapsamda bulunmaz.

    ### Sonuç etiketleri
    Ekranlar sadeleştirilmiştir. Bağımsız sayısal doğrulaması tamamlanmamış sonuçlar kısa bir etiketle işaretlenir:
    **Deneysel**, **Sınırlı kanıt** veya **Doğrulanmamış (keşifsel)** — bu sonuçları betimsel yorumlayın. Etiket yoksa
    sonuç kayıtlı kapsamda doğrulanmıştır. Doğrulanmamış çıkarımlar (ör. p değeri, güven aralığı) üretilmez.
    Tam kapsam, sınırlılıklar ve köken bilgisi teknik dışa aktarımlarda (Word/Excel/manifest/ZIP) ve depo
    belgelerinde (`docs/UI_TECHNICAL_NOTES.md` ve doğrulama defterleri) yer alır.

    ---
    ### 👨‍🏫 Hazırlayan ve İletişim
    **Doç. Dr. Mehmet Taha Eser**  
    *Eğitimde Ölçme ve Değerlendirme Anabilim Dalı*  
    *PsikoAnaliz — Psikometrik Analiz Platformu*
    """)

    # Translate the complete catalogue key before presentation filters split sentences.
    from ui.i18n import translate as translate_guide
    st.markdown(translate_guide(r"""
    ---
    ### 💻 Teknik Altyapı, Hesaplama Yöntemleri ve Yazılım Kaynakçası

    **Hesaplama altyapısı:** Python, NumPy, SciPy, pandas, statsmodels,
    scikit-learn, Pingouin, Krippendorff, GeneralizIT, RaschPy ve Python mirt.
    Seçilen modüle ve kurulu bileşenlere göre R (TAM, R mirt, lme4)
    çalıştırılabilir. Python mirt ile R mirt ayrı paketlerdir.
    Bağımsız karşılaştırma paketleri her analizde çalıştırılmaz.

    #### Kullanılan Python bileşenleri

    | Bileşen | Uygulamadaki temel görevi |
    |---|---|
    | **Python** | Uygulama ve istatistiksel hesaplama dili |
    | **Streamlit** | Web arayüzü, seçimler ve etkileşimli analiz sayfaları |
    | **pandas** | CSV/Excel veri okuma, veri çerçeveleri, tablo ve dışa aktarma |
    | **NumPy** | Matris işlemleri, varyans, korelasyon ve sayısal hesaplamalar |
    | **SciPy** | İstatistiksel işlevler, optimizasyon ve MTK sayısal integrasyonu |
    | **statsmodels** | Projenin bağımlılık listesinde yer alan istatistik paketi |
    | **Plotly** | Etkileşimli psikometrik grafikler |
    | **openpyxl** | Excel (.xlsx) çalışma kitapları ve biçimlendirme |
    | **python-docx** | Word (.docx) akademik raporlar |
    | **pytest** | Otomatik birim ve regresyon testleri |

    **KTK hesaplamaları:** Madde güçlüğü ve ayırt ediciliği,
    test betimsel istatistikleri, Cronbach alfa, KR-20/KR-21,
    diğer güvenirlik göstergeleri ve çeldirici analizleri proje içindeki
    Python modülleriyle hesaplanır.

    **MTK hesaplamaları:** İkili ve çok kategorili modeller (GRM, PCM,
    GPCM, NRM ve RSM) ayrı analiz yollarında sunulur. Parametre standart
    hataları ve uyum çıktıları modele, yönteme ve hesaplanabilirliğe bağlıdır.
    Python mirt PCM yolunda a=1 ve θ ~ N(0,1) sabittir.
    Otomatik yazılım testleri, bağımsız psikometrik doğrulamanın yerini tutmaz.

    #### Kaynakça (APA 7)

    Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R.,
    Virtanen, P., Cournapeau, D., Wieser, E., Taylor, J., Berg, S.,
    Smith, N. J., Kern, R., Picus, M., Hoyer, S., van Kerkwijk, M. H.,
    Brett, M., Haldane, A., del Río, J. F., Wiebe, M., Peterson, P.,
    ... Oliphant, T. E. (2020). Array programming with NumPy.
    *Nature, 585*, 357–362. https://doi.org/10.1038/s41586-020-2649-2

    McKinney, W. (2010). Data structures for statistical computing in Python.
    In S. van der Walt & J. Millman (Eds.),
    *Proceedings of the 9th Python in Science Conference* (pp. 56–61).
    https://doi.org/10.25080/Majora-92bf1922-00a

    Seabold, S., & Perktold, J. (2010). Statsmodels: Econometric and
    statistical modeling with Python. In S. van der Walt & J. Millman (Eds.),
    *Proceedings of the 9th Python in Science Conference* (pp. 92–96).
    https://doi.org/10.25080/Majora-92bf1922-011

    Sievert, C. (2020). *Interactive web-based data visualization with R,
    plotly, and shiny*. Chapman & Hall/CRC.
    https://doi.org/10.1201/9780429447273

    Virtanen, P., Gommers, R., Oliphant, T. E., Haberland, M., Reddy, T.,
    Cournapeau, D., Burovski, E., Peterson, P., Weckesser, W.,
    Bright, J., van der Walt, S. J., Brett, M., Wilson, J.,
    Millman, K. J., Mayorov, N., Nelson, A. R. J., Jones, E.,
    Kern, R., Larson, E., ... SciPy 1.0 Contributors. (2020).
    SciPy 1.0: Fundamental algorithms for scientific computing in Python.
    *Nature Methods, 17*, 261–272.
    https://doi.org/10.1038/s41592-019-0686-2

    **Çevrim içi teknik belgeler:** [Streamlit](https://docs.streamlit.io/),
    [pandas](https://pandas.pydata.org/docs/),
    [Plotly Python](https://plotly.com/python/),
    [openpyxl](https://openpyxl.readthedocs.io/),
    [python-docx](https://python-docx.readthedocs.io/) ve
    [pytest](https://docs.pytest.org/) resmî belgeleridir.

    **Kaynak kodu:** https://github.com/Tatung40/psikoanaliz
    """))


# =============================================================================
# SAYFA 14: RASCH ANALİZİ (İKİLİ, MML)
# =============================================================================
elif selected_page == "Çok Boyutlu MTK (MIRT)":
    from ui.irt_multidim_view import render as render_multidim
    instrument_code_capture(globals())
    render_multidim(st.session_state.raw_df, st.session_state.item_cols, st.session_state.id_col)

elif selected_page == "MTK: DIF Analiz Merkezi":
    from ui.dif_center_view import render as render_dif_center
    instrument_code_capture(globals())
    from ui.dif_extended_view import render as render_dif_extended
    render_dif_extended(st.session_state.raw_df, st.session_state.item_cols, st.session_state.id_col)
    render_dif_center(st.session_state.raw_df,st.session_state.item_cols,
                      st.session_state.id_col,st.session_state.group_col)

elif selected_page == "MTK: Python mirt DIF":
    from ui.python_mirt_dif_view import render as render_python_mirt_dif
    instrument_code_capture(globals())
    render_python_mirt_dif(st.session_state.raw_df,st.session_state.item_cols,
                           st.session_state.id_col,st.session_state.group_col)

elif selected_page.startswith("MTK: Python mirt "):
    from ui.irt_python_library_view import render as render_python_library
    instrument_code_capture(globals())
    py_model = selected_page.replace("MTK: Python mirt ", "", 1)
    if py_model in ("GRM","PCM","GPCM","NRM"):
        py_data = st.session_state.raw_df if st.session_state.raw_df is not None else st.session_state.scored_df
    else:
        py_data = st.session_state.scored_df if st.session_state.scored_df is not None else st.session_state.raw_df
    if py_data is None:
        st.warning("Önce veri yükleyin.")
    else:
        render_python_library(py_data,st.session_state.item_cols,
                              st.session_state.id_col,st.session_state.group_col,py_model)

elif selected_page == "MTK: Rasch":
    st.subheader("📏 Rasch Analizi — ikili (dikotom) Rasch modeli")
    st.caption(METHOD_NOTE)
    scored = st.session_state.scored_df
    raw = st.session_state.raw_df
    target = scored if scored is not None else raw
    columns = [c for c in st.session_state.item_cols
               if c not in (st.session_state.id_col, st.session_state.group_col)]
    if target is not None and not columns:
        columns = [c for c in target.columns if c not in (st.session_state.id_col, st.session_state.group_col)]
    if target is None:
        st.warning("Önce Veri Yükleme bölümünden 0/1 puanlı bir veri dosyası yükleyin.")
    else:
        usable, screen = screen_items(target, columns)
        excluded = screen[screen["Durum"] != "Uygun"]
        if not excluded.empty:
            st.warning(f"{len(excluded)} sütun Rasch analizine alınmadı (0/1 dışı değer veya sabit yanıt).")
            with st.expander("Madde ön taraması"):
                st.dataframe(screen.round(3), hide_index=True, use_container_width=True)
        if len(usable) < 3:
            st.error("Rasch analizi için en az 3 uygun ikili madde gereklidir.")
        else:
            _missing = int(screen.loc[screen["Durum"] == "Uygun", "Eksik"].sum())
            if _missing:
                from ui.presentation import essential
                st.warning(essential(f"{_missing} eksik yanıt olabilirlikten çıkarıldı (MAR)."))   # data-specific validity condition
            c1, c2 = st.columns(2)
            with c1:
                points = st.select_slider("Gauss–Hermite düğüm sayısı", options=[21, 31, 41, 61],
                                          value=41, key="rasch_points")
                zlim = st.select_slider("|ZSTD| eşiği", options=[1.96, 2.0, 2.5, 3.0], value=2.0,
                                        key="rasch_zstd")
            with c2:
                label = st.selectbox("Kabul edilebilir MNSQ aralığı", list(MNSQ_OPTIONS),
                                     key="rasch_mnsq")
                include_ext = st.checkbox("Uç puanlı kişileri madde uyumuna kat", value=False,
                                          key="rasch_ext")
            st.caption("Bir madde veya kişi yalnızca MNSQ aralık dışında **ve** |ZSTD| eşiği "
                       "aşıldığında 'İnceleme önerilir' olarak işaretlenir (Wright & Linacre, 1994). "
                       "Bu bir karar kuralı değil, inceleme önerisidir.")
            settings = rasch_settings(points, label, zlim, include_ext)
            fp = rasch_fingerprint(target, usable)
            if st.button("▶️ Rasch Analizini Başlat", type="primary", key="rasch_run"):
                try:
                    with st.spinner("Rasch modeli kestiriliyor (MML)…"):
                        result = run_rasch(target, usable, settings)
                    st.session_state.rasch_result = {"fingerprint": fp, "result": result}
                    st.success(f"Rasch analizi tamamlandı ({result['ui_settings']['seconds']:.1f} sn).")
                except Exception as exc:
                    st.session_state.pop("rasch_result", None)
                    st.error(f"Rasch analizi tamamlanamadı: {exc}")
            saved = st.session_state.get("rasch_result") or {}
            rr = saved.get("result") if saved.get("fingerprint") == fp else None
            if rr is not None:
                record_displayed(rr)
            if rr is not None:
                stored = {k: rr["ui_settings"][k] for k in ("points", "mnsq_label", "zstd_limit", "include_extreme")}
                current = {k: settings[k] for k in stored}
                if stored != current:
                    st.info("Gösterilen sonuç farklı ayarlarla üretildi; yeni ayarlar için analizi yeniden başlatın.")
                if not rr["fit"]["converged"]:
                    st.warning("MML kestirimi yakınsama ölçütünü sağlamadı; sonuçlar geçicidir.")
                for note in rr["warnings"]:
                    st.caption("• " + note)
                rel = rr["reliability"].set_index("Gösterge")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Örtük SS (σ)", f"{rr['fit']['sd']:.3f}")
                m2.metric("Kişi güvenirliği", f"{rel['Güvenirlik'].iloc[0]:.3f}")
                m3.metric("Madde güvenirliği", f"{rel['Güvenirlik'].iloc[1]:.3f}"
                          if np.isfinite(rel['Güvenirlik'].iloc[1]) else "—")
                m4.metric("İncelenecek madde", int((rr["items"]["Uyum"] == "İnceleme önerilir").sum()))
                tabs = st.tabs(["📋 Madde parametreleri ve uyum", "👤 Kişi uyumu", "🗺️ Wright haritası",
                                "📐 Güvenirlik ve model özeti", "🧮 Model Uyumu", "🔗 Yerel Bağımsızlık",
                                "⚖️ DIF / Ölçme Değişmezliği"])
                with tabs[0]:
                    st.dataframe(rr["items"].round(3), hide_index=True, use_container_width=True)
                    st.caption("b: madde güçlüğü (logit; örtük ortalama 0). Infit bilgiye ağırlıklı, Outfit "
                               "uç yanıtlara duyarlı ortalama kare uyumdur; beklenen değer 1'dir. "
                               ">1 beklenenden fazla gürültü, <1 aşırı tahmin edilebilirlik gösterir.")
                    download_table_pair(rr["items"], "psikoanaliz_rasch_maddeler", "Rasch Maddeler", "rasch_items_dl")
                with tabs[1]:
                    flagged = misfit_persons(rr)
                    st.write(f"İnceleme önerilen kişi: **{len(flagged)}** / {len(rr['persons'])}")
                    only = st.checkbox("Yalnızca inceleme önerilenleri göster", value=True, key="rasch_only_flagged")
                    st.dataframe((flagged if only else rr["persons"]).round(3), hide_index=True,
                                 use_container_width=True)
                    st.caption("Kişi uyumu WLE ile hesaplanır; uç puanlı kişiler için uyum tanımsızdır. "
                               "Az sayıda maddede ZSTD değerleri kararsızdır.")
                    download_table_pair(rr["persons"], "psikoanaliz_rasch_kisiler", "Rasch Kişiler", "rasch_persons_dl")
                with tabs[2]:
                    st.plotly_chart(wright_map(rr), use_container_width=True)
                    st.caption("Sol: kişi WLE dağılımı; sağ: madde güçlükleri. Aynı logit ölçeğindedir; "
                               "kişi dağılımının madde güçlükleriyle örtüşmesi ölçme duyarlılığını gösterir.")
                with tabs[3]:
                    st.dataframe(rr["reliability"].round(4), hide_index=True, use_container_width=True)
                    st.caption("Kişi güvenirliği model SH ile ve uç puanlılar hariç hesaplanır; "
                               "uyumsuzlukla şişirilmiş (RSEM) hata kullanan yazılımlar (ör. RaschPy) daha "
                               "farklı değer verebilir. Marjinal güvenirlik EAP tabanlıdır.")
                    st.dataframe(rasch_summary(rr), hide_index=True, use_container_width=True)
                # ---- B9: genel uyum, yerel bağımsızlık, DIF (B8 sonucuna bağlı; ayrı oturum anahtarları)
                b8_key = (fp, tuple(sorted(stored.items())))
                with tabs[4]:
                    st.caption("Genel uyum B8 kestirimleri (b, σ, WLE θ) üzerinden yeniden kestirim yapmadan "
                               "hesaplanır. Her istatistiğin sınıfı (çıkarımsal/betimsel) tabloda belirtilir.")
                    strata = st.select_slider("Yetenek tabakası sayısı (WLE çeyreklik dilimleri)",
                                              options=[3, 4, 5, 6, 8, 10], value=5, key="rasch_gf_strata")
                    if st.button("▶️ Model uyumunu hesapla", key="rasch_gf_run"):
                        try:
                            with st.spinner("M2 ve betimsel uyum özetleri hesaplanıyor…"):
                                st.session_state.rasch_gf = {"key": b8_key, "result": run_global_fit(rr, strata)}
                        except Exception as exc:
                            st.session_state.pop("rasch_gf", None)
                            st.error(f"Model uyumu hesaplanamadı: {exc}")
                    saved_gf = st.session_state.get("rasch_gf") or {}
                    gf = saved_gf.get("result") if saved_gf.get("key") == b8_key else None
                    if gf is not None:
                        if gf["ui_settings"]["strata"] != strata:
                            st.info("Gösterilen sonuç farklı tabaka sayısıyla üretildi; yeniden hesaplayın.")
                        st.markdown("**Sınırlı bilgi uyumu (M2)**")
                        st.dataframe(m2_rows(gf), hide_index=True, use_container_width=True)
                        if gf["m2"]["available"]:
                            st.caption("M2 tek ve iki değişkenli marjinallerden hesaplanır (Maydeu-Olivares ve Joe, "
                                       "2006); sd = s − q, s = k + k(k−1)/2, q = k + 1. p değeri asimptotik χ² "
                                       "yaklaşımına dayanır ve küçük örneklemde kalibrasyonu sınırlıdır. RMSEA2 "
                                       "N ile hesaplanır (mirt N−1 kullanır).")
                        st.markdown("**İstatistik sınıflandırması**")
                        st.dataframe(gf["classification"], hide_index=True, use_container_width=True)
                        st.plotly_chart(raw_score_figure(gf), use_container_width=True)
                        st.caption(f"Ham puan karşılaştırması yalnızca eksiksiz yanıtlı {gf['raw_complete_n']} kişiyi "
                                   f"içerir ({gf['raw_incomplete_n']} kişi eksik yanıt nedeniyle dışarıda).")
                        download_table_pair(gf["raw_scores"].round(4), "psikoanaliz_rasch_hampuan",
                                            "Ham puan dağılımı", "rasch_gf_raw_dl")
                        st.markdown("**Madde × yetenek tabakası: gözlenen ve beklenen doğru oranı (betimsel)**")
                        st.dataframe(gf["strata"].round(3), hide_index=True, use_container_width=True)
                        download_table_pair(gf["strata"].round(4), "psikoanaliz_rasch_tabaka",
                                            "Tabaka tablosu", "rasch_gf_strata_dl")
                        st.markdown("**Standart artık özeti (betimsel)**")
                        st.dataframe(pd.DataFrame([gf["residuals"]]).round(4), hide_index=True,
                                     use_container_width=True)
                with tabs[5]:
                    st.caption(Q3_NOTE)
                    q1, q2, q3c = st.columns(3)
                    with q1:
                        q3_person = st.selectbox("Kişi kestirimi", ["WLE", "EAP"], key="rasch_q3_person")
                    with q2:
                        q3_min = st.select_slider("Çift başına en az ortak yanıt", options=[10, 20, 30, 50, 100],
                                                  value=30, key="rasch_q3_min")
                    with q3c:
                        q3_boot = st.select_slider("Parametrik bootstrap tekrar sayısı", options=[0, 50, 100, 200],
                                                   value=0, key="rasch_q3_boot",
                                                   help="Her tekrarda model yeniden kestirilir; 200 tekrar "
                                                        "orta boyutlu veride birkaç dakika sürebilir.")
                    q3_seed = st.number_input("Bootstrap tohum değeri", min_value=0, max_value=2**31 - 1,
                                              value=2026, step=1, key="rasch_q3_seed")
                    q3_settings = {"person_method": q3_person, "min_pairs": int(q3_min),
                                   "bootstrap": int(q3_boot), "seed": int(q3_seed)}
                    if st.button("▶️ Q3 analizini başlat", key="rasch_q3_run"):
                        try:
                            with st.spinner("Q3 artık korelasyonları hesaplanıyor…"):
                                st.session_state.rasch_q3 = {"key": b8_key, "result": run_q3(
                                    target, usable, rr, q3_person, q3_min, q3_boot, q3_seed)}
                        except Exception as exc:
                            st.session_state.pop("rasch_q3", None)
                            st.error(f"Q3 analizi tamamlanamadı: {exc}")
                    saved_q3 = st.session_state.get("rasch_q3") or {}
                    q3r = saved_q3.get("result") if saved_q3.get("key") == b8_key else None
                    if q3r is not None:
                        shown = {k: q3r["ui_settings"][k] for k in q3_settings}
                        if shown != q3_settings:
                            st.info("Gösterilen Q3 sonucu farklı ayarlarla üretildi; yeniden başlatın.")
                        a1, a2, a3 = st.columns(3)
                        a1.metric("Ortalama Q3", f"{q3r['mean_q3']:.3f}")
                        a2.metric("Bağımsızlık altında beklenen ≈ −1/(k−1)", f"{q3r['expected_under_li']:.3f}")
                        a3.metric("Tanımsız çift", q3r["n_undefined"])
                        bs = q3r["bootstrap"]
                        if bs:
                            st.markdown(
                                f"**Parametrik bootstrap** ({bs['used']} geçerli / {bs['replications']} tekrar, "
                                f"tohum {bs['seed']}): gözlenen en büyük düzeltilmiş Q3 = "
                                f"{bs['observed_max_adjusted_q3']:.3f}; yerel bağımsızlık altında %95 / %99 "
                                f"nicelikleri {bs['max_quantile_95']:.3f} / {bs['max_quantile_99']:.3f}; "
                                f"Monte Carlo p (en büyük değer) = {bs['p_max']:.3f}.")
                            st.caption("Bootstrap p değeri tüm çiftlerin en büyüğüne aittir (çoklu karşılaştırmayı "
                                       "hesaba katar); sınırlı tekrar sayısı p değerinin çözünürlüğünü 1/(B+1) ile "
                                       "sınırlar. Çift bazındaki %95 nicelikleri yalnızca betimseldir. Bu bootstrap "
                                       "referansı B9'da yalnızca sınırlı bir simülasyonla incelenmiştir (deneysel).")
                            if bs["failed"]:
                                st.warning(f"{bs['failed']} bootstrap tekrarı yakınsamadı veya kestirilemedi ve "
                                           "dışarıda bırakıldı.")
                        st.plotly_chart(q3_heatmap(q3r), use_container_width=True)
                        st.markdown("**Düzeltilmiş Q3'e göre sıralı madde çiftleri**")
                        st.dataframe(q3r["pairs"].round(4), hide_index=True, use_container_width=True)
                        download_table_pair(q3r["pairs"].round(5), "psikoanaliz_rasch_q3_ciftler", "Q3 çiftleri",
                                            "rasch_q3_dl")
                        if not q3r["fit_converged"]:
                            st.warning("Q3 için yeniden kestirim yakınsamadı; sonuçlar geçicidir.")
                with tabs[6]:
                    st.caption(DIF_NOTE)
                    excluded_cols = set(usable) | {st.session_state.id_col}
                    candidates = group_candidates(target.drop(columns=[c for c in excluded_cols
                                                                       if c in target.columns]), usable)
                    if not candidates:
                        st.info("DIF için 2–20 düzeyli, madde ve kimlik dışı bir grup sütunu bulunamadı.")
                    else:
                        default_g = (candidates.index(st.session_state.group_col)
                                     if st.session_state.group_col in candidates else 0)
                        gcol = st.selectbox("Grup değişkeni", candidates, index=default_g, key="rasch_dif_group")
                        levels = sorted(target[gcol].dropna().unique().tolist(), key=str)
                        d1, d2 = st.columns(2)
                        with d1:
                            ref = st.selectbox("Referans grup", levels, key="rasch_dif_ref")
                        with d2:
                            foc_options = [v for v in levels if v != ref]
                            foc = st.selectbox("Odak grup", foc_options, key="rasch_dif_focal")
                        if len(levels) > 2:
                            st.caption(f"Grup değişkeninde {len(levels)} düzey var; yalnızca seçilen iki grup "
                                       "karşılaştırılır, diğer kişiler bu analizden çıkarılır.")
                        e1, e2, e3 = st.columns(3)
                        with e1:
                            alpha = st.select_slider("FDR düzeyi (BH)", options=[.01, .05, .10], value=.05,
                                                     key="rasch_dif_alpha")
                        with e2:
                            purify = st.checkbox("Yinelemeli çapa arındırması", value=True, key="rasch_dif_purify")
                        with e3:
                            rounds = st.select_slider("En fazla arındırma turu", options=[1, 3, 5, 10], value=10,
                                                      key="rasch_dif_rounds", disabled=not purify)
                        dif_settings = {"group_col": gcol, "reference": ref, "focal": foc, "alpha": float(alpha),
                                        "purify": bool(purify), "max_rounds": int(rounds)}
                        if st.button("▶️ DIF analizini başlat", key="rasch_dif_run"):
                            try:
                                with st.spinner("İki gruplu ortak Rasch modeli kestiriliyor…"):
                                    st.session_state.rasch_dif = {"key": b8_key, "result": run_dif(
                                        target, usable, gcol, ref, foc, alpha, purify, rounds,
                                        points=settings["points"])}
                            except Exception as exc:
                                st.session_state.pop("rasch_dif", None)
                                st.error(f"DIF analizi tamamlanamadı: {exc}")
                        saved_dif = st.session_state.get("rasch_dif") or {}
                        dr = saved_dif.get("result") if saved_dif.get("key") == b8_key else None
                        if dr is not None:
                            shown = {k: dr["ui_settings"][k] for k in dif_settings}
                            if shown != dif_settings:
                                st.info("Gösterilen DIF sonucu farklı grup veya ayarlarla üretildi; yeniden başlatın.")
                            st.markdown(f"**Karşılaştırma:** {dr['focal']} (odak) − {dr['reference']} (referans); "
                                        f"grup değişkeni `{dr['ui_settings']['group_col']}`.")
                            for note in dr["warnings"]:
                                st.warning(note)
                            if not dr["joint"]["converged"]:
                                st.error("Ortak model yakınsamadı; DIF sonuçları yorumlanmamalıdır.")
                            st.dataframe(dif_summary_rows(dr), hide_index=True, use_container_width=True)
                            st.caption("μ_odak, aynı ölçekte grupların ortalama yetenek farkıdır (etki/impact); "
                                       "DIF değildir. Ölçek referans grup ortalaması 0 ile tanımlıdır.")
                            st.plotly_chart(dif_figure(dr), use_container_width=True)
                            st.dataframe(dr["table"].round(4), hide_index=True, use_container_width=True)
                            st.caption("Δ ve SH(Δ) ortak modelin gözlenen bilgi matrisinden; z Wald testi; q "
                                       "Benjamini–Hochberg düzeltilmiş değerdir. Etki sınıfı ETS A/B/C ölçütlerinin "
                                       "logit karşılığıdır (|Δ| 0,426 ve 0,638; D = 2,35·logit) ve yaklaşık bir "
                                       "rehberdir. Her madde, kendisi dışındaki çapa maddeleriyle bağlanmış ayrı bir "
                                       "modelde test edilir; 'Çapa' sütunu son arındırılmış çapa kümesini gösterir. Bu "
                                       "analiz CML tabanlı Andersen olabilirlik oranı testi değildir.")
                            st.markdown("**Arındırma geçmişi**")
                            st.dataframe(dr["history"], hide_index=True, use_container_width=True)
                            download_table_pair(dr["table"].round(5), "psikoanaliz_rasch_dif", "DIF tablosu",
                                                "rasch_dif_dl")
                # Every table shown above, for the current data and settings only (no recomputation).
                st.markdown("#### Rasch rapor paketi")
                current = {name: (st.session_state.get(f"rasch_{name}") or {}) for name in ("gf", "q3", "dif")}
                current = {name: v.get("result") if v.get("key") == b8_key else None for name, v in current.items()}
                from ui.rasch_view import report_bundle as rasch_report_bundle
                # Rebuild the XLSX/ZIP only when one of its exact source result objects changes (identity check;
                # the cache holds references, so ids cannot be recycled). Session-scoped, never shared.
                _src = (rr, current["gf"], current["q3"], current["dif"])
                _cached = st.session_state.get("_rasch_report_bundle")
                if not (_cached and len(_cached["src"]) == 4 and all(a is b for a, b in zip(_cached["src"], _src))):
                    _cached = {"src": _src, "out": rasch_report_bundle(*_src)}
                    st.session_state["_rasch_report_bundle"] = _cached
                bundle_sheets, bundle_xlsx, bundle_zip = _cached["out"]
                st.caption("İçerik: " + ", ".join(bundle_sheets) + ". Model uyumu, Q3 ve DIF yalnız ilgili sekmede "
                           "hesaplandıysa eklenir.")
                pk1, pk2 = st.columns(2)
                pk1.download_button("⬇️ Tüm Rasch tabloları — Excel", bundle_xlsx, "psikoanaliz_rasch_rapor.xlsx",
                                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                    key="rasch_bundle_xlsx", use_container_width=True)
                pk2.download_button("⬇️ Rasch rapor paketi — ZIP", bundle_zip, "psikoanaliz_rasch_rapor.zip",
                                    "application/zip", key="rasch_bundle_zip", use_container_width=True)

# =============================================================================
# SAYFA 13: MADDE TEPKİ KURAMI (MTK / IRT)
# =============================================================================
elif selected_page == "MTK: RSM":
    from ui.irt_rsm_view import render as render_rsm
    instrument_code_capture(globals())
    src = st.session_state.raw_df if st.session_state.raw_df is not None else st.session_state.scored_df
    if src is None: st.warning("Önce 0,1,2,... sıralı puanlı yanıt verisi yükleyin.")
    else: render_rsm(src, list(st.session_state.item_cols), st.session_state.id_col, st.session_state.group_col)
elif selected_page == "MTK: 3PL/4PL Bootstrap DIF":
    from ui.dif34_bootstrap_view import render as render_dif34_boot
    instrument_code_capture(globals())
    src = st.session_state.scored_df if st.session_state.scored_df is not None else st.session_state.raw_df
    if src is None: st.warning("Önce 0/1 puanlanmış yanıt verisi yükleyin.")
    else: render_dif34_boot(src, list(st.session_state.item_cols), st.session_state.id_col, st.session_state.group_col)
elif selected_page == "Genellenebilirlik Kuramı (G ve D Çalışmaları)":
    from ui.generalizability_view import render as render_generalizability
    instrument_code_capture(globals())
    src = st.session_state.raw_df
    if src is None: st.warning("Önce CSV/XLSX verisini Veri Yükleme ekranından yükleyin.")
    else: render_generalizability(src, list(st.session_state.item_cols))
elif selected_page == "MTK: Çok Yüzeyli Rasch (MFRM)":
    from core.mfrm import engine_available as tam_available
    ready, reason = tam_available()
    if not ready:
        st.error("MFRM motoru kullanılamıyor: " + reason)
        from ui.gtheory_runtime import render as show_r_state
        show_r_state("TAM")
    else:
        from ui.mfrm_view import render as render_mfrm
        instrument_code_capture(globals())
        render_mfrm()               # R TAM required, no substitute estimator
elif selected_page == "MTK: RaschPy MFRM (Deneysel)":
    from ui.raschpy_mfrm_view import render as render_raschpy_mfrm
    instrument_code_capture(globals())
    render_raschpy_mfrm()           # independent RaschPy 1.4.0 engine; does not touch the R/TAM page
elif selected_page.startswith("Test Eşitleme: "):
    from ui.equating_view import render as render_equating
    instrument_code_capture(globals())
    render_equating(selected_page)      # own uploads/examples and exports; no prior data load required
elif selected_page == "Puanlayıcı Güvenirliği ve Uyum":
    from ui.rater_reliability_view import render as render_rater_reliability
    instrument_code_capture(globals())
    render_rater_reliability()        # own upload/examples; no prior data load required
elif selected_page in ("Boyutluluk ve Faktör Analizi", "Yerel Bağımsızlık ve Madde Uyumu"):
    from ui import dimensionality_localfit_view as dlv
    instrument_code_capture(globals())
    src = st.session_state.scored_df if st.session_state.scored_df is not None else st.session_state.raw_df
    if src is None: st.warning("Önce puanlanmış yanıt verisi yükleyin.")
    elif selected_page == dlv.PAGE_DIM: dlv.render_dimensionality(src, list(st.session_state.item_cols))
    else: dlv.render_local_fit(src, list(st.session_state.item_cols))
elif selected_page == "MTK: Gözlenen Puan DIF":
    from ui.dif_classical_view import render as render_classical_dif
    instrument_code_capture(globals())
    src = st.session_state.scored_df if st.session_state.scored_df is not None else st.session_state.raw_df
    if src is None: st.warning("Önce puanlanmış yanıt verisi yükleyin.")
    else: render_classical_dif(src, list(st.session_state.item_cols), st.session_state.id_col, st.session_state.group_col)
elif selected_page == "MTK: Çok Kategorili Formel DIF":
    from ui.polytomous_dif_view import render as render_poly_dif
    instrument_code_capture(globals())
    src = st.session_state.raw_df if st.session_state.raw_df is not None else st.session_state.scored_df
    if src is None: st.warning("Önce yanıt verisi yükleyin.")
    else: render_poly_dif(src, st.session_state.item_cols, st.session_state.id_col, st.session_state.group_col)

elif selected_page == "MTK: GRM Formel DIF":
    from ui.grm_dif_view import render as render_grm_dif
    instrument_code_capture(globals())
    src = st.session_state.raw_df if st.session_state.raw_df is not None else st.session_state.scored_df
    if src is None: st.warning("Önce sıralı puan verisi yükleyin.")
    else: render_grm_dif(src, list(st.session_state.item_cols), st.session_state.id_col, st.session_state.group_col)
elif selected_page == "MTK: Çok Kategorili B14":
    from ui.irt_b14_view import render as render_b14
    instrument_code_capture(globals())
    src = st.session_state.raw_df if st.session_state.raw_df is not None else st.session_state.scored_df
    if src is None:
        st.warning("Önce Veri Yükleme bölümünden kategorili yanıt dosyası yükleyin.")
    else:
        render_b14(src, list(st.session_state.item_cols), st.session_state.id_col, st.session_state.group_col)
elif selected_page == "MTK: Çok Modelli DIF Taraması":
    from ui.irt_dif_multimodel_view import render as render_multi_dif
    instrument_code_capture(globals())
    dif_source=st.session_state.scored_df if st.session_state.scored_df is not None else st.session_state.raw_df
    if dif_source is None:st.warning("Önce veri yükleyin.")
    else:render_multi_dif(dif_source,list(st.session_state.item_cols),st.session_state.id_col,st.session_state.group_col)
elif selected_page == "KTK: Çift Motor Rapor":
    from ui.ctt_dual_report_view import render as render_ctt_dual
    instrument_code_capture(globals())
    src=st.session_state.scored_df if st.session_state.scored_df is not None else st.session_state.raw_df
    if src is None:st.warning("Önce puanlanmış veri yükleyin.")
    else:render_ctt_dual(src,list(st.session_state.item_cols),st.session_state.id_col,st.session_state.group_col)
elif selected_page == "MTK: Varsayım Denetimi":
    from ui.irt_assumptions_view import render as render_irt_assumptions
    instrument_code_capture(globals())
    src = st.session_state.raw_df if st.session_state.raw_df is not None else st.session_state.scored_df
    if src is None:
        st.warning("Önce yanıt verilerini yükleyin.")
    else:
        render_irt_assumptions(src, list(st.session_state.item_cols), st.session_state.id_col, st.session_state.group_col)
elif selected_page in ("MTK: 1PL", "MTK: 2PL", "MTK: 3PL", "MTK: 4PL", "MTK: Karşılaştırma"):
    st.subheader("🧪 Madde Tepki Kuramı — 1PL, 2PL, 3PL, 4PL")
    st.caption("Tek boyutlu ikili MTK | Marjinal maksimum olabilirlik (EM) | "
               "N(0,1) örtük özellik dağılımı | EAP yetenek kestirimi")
    st.info("1PL: Sabit a=1 (Rasch benzeri). 2PL: a,b; 3PL: a,b,c; "
            "4PL: a,b,c,d. MTK analizi için yalnızca 0/1 puanlı, "
            "eksiksiz madde yanıtları kullanılmalıdır.")
    # Hazır 0/1 veride puanlama adımını zorunlu tutma.
    scored = st.session_state.scored_df
    raw = st.session_state.raw_df
    target = scored if scored is not None else raw
    columns = [c for c in st.session_state.item_cols
               if c not in (st.session_state.id_col, st.session_state.group_col)]
    if target is not None and not columns:
        columns = [c for c in target.columns if c not in
                   (st.session_state.id_col, st.session_state.group_col)
                   and pd.to_numeric(target[c], errors="coerce").notna().all()
                   and pd.to_numeric(target[c], errors="coerce").isin([0, 1]).all()]
    if target is None:
        st.warning("Önce Veri Yükleme bölümünden bir veri dosyası yükleyin. "
                   "0/1 olarak puanlanmış veriler için ayrıca puanlama gerekmez.")
    elif not columns:
        st.warning("MTK için madde sütunu seçilmemiş. Veri Yükleme bölümünden maddeleri seçin.")
    else:
        # Tüm ikili MTK modelleri aynı veri ön kontrolünü kullanır.
        # ID/grup sütunları ve uç güçlükteki maddeler, kullanıcıya gösterilerek ayıklanır.
        candidate_columns = [col for col in columns
                             if col not in (st.session_state.id_col, st.session_state.group_col)]
        raw_irt = target.loc[:, candidate_columns].apply(pd.to_numeric, errors="coerce")
        diagnostics = pd.DataFrame({
            "Madde": candidate_columns,
            "Ortalama (p)": raw_irt.mean(axis=0).to_numpy(),
            "Sayısal olmayan": 0,
            "0/1 dışında": (~raw_irt.isin([0, 1]) & raw_irt.notna()).sum(axis=0).to_numpy()
        })
        # Missingness is not an item defect: such items stay in the matrix and go to the missing-data advisor
        # (no silent item deletion); only non-numeric entries count as unsuitable here.
        nonnumeric = target.loc[:, candidate_columns].notna() & raw_irt.isna()
        diagnostics["Sayısal olmayan"] = nonnumeric.sum(axis=0).to_numpy()
        diagnostics.insert(3, "Kayıp (boş hücre)", target.loc[:, candidate_columns].isna().sum(axis=0).to_numpy())
        problematic = diagnostics[
            (diagnostics["Ortalama (p)"] <= .01) |
            (diagnostics["Ortalama (p)"] >= .99) |
            (diagnostics["Sayısal olmayan"] > 0) |
            (diagnostics["0/1 dışında"] > 0)
        ]["Madde"].tolist()
        if problematic:
            st.warning(f"MTK için uygun olmayan {len(problematic)} sütun tespit edildi. "
                       "Aşağıdaki tabloda gerekçeleri gösterilmektedir.")
            st.dataframe(diagnostics[diagnostics["Madde"].isin(problematic)].round(4),
                         hide_index=True, use_container_width=True)
            with st.expander("Neden dışlanıyor? Her uyarı ne demek ve nasıl düzeltilir?"):
                st.markdown(
                    "**Ortalama (p) ≤ 0,01 veya ≥ 0,99:** Maddeyi neredeyse "
                    "herkes yanlış ya da doğru yanıtlamış. Bu uç oranlar "
                    "özellikle ayırt edicilik ve asimptot kestirimlerini "
                    "kararsızlaştırabilir. **Öneri:** Kodlamayı, cevap anahtarını, "
                    "örneklem düzeyini ve maddenin içeriğini kontrol edin. "
                    "0,01–0,99 aralığı burada kullanılan yazılım filtresidir; "
                    "evrensel madde silme kuralı değildir.\n\n"
                    "**Sayısal olmayan:** Sayıya dönüştürülemeyen yanıt "
                    "(örneğin ham A/B/C/D) vardır. **Öneri:** önce cevap anahtarıyla "
                    "puanlama yapın. Boş hücreler (kayıp yanıtlar) maddeyi dışlatmaz; "
                    "kayıp veri danışmanı uygun yöntemi önerir.\n\n"
                    "**0/1 dışında:** Sayısal ama ikili olmayan değerler "
                    "(örneğin 2, 3, 4, 5) bulunuyor. **Öneri:** Likert verisine "
                    "ikili model uygulamayın; uygun veri türünü ve modelini "
                    "seçin.\n\n"
                    "**Dışlama neyi değiştirir?** Analizde madde sayısı ve "
                    "toplam puan tanımı değişir; diğer modellerle karşılaştırma "
                    "yaparken aynı madde matrisini kullanın. Kaynak dosyanız "
                    "değiştirilmez.")
        if len(candidate_columns) != len(columns):
            st.info("Kimlik ve grup değişkenleri MTK madde matrisinden çıkarıldı.")
        use_valid_only = st.checkbox(
            "MTK için uygun olmayan maddeleri yalnızca bu analizde otomatik dışla",
            value=True, key="irt_filter_bad_items")
        irt_columns = [col for col in candidate_columns if col not in problematic
                       ] if use_valid_only else candidate_columns
        if len(irt_columns) < 3:
            st.error("MTK analizi için en az 3 uygun ikili madde gerekli. "
                     "Veri Yükleme bölümünde madde sütunlarını kontrol edin.")
            stop_page()
        if problematic and use_valid_only:
            st.info(f"MTK analizine {len(irt_columns)} madde alınacak; "
                    f"{len(problematic)} sütun dışarıda bırakılacak. "
                    "Asıl veri dosyanız değiştirilmez.")
        from ui.missing_advisor_view import panel as missing_panel
        missing_panel(selected_page, target, irt_columns, key="missing_advisor_irt")
        model = selected_page.replace("MTK: ", "")
        if model == "Karşılaştırma":
            st.subheader("📊 Model Karşılaştırması")
            from core.irt_model_comparison import MODELS, SOLVER, comparison_table, interpretation, summarize_fit
            data = target.loc[:, irt_columns].apply(pd.to_numeric, errors="coerce")
            st.caption("1PL (a = 1), 2PL, 3PL ve 4PL aynı 0/1 matris üzerinde Python mirt marjinal ML (EM) ile "
                       f"kestirilir; N(0,1) örtük dağılım, {SOLVER['n_quadpts']} Gauss–Hermite düğümü, "
                       f"tol = {SOLVER['tol']:g}. MAP amaç fonksiyonu AIC/BIC karşılaştırmasına katılmaz.")
            if data.isna().any().any():
                st.error("Eksik yanıt bulunduğu için karşılaştırma yapılamaz; eksik veriler sıfıra çevrilmez.")
                stop_page()
            key = (tuple(irt_columns), data.shape, int(pd.util.hash_pandas_object(data, index=True).sum()),
                   tuple(sorted(SOLVER.items())))
            saved = st.session_state.get("irt_model_comparison")
            if saved is not None and saved.get("key") != key:
                st.session_state.pop("irt_model_comparison", None); saved = None
                st.info("Veri veya madde seçimi değişti; önceki karşılaştırma geçersizleştirildi.")
            if st.button("▶️ Model Karşılaştırması", type="primary", key="irt_compare_run"):
                history = st.session_state.get("python_mirt_experimental_results", {})
                same = (tuple(irt_columns), data.shape, key[2], "ML", tuple(sorted(SOLVER.items())))
                rows, progress = [], st.progress(0., text="Model parametreleri kestiriliyor…")
                for i, m in enumerate(MODELS):
                    progress.progress(i / len(MODELS), text=f"{m} modelinin parametreleri kestiriliyor…")
                    entry = history.get(m)
                    fit = entry["fit"].fit if entry is not None and tuple(entry["fingerprint"]) == same else None
                    if fit is None:
                        try:
                            fit = record_public_call("core.irt_python_mirt_adapter", "fit_python_mirt", data.to_numpy(), model=m, estimation="ML", **SOLVER).fit
                        except Exception as exc:
                            row = summarize_fit(m, None, len(data)); row["reason"] = f"kestirim başarısız: {exc}"[:160]
                            rows.append(row); continue
                    rows.append(summarize_fit(m, fit, len(data)))
                progress.progress(1., text="Tamamlandı.")
                st.session_state.irt_model_comparison = dict(key=key, rows=rows)
                saved = st.session_state.irt_model_comparison
            if saved is None:
                st.info("Dört modeli aynı veriyle kestirmek ve karşılaştırmak için düğmeye basın.")
            else:
                table = comparison_table(saved["rows"])
                st.dataframe(table, hide_index=True, use_container_width=True)
                st.markdown("#### Model Seçiminin Değerlendirilmesi")
                st.markdown(interpretation(saved["rows"]))
                download_table_pair(table, "psikoanaliz_mtk_model_karsilastirma",
                                    "Model Karşılaştırması", "irt_comparison")
            stop_page()
        # SPSS/Xcalibre-style left settings, right output surface.
        # Selection changes only presentation, never silently recalibrates.
        with st.sidebar.expander("⚙️ MTK model seçimi", expanded=True):
            selected_model = st.radio(
                "İki kategorili MTK modeli", ["1PL", "2PL", "3PL", "4PL"],
                index=("1PL", "2PL", "3PL", "4PL").index(model),
                key=f"model_radio_{model}", horizontal=False)
            if selected_model != model:
                st.session_state.nav_page = f"MTK: {selected_model}"
                st.rerun()
            st.caption("Etkin kestirim motoru: Python mirt 1.2.0. "
                       "Sayısal çözücü ayarları doğrudan kütüphaneye aktarılır.")
        from ui.irt_solver_controls import solver_controls
        instrument_code_capture(globals())
        with st.sidebar:
            solver_options=solver_controls(f"py_mirt_solver_{model}", n_quadpts=61,
                                           **(dict(tol=1e-10, max_iter=50000) if model == "4PL" else {}))
        from core.irt_binary_usage_policy import evidence_note
        _level, _note = evidence_note(model)
        (st.info if _level == "info" else st.warning)("Etkin iki kategorili MTK motoru: Python mirt. " + _note)
        estimation = "ML"
        if model in ("3PL", "4PL"):
            with st.sidebar.expander("🎯 3PL/4PL kestirim yöntemi", expanded=True):
                estimation = st.radio(
                    "Kestirim", ["MAP", "ML"], index=0, key=f"py_mirt_estimation_{model}",
                    format_func=lambda v: ("MAP — mirt varsayılan önselleri (önerilen)" if v == "MAP"
                                           else "ML — önselsiz marjinal olabilirlik"))
                st.caption("MAP önselleri: a~LogN(0,0,5), b~N(0,2), c~Beta(2,8)"
                           + (", d~Beta(8,2)" if model == "4PL" else "")
                           + ". Kütüphane varsayılanıdır; sonuçlara göre ayarlanmadı. MAP altında logLik/AIC/BIC "
                             "önselsiz ML ölçütleri değildir.")
            from ui.irt_solver_controls import effective_solver
            solver_options = effective_solver(model, estimation, solver_options)   # 4PL: D4 setting for MAP only
            from core.irt_binary_usage_policy import usage_status
            policy_status, policy_message = usage_status(model, estimation, len(target), len(irt_columns))
            # Scope/validity limitation for the current design: a concise warning, not an application error.
            if policy_status != "supported":
                st.warning("Bilimsel kullanım sınırı: " + policy_message)
        # Library-backed binary IRT results remain separate from unvalidated
        # legacy research reports and their inferential diagnostics.
        # Library calibration controls live in the left settings panel; output stays right.
        with st.sidebar.expander("📐 Grafik ölçeği", expanded=False):
            theta_min, theta_max = st.slider(
                "Yetenek (θ) aralığı", min_value=-6.0, max_value=6.0,
                value=(-4.0, 4.0), step=0.5,
                key=f"py_mirt_theta_range_{model}")
            theta_count = st.select_slider(
                "Grafik noktası", options=[81, 161, 321, 641],
                value=161, key=f"py_mirt_theta_points_{model}")
        with st.sidebar.expander("📈 Eğri madde seçimi", expanded=False):
            st.selectbox("ICC / IIF için madde", list(irt_columns),
                         key=f"py_mirt_curve_item_{model}")
        with st.sidebar.expander("⚙️ MTK rapor ayarları", expanded=True):
            st.caption(f"Etkin model: {model} | Motor: Python mirt")
            report_params = st.checkbox("Madde parametreleri", value=True,
                                        key=f"py_mirt_show_params_{model}")
            report_icc = st.checkbox("ICC — karakteristik eğriler", value=True,
                                     key=f"py_mirt_show_icc_{model}")
            report_iif = st.checkbox("IIF — madde bilgi eğrileri", value=True,
                                     key=f"py_mirt_show_iif_{model}")
            report_tif = st.checkbox("TIF — test bilgi fonksiyonu", value=True,
                                     key=f"py_mirt_show_tif_{model}")
            report_diagnostics = st.checkbox("Kestirim tanıları (AIC/BIC)", value=True,
                                             key=f"py_mirt_show_diagnostics_{model}")
            st.caption("Bu kutucuklar yalnızca sağdaki rapor görünümünü değiştirir; "
                       "model yeniden kestirilmez.")
        with st.sidebar.expander("▶ MTK analizini çalıştır", expanded=True):
            st.caption("İkili MTK kestirimi Python mirt 1.2.0 ile yapılır; çıkarımsal "
                       "raporlama bilimsel kullanım sınırlarıyla birlikte sunulur.")
            if st.button("▶️ Python mirt ile analiz", key=f"py_mirt_run_{model}"):
                try:
                    from core.irt_python_mirt_adapter import fit_python_mirt
                    external_data = target.loc[:, irt_columns].apply(
                        pd.to_numeric, errors="raise")
                    # Transparent calibration preflight: never hide dropped responses.
                    st.caption(
                        f"Ön kontrol: {external_data.shape[0]} kişi × "
                        f"{external_data.shape[1]} madde; "
                        f"eksik yanıt: {int(external_data.isna().sum().sum())}."
                    )
                    fingerprint_external = (
                        tuple(irt_columns), external_data.shape,
                        int(pd.util.hash_pandas_object(external_data, index=True).sum()), estimation, tuple(sorted(solver_options.items())))
                    with st.spinner("Deneysel Python mirt kestirimi hesaplanıyor…"):
                        missing_count = int(external_data.isna().sum().sum())
                        if missing_count:
                            raise ValueError(
                                f"{missing_count} eksik yanıt bulundu. Python mirt adaptörü "
                                "eksik yanıtları henüz desteklemiyor; otomatik sıfıra "
                                "dönüştürme veya örtük atama yapılmadı. Eksik veri "
                                "analizi sekmesinde uygun yöntemi değerlendirin."
                            )
                        external_fit = record_public_call("core.irt_python_mirt_adapter", "fit_python_mirt",
                            external_data.to_numpy(), model=model, estimation=estimation,
                            **solver_options, n_categories=(int(external_data.to_numpy().max()) + 1)
                            if model in ("GRM", "PCM", "GPCM", "NRM") else None)
                    if "python_mirt_experimental_results" not in st.session_state:
                        st.session_state.python_mirt_experimental_results = {}
                    st.session_state.python_mirt_experimental_results[model] = {
                        "fingerprint": fingerprint_external,
                        "fit": external_fit,
                    }
                    st.success("Python mirt analizi tamamlandı. Çıktılar ayrı kaydedildi.")
                except Exception as exc:
                    st.session_state.get("python_mirt_experimental_results", {}).pop(model, None)
                    st.error(f"Python mirt çalıştırılamadı: {exc}")
        previous_external = st.session_state.get("python_mirt_experimental_results", {}).get(model)
        if previous_external is not None:
            current_external_data = target.loc[:, irt_columns]
            current_external_fingerprint = (
                tuple(irt_columns), current_external_data.shape,
                int(pd.util.hash_pandas_object(current_external_data, index=True).sum()), estimation, tuple(sorted(solver_options.items())))
            if previous_external["fingerprint"] == current_external_fingerprint:
                external_fit = previous_external["fit"]
                record_displayed(external_fit)
                st.caption(f"Motor: {external_fit.engine} | Model: {external_fit.model} "
                           f"| N: {external_fit.n_persons} | Madde: {external_fit.n_items}")
                st.info("Aşağıdaki özet, Python mirt kütüphanesinin doğrudan ürettiği çıktıdır.")
                # Fit diagnostics are read directly from the external library,
                # never recomputed from the retired native engine.
                from core.irt_library_diagnostics import library_fit_diagnostics
                library_fit = external_fit.fit
                diag = library_fit_diagnostics(library_fit)
                diagnostics = {
                    "Yakınsama": diag["converged"],
                    "Yineleme": diag["iterations"],
                    "Log-olabilirlik": diag["log_likelihood"],
                    "AIC": diag["aic"],
                    "BIC": diag["bic"],
                    "Serbest parametre": diag["n_parameters"],
                    "Gözlem": diag["n_observations"],
                }
                if model in ("3PL", "4PL") and estimation == "MAP":
                    diagnostics["Uyum ölçütü yorumu"] = "MAP noktasında; klasik ML maksimumu/model seçimi değildir"
                    diagnostics["Klasik ML model seçimi"] = "KAPALI (MAP)"
                if report_diagnostics:
                    st.markdown("#### Python mirt — kestirim tanıları")
                    diagnostic_table = pd.DataFrame([diagnostics])
                    st.dataframe(diagnostic_table, hide_index=True, use_container_width=True)
                    st.download_button(
                        "Kestirim tanılarını CSV indir",
                        data=diagnostic_table.to_csv(index=False).encode("utf-8-sig"),
                        file_name=f"python_mirt_{model}_diagnostics.csv",
                        mime="text/csv", key=f"py_mirt_diagnostics_csv_{model}")
                if not library_fit.converged:
                    st.error(
                        "Python mirt yakınsamadı. Parametreler ve model "
                        "karşılaştırmaları kesin sonuç olarak yorumlanmamalıdır."
                    )
                if model in ("1PL", "2PL", "3PL", "4PL"):
                    try:
                        from core.irt_python_mirt_parameters import python_mirt_binary_parameters
                        from core.irt_library_parameter_mapping import curves_from_normalized_table
                        import plotly.graph_objects as go
                        item_table = python_mirt_binary_parameters(
                            library_fit, model=model, item_names=irt_columns)
                        if model in ("3PL", "4PL"):
                            # Python mirt 1.2.0 EM box: a [0.1, 5], b [-6, 6], c [0, 0.5], d [0.5, 1].
                            _box = {"a": (0.1, 5.0), "b": (-6.0, 6.0), "c": (0.0, 0.5), "d": (0.5, 1.0)}
                            _free = "abc" + ("d" if model == "4PL" else "")
                            item_table["Sınırdaki parametre"] = [
                                ", ".join(q for q in _free if min(abs(row[q] - _box[q][0]), abs(_box[q][1] - row[q])) <= 1e-3) or "—"
                                for _, row in item_table.iterrows()]
                            item_table["Kestirim"] = estimation
                            item_table["Kullanım durumu"] = policy_status
                            if (item_table["Sınırdaki parametre"] != "—").any():
                                st.warning("Bazı parametreler kütüphanenin kestirim sınırında; bu değerler "
                                           "zayıf tanımlanmış sınır kestirimleridir ve SH/GA yorumlanamaz.")
                        if report_params:
                            st.markdown("#### Python mirt — madde parametreleri")
                            st.dataframe(item_table, hide_index=True, use_container_width=True)
                        csv_col, excel_col = st.columns(2)
                        with csv_col:
                            st.download_button(
                                "Madde parametreleri — CSV",
                                data=item_table.to_csv(index=False).encode("utf-8-sig"),
                                file_name=f"python_mirt_{model}_parameters.csv",
                                mime="text/csv", key=f"py_mirt_params_csv_{model}")
                        with excel_col:
                            import io as _io
                            _excel_bytes = _io.BytesIO()
                            with pd.ExcelWriter(_excel_bytes, engine="openpyxl") as _writer:
                                item_table.to_excel(_writer, index=False, sheet_name="Madde Parametreleri")
                            st.download_button(
                                "Madde parametreleri — Excel",
                                data=_excel_bytes.getvalue(),
                                file_name=f"python_mirt_{model}_parameters.xlsx",
                                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                key=f"py_mirt_params_xlsx_{model}")
                        theta_grid = np.linspace(theta_min, theta_max, theta_count)
                        curve_data = curves_from_normalized_table(item_table[["Madde", "a", "b", "c", "d"]], theta_grid)
                        if report_icc or report_iif or report_tif:
                            with st.expander("📦 Tüm eğri verilerini indir", expanded=False):
                                all_curves = pd.DataFrame({"theta": theta_grid})
                                for curve_key, prefix in (("probability", "ICC"),
                                                          ("information", "IIF")):
                                    if (curve_key == "probability" and report_icc) or (
                                        curve_key == "information" and report_iif):
                                        for j, item_name in enumerate(irt_columns):
                                            all_curves[f"{prefix}_{item_name}"] = curve_data[curve_key][:, j]
                                if report_tif:
                                    all_curves["TIF"] = curve_data["test_information"]
                                    all_curves["SEM_theta"] = np.where(
                                        curve_data["test_information"] > 0,
                                        1 / np.sqrt(np.maximum(curve_data["test_information"], 1e-300)),
                                        np.nan)
                                st.download_button(
                                    "Tüm maddeler ve test — CSV",
                                    data=all_curves.to_csv(index=False).encode("utf-8-sig"),
                                    file_name=f"python_mirt_{model}_all_curves.csv",
                                    mime="text/csv", key=f"py_mirt_all_curves_{model}")
                        if report_icc or report_iif:
                            selected_item = st.session_state.get(
                                f"py_mirt_curve_item_{model}", list(irt_columns)[0])
                            if selected_item not in irt_columns:
                                selected_item = list(irt_columns)[0]
                            idx = list(irt_columns).index(selected_item)
                        else:
                            idx = 0
                            selected_item = list(irt_columns)[0]
                        for title, key, ylabel in (
                            *((("ICC — Madde Karakteristik Eğrisi", "probability", "P(θ)"),) if report_icc else ()),
                            *((("IIF — Madde Bilgi Fonksiyonu", "information", "I(θ)"),) if report_iif else ())):
                            fig = go.Figure()
                            fig.add_scatter(x=theta_grid, y=curve_data[key][:, idx],
                                            mode="lines", name=str(selected_item))
                            fig.update_layout(title=title, xaxis_title="θ",
                                              yaxis_title=ylabel)
                            st.plotly_chart(fig, use_container_width=True)
                            export_curve = pd.DataFrame({
                                "theta": theta_grid,
                                str(selected_item): curve_data[key][:, idx],
                            })
                            st.download_button(
                                f"{key.upper()} eğri verisini CSV indir",
                                data=export_curve.to_csv(index=False).encode("utf-8-sig"),
                                file_name=f"python_mirt_{model}_{key}_{selected_item}.csv",
                                mime="text/csv",
                                key=f"py_mirt_curve_csv_{model}_{key}")
                        if report_tif:
                            tif = go.Figure()
                            tif.add_scatter(x=theta_grid, y=curve_data["test_information"],
                                            mode="lines", name="TIF")
                            tif.update_layout(title="Test Bilgi Fonksiyonu",
                                              xaxis_title="θ", yaxis_title="I(θ)")
                            st.plotly_chart(tif, use_container_width=True)
                            conditional_sem = np.where(
                                curve_data["test_information"] > 0,
                                1 / np.sqrt(np.maximum(curve_data["test_information"], 1e-300)),
                                np.nan)
                            sem_fig = go.Figure()
                            sem_fig.add_scatter(x=theta_grid, y=conditional_sem,
                                                mode="lines", name="SEM(θ)")
                            sem_fig.update_layout(
                                title="Koşullu Ölçmenin Standart Hatası",
                                xaxis_title="θ", yaxis_title="SEM(θ)")
                            st.plotly_chart(sem_fig, use_container_width=True)
                            tif_table = pd.DataFrame({
                                "theta": theta_grid,
                                "test_information": curve_data["test_information"],
                                "conditional_sem": conditional_sem,
                            })
                            st.download_button(
                                "Test bilgi fonksiyonunu CSV indir",
                                data=tif_table.to_csv(index=False).encode("utf-8-sig"),
                                file_name=f"python_mirt_{model}_tif.csv",
                                mime="text/csv", key=f"py_mirt_tif_csv_{model}")
                        st.caption("ICC/IIF/TIF: Python mirt katsayılarından "
                                   "bağımsız analitik eğriler. Parametre kurtarma "
                                   "ve R mirt eşdeğerliği henüz sertifikalı değildir.")
                    except (ValueError, TypeError, AttributeError) as mapping_error:
                        st.error(f"Python mirt madde parametresi/eğri eşleştirme hatası: {mapping_error}")
                with st.expander("Python mirt — kütüphane kestirim özeti"):
                    try:
                        raw_summary = external_fit.fit.summary()
                        st.text(str(raw_summary)[:15000])
                        import importlib.metadata
                        try:
                            mirt_version = importlib.metadata.version("mirt")
                        except importlib.metadata.PackageNotFoundError:
                            mirt_version = "unknown"
                        st.caption(f"Kaynak: Python mirt v{mirt_version}; model: {model}; "
                                   "kestirim: kütüphane ham özeti. Parametre "
                                   "metriği veya çıkarımsal doğrulama iddiası yok.")
                        st.download_button(
                            "Ham kestirim özetini TXT olarak indir",
                            data=(f"Engine: Python mirt {mirt_version}\\n"
                                  f"Model: {model}\\n"
                                  "Status: library output; no cross-engine equivalence certified\\n\\n"
                                  +str(raw_summary)),
                            file_name=f"mirt_{model}_raw_summary.txt",
                            mime="text/plain",
                            key=f"mirt_raw_download_{model}",
                        )
                    except Exception as summary_error:
                        st.warning(f"Bu motor için okunabilir özet alınamadı: {summary_error}")
                st.caption("Parametre dönüşümü ve SH henüz bağımsız eşleştirmeden geçmediği için "
                           "resmî analiz sonuçlarına eklenmez; AIC/BIC karşılaştırması "
                           "'MTK: Karşılaştırma' sayfasında betimsel olarak sunulur.")
                # Place the download after all fitted Python mirt results, not between diagnostics.
                st.divider()
                st.markdown("### 📄 Akademik Word raporu")
                if model == "2PL":
                    try:
                        from reports.irt_2pl_academic_docx import export_2pl_docx
                        academic_word = export_2pl_docx(external_fit, irt_columns)
                        st.download_button(
                            "Akademik 2PL raporu — Word",
                            data=academic_word,
                            file_name="python_mirt_2pl_akademik_rapor.docx",
                            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                            key="py_mirt_2pl_academic_word")
                    except Exception as exc:
                        st.error(f"Akademik 2PL Word raporu hazırlanamadı: {type(exc).__name__}: {exc}")
            else:
                st.info("Veri veya madde seçimi değişti; eski sonuç gösterilmiyor.")


else:
    # Unknown page name (e.g. an outdated URL): fall back to the home page explicitly.
    st.session_state.nav_page = "1. Ana Sayfa"
    st.rerun()

# Common syntax panel records only calls actually executed with current inputs.
end_page_code_capture()
