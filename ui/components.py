"""
PsikoAnaliz — Kullanıcı Arayüzü Bileşenleri (ui/components.py)
Akademik başlık, metrik kartları, bildirim kutuları, özel CSS ve görsel düzenleyiciler.
Geliştirici: Doç. Dr. Mehmet Taha Eser
"""

import streamlit as st
from typing import Dict, List, Optional, Any


def inject_custom_css():
    """Apply the shared stylesheet (ui/design.css)."""
    from ui.design import inject_css
    inject_css()


def render_metric_card(label: str, value: Any, sub_text: str = "", delta: Optional[str] = None):
    """
    Stillendirilmiş tek bir metrik kartı çizer.
    """
    delta_html = f'<div style="color: #10B981; font-size: 0.8rem; font-weight: 600;">{delta}</div>' if delta else ''
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-sub">{sub_text}</div>
        {delta_html}
    </div>
    """, unsafe_allow_html=True)


def render_apa_table_header(table_number: int, title: str, note: Optional[str] = None):
    """
    APA 7 formatında tablo numarası ve başlığı oluşturur.
    """
    st.markdown(f"""
    <div style="margin-top: 1.5rem; margin-bottom: 0.5rem;">
        <div style="font-weight: 700; font-size: 1rem; color: #0F172A;">Tablo {table_number}</div>
        <div style="font-style: italic; font-size: 0.95rem; color: #334155;">{title}</div>
    </div>
    """, unsafe_allow_html=True)


def render_apa_table_footer(note: str):
    """
    APA 7 formatında tablo altı açıklama notu (Not.) oluşturur.
    """
    st.markdown(f"""
    <div style="font-size: 0.82rem; color: #64748B; margin-top: 0.4rem; margin-bottom: 1.5rem; line-height: 1.4;">
        <em>Not.</em> {note}
    </div>
    """, unsafe_allow_html=True)
