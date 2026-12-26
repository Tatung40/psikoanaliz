"""Opt-in person-score controls shared by the ordinal, nominal and RSM pages. Everything is off by default."""
import streamlit as st

from ui.presentation import essential


def controls(model, method, partial, key):
    """Keyword options for the scorer: the mask declaration and the mode check, only those the reader switched on."""
    chosen = {}
    if method == "EAPsum" and partial and model in ("GRM", "PCM", "GPCM", "RSM"):
        if st.checkbox("Eksik yanıt deseninin yeteneğe bağlı olmadığını beyan ediyorum", key="mask_declared_" + key):
            chosen["mask_declared"] = True
            st.caption(essential("Aynı gözlenen toplam puanda, hangi maddelerin eksik olduğu yeteneğe bağlı olmamalıdır. Bu koşul veriden sınanamaz. "
                                 "SH sütunu sonsal standart sapmadır, örnekleme standart hatası değildir."))
    if (method == "MLE" and model in ("GRM", "PCM", "GPCM", "NRM", "RSM")) or (method == "WLE" and model in ("PCM", "GPCM", "NRM", "RSM")):
        if st.checkbox("Kişi çözümünün varlığını ve tekliğini denetle", key="person_modes_" + key):
            chosen["modes"] = True
            st.caption(essential("Puanlar değişmez. Denetim sütunları tabloya ve dosyalara eklenir. Madde parametreleri bilinen kabul edilir. Güven aralığı üretilmez."))
    return chosen
