"""Opt-in person-score controls shared by the ordinal, nominal and RSM pages. Everything is off by default."""
import streamlit as st

from ui.presentation import essential


# m is a fixed set of items. Its total is defined for everyone, whether or not that form was answered. A condition on "the observed total"
# alone would also describe a form picked by looking at the answers, for which the score is wrong (validation/masked_eapsum/README.md).
MASK_DECLARED = "Yanıtlanan form önceden sabit ya da aynı formun toplam puanı biliniyorken formun seçimi yeteneğe bağlı değil (kullanıcı beyanı)"


def replaced_note(people):
    """Say on the page and in the reports how many EAP scores the exact integral replaced; the method column alone may be hidden."""
    from core.irt_exact_eap import METHOD
    n = int((people["Yöntem"] == METHOD).sum()) if "Yöntem" in people else 0
    if n:
        st.caption(essential(f"{n} kişinin EAP puanı tabansız yamuk kuralıyla hesaplandı; sabit düğümlü değer 1e-6'dan fazla sapıyordu."))


def controls(model, method, partial, key):
    """Keyword options for the scorer: the mask declaration and the mode check, only those the reader switched on."""
    chosen = {}
    if method == "EAPsum" and partial and model in ("GRM", "PCM", "GPCM", "RSM"):
        if st.checkbox("Yanıtlanan madde formunun önceden sabit olduğunu ya da aynı formun toplam puanı biliniyorken seçiminin yeteneğe bağlı olmadığını beyan ediyorum", key="mask_declared_" + key):
            chosen["mask_declared"] = True
            st.caption(essential("Koşul: Her sabit form m için P(yanıtlanan form = m | θ, m formunun toplamı) θ'ya göre sabittir. Yanıtlara bakılarak seçilen "
                                 "maddeler (örneğin iki yanıttan büyüğü) bu koşulu bozar. Bu koşul veriden sınanamaz. "
                                 "SH sütunu sonsal standart sapmadır, örnekleme standart hatası değildir."))
    if method in ("MLE", "MAP", "WLE") and model in ("GRM", "PCM", "GPCM", "NRM", "RSM"):
        if st.checkbox("Kişi çözümünün varlığını ve tekliğini denetle", key="person_modes_" + key):
            chosen["modes"] = True
            st.caption(essential("Puanlar değişmez. Denetim sütunları tabloya ve dosyalara eklenir. Madde parametreleri bilinen kabul edilir. Güven aralığı üretilmez. Tekliğin kanıtlanamadığı satırda bu açıkça yazılır."))
    return chosen
