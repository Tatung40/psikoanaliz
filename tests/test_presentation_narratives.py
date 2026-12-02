"""Global presentation contract: narratives removed on screens/DOCX; essential validity and blocking notices kept."""
import pytest
from ui.presentation import clean

REMOVED = [
    ("info", "Rasch: a=1; θ~N(0,1). Yerel serbest-σ Rasch ekranından ayrıdır."),
    ("caption", "Çıktılar: madde parametreleri, kişi kestirimleri ve grafikler."),
    ("caption", "Yalnızca bu oturumda aynı madde verisi, kategori kodlaması ve ML yöntemiyle yakınsamış modeller karşılaştırılır. "
                "Düşük AIC/BIC göreli uyumu gösterir."),
    ("warning", "Bağımsız bilimsel doğrulama tamamlandı iddiası yok; bu rapor formel DIF veya parametre GA üretmez."),
    ("warning", "Python Rasch: kütüphanenin 1PL/Rasch ailesi, a=1 ve θ~N(0,1). Yerel serbest-σ Rasch ile aynı ölçek değildir."),
    ("info", "Karşılaştırma için aynı veriyle en az iki ML modeli çalıştırın."),
    ("caption", "R mirt 1.48 sıkı referansı yakınsamadı."),
    ("info", "1PL: ortak a serbest; 2PL üzerinde belgelenmiş eşitlik kısıtı. Rasch sekmesinde a=1 sabittir."),
]
KEPT = [
    ("warning", "MML kestirimi yakınsama ölçütünü sağlamadı; sonuçlar geçicidir."),
    ("success", "Kestirim yakınsadı."),
    ("warning", "Bazı parametreler kestirim sınırında; bu değerler zayıf tanımlanmış sınır kestirimleridir ve SH/GA yorumlanamaz."),
    ("warning", "Posterior aralık Bayesçidir: sabit θ ve uçlarda %95 sıklıkçı kapsama garantisi vermez."),
    ("warning", "Bazı maddelerde kategoriler seyrek (<5). Parametre tahminleri kararsız olabilir."),
    ("warning", "Lütfen önce veri yükleyin ve puanlama işlemini tamamlayın."),
    ("warning", "Adım parametreleri sıralı değil (τ_s+1 < τ_s). Bu bir kestirim hatası değildir; bazı kategorilerin hiçbir θ düzeyinde en olası kategori olmadığını gösterir."),
]


@pytest.mark.parametrize("kind,text", REMOVED)
def test_presentation_narratives_are_not_rendered(kind, text):
    assert clean(text, kind)[0] is None


@pytest.mark.parametrize("kind,text", KEPT)
def test_essential_validity_and_blocking_notices_are_kept_verbatim(kind, text):
    assert clean(text, kind)[0] == text


def test_academic_docx_uses_the_same_policy():
    import inspect
    import reports.academic_docx as A
    assert "from ui.presentation import clean" in inspect.getsource(A)
