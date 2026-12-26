"""Merge-safe registration of translations, regression test and screen inventory. Run once from the repository root."""
import json, subprocess, sys
from pathlib import Path

TEXT = {
    "ui.irtrecovery.0": ("Bu ayrı çözüm madde parametrelerini, eğriliği ve maddelere koşullu kişi puanlarını verir. Aralık ve model karşılaştırması üretmez.",
        "This separate solution provides item parameters, curvature and person scores conditional on the items. It produces no intervals or model comparison."),
    "ui.irtrecovery.1": ("Eksik yanıtlı bu veri için gözlenen olabilirlik 500 iterasyon, 0.0001 tolerans ve 61 düğümle ortak Newton çözümüyle hesaplanır. Seçilen çözücü ayarları kullanılmaz.",
        "For these incomplete responses, the observed likelihood is solved by joint Newton with 500 iterations, tolerance 0.0001 and 61 nodes. The selected solver settings are not used."),
    "ui.irtrecovery.2": ("Sayısal doğruluk bu veride denetlendi. Madde eğriliği aralık kapsaması göstermez. Kişi puanı belirsizliği madde kestirimlerine koşulludur.",
        "Numerical accuracy was checked on these data. Item curvature does not show interval coverage. Person score uncertainty is conditional on the item estimates."),
    "ui.irtrecovery.3": ("Nominal toplam puan bu sayısal çözümde kullanılamaz. Seçilen yöntem değiştirilmedi.",
        "The nominal total score is not available in this numerical solution. The selected method was not changed."),
    "ui.irtrecovery.4": ("Eğim, güçlük veya tahmin parametresi aralığın yapay sınırında; iç nokta çözümü yok, sonuç üretilmedi.",
        "A slope, difficulty or guessing parameter is at the artificial limit of its range. No interior solution was reached and no result was produced."),
    "ui.irtrecovery.5": ("Hesaplandı; maddelere koşullu (Newton ile tamamlandı)",
        "Calculated, conditional on the items (completed by Newton)"),
    "ui.irtrecovery.6": ("Bu sayısal çözüm yalnız GRM, PCM, GPCM ve NRM için ML ile, 500 iterasyon, 0.0001 tolerans ve 61 düğümle kullanılabilir.",
        "This numerical solution is available only for GRM, PCM, GPCM and NRM with ML, 500 iterations, tolerance 0.0001 and 61 nodes."),
    "ui.irtrecovery.7": ("En az üç madde, benzersiz madde adları, yanıtı olan en az 30 kişi ve 0'dan başlayan kategori kodları gerekir.",
        "At least three items, unique item names, 30 people with responses and category codes starting at 0 are required."),
    "ui.irtrecovery.8": ("Kütüphane olabilirliği ile gözlenen yanıtlardan hesaplanan olabilirlik uyuşmuyor.",
        "The library likelihood does not match the likelihood calculated from the observed responses."),
    "ui.irtrecovery.9": ("Ortak Newton çözümü durağan noktaya ulaşamadı; sonuç üretilmedi.",
        "The joint Newton solution did not reach a stationary point. No result was produced."),
    "ui.irtrecovery.10": ("Sonuç, yanıtlar veya madde sırası bu sayısal çözümle eşleşmiyor.",
        "The result, responses or item order do not match this numerical solution."),
    "fmt.irtrecovery.0": ("Her maddede tanımlı her kategoriden en az bir yanıt gerekir. Eksik kategori: {0}",
        "Every item needs at least one response in every defined category. Missing category: {0}"),
    "fmt.irtrecovery.1": ("İç nokta çözümü yok: bir parametre sınırda ya da eşikler çakışıyor. Madde: {0}",
        "No interior solution: a parameter is at its limit or thresholds coincide. Item: {0}"),
    "fmt.irtrecovery.2": ("Gözlenen bilgi denetimi geçmedi; sonuç üretilmedi. Kod: {0}",
        "The observed information check failed. No result was produced. Code: {0}"),
    "ui.irtrecovery.11": ("Sınır noktası: en az bir maddede c = 0. Kısıtlı ML nokta kestirimi doğrulandı. Sınırda olağan bilgi kuramı geçerli değildir; standart hata ve kovaryans verilmez.",
        "Boundary point: c = 0 for at least one item. The constrained ML point estimate was verified. Ordinary information theory does not hold at the boundary, so no standard errors or covariance are given."),
    "ui.irtnatural.0": ("Kütüphanenin arama sınırları dışında da ara",
        "Also search outside the library's limits"),
    "ui.irtnatural.1": ("Model, veri ve olabilirlik değişmez. Eğim 0'dan büyük, eşik ve güçlük her değerde olabilir; 3PL tahmin parametresi 0 ile 1 arasında aranır. Sonuç, ikinci bir başlangıç ve daha ince düğümlerle doğrulanamazsa gösterilmez.",
        "The model, data and likelihood do not change. Slopes can be any value above 0, thresholds and difficulties any value, and the 3PL guessing parameter is searched between 0 and 1. A result is shown only if a second start and finer nodes confirm it."),
    "ui.irtnatural.2": ("En az bir parametre, kütüphanenin arama sınırları dışında kestirildi. Model ve olabilirlik aynıdır. Bu bölgede veri az bilgi taşır; standart hataları inceleyin.",
        "At least one parameter was estimated outside the library's search limits. The model and likelihood are the same. The data carry little information in this region, so check the standard errors."),
    "ui.irtnatural.3": ("Kütüphanenin arama sınırları dışında da doğrulanabilir bir ML çözümü bulunamadı; sonuç üretilmedi.",
        "No verifiable ML solution was found outside the library's search limits either. No result was produced."),
    "ui.irtnatural.4": ("Çözüm daha ince integral düğümleriyle doğrulanmadı; sonuç üretilmedi.",
        "Finer integration nodes did not confirm the solution. No result was produced."),
    "ui.irtnatural.5": ("Sınır dışı arama yalnız GRM, GPCM, 2PL ve 3PL için ML ile kullanılabilir.",
        "The search outside the limits is available only for GRM, GPCM, 2PL and 3PL with ML."),
    "ui.irtnatural.7": ("Kütüphane_sınırı_dışı", "Outside_library_limits"),
    "ui.irtnatural.6": ("Birden çok yerel maksimum; WLE puanı gösterilmedi",
        "Several local maxima; WLE score not shown"),
}
path = Path("ui/locales/release.json")
catalog = json.loads(path.read_text(encoding="utf-8"))
for key, (tr, en) in TEXT.items():
    assert catalog.get(key, {"tr": tr, "en": en}) == {"tr": tr, "en": en}, key
    catalog[key] = {"tr": tr, "en": en}
path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
suite = Path("tests/pr_suite.txt")
for test in ("tests/test_irt_recovery.py", "tests/test_irt_natural.py"):
    if test not in suite.read_text().split():
        suite.write_text(suite.read_text().rstrip("\n") + f"\n{test}\n")
subprocess.run([sys.executable, "tools/inventory_reproducible.py"], check=True)
