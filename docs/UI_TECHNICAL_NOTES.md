# Arayüz dışı teknik notlar (otomatik)

Bu belge `tools/ui_technical_notes.py` ile kaynak koddan üretilir. Kullanıcı ekranlarında gösterilmeyen
sertifikasyon anlatıları, doğrulama kapsamı, motor/çözücü/tolerans ayrıntıları, çıktı kapatma gerekçeleri ve
yöntemsel notlar burada modül bazında, değiştirilmeden listelenir. Bilimsel kapılar, kanıt dosyaları ve sertifika
matrisleri değişmemiştir; ayrıntılar için:

- Bilimsel sertifikasyon politikası: `validation/SCIENTIFIC_CERTIFICATION_POLICY.md`
- Modül sertifika defterleri: `validation/*/CERTIFICATION.md`, `validation/*CERTIFICATION_MATRIX.md`, `docs/*_VALIDATION.md`
- Eşitleme kapsamı: `core/equating_scope.py` ve `validation/equating/CERTIFICATION.md`
- Kapsam, sınırlılık ve köken bilgisi ayrıca teknik dışa aktarımlarda (DOCX/XLSX/manifest/ZIP) korunur.

Kullanıcı kılavuzu uygulamada: Raporlar → Kullanım Kılavuzu; formüller: Raporlar → Formüller ve Yöntemler.


## app.py

- Bu kısmi toplamlar tam test puanlarıyla doğrudan karşılaştırılabilir değildir;
- <div class="success-card"> <b>🧪 Matematiksel Doğrulama ve Eşdeğerlik Kanıtı:</b><br> İkili veri setinde örneklem varyansı (ddof=1) tutarlılığı sağlandığından: <br><b>Cronbach Alfa (α)</b> = {…} | <b>KR-20</b> = {…} <br>Mutlak Fark: <b>{…}</b> (Virgülden sonra 12+ basamak birebir özdeşlik sağlanmıştır). </div>
- RaschPy) daha farklı değer verebilir.
- Genel uyum B8 kestirimleri (b, σ, WLE θ) üzerinden yeniden kestirim yapmadan hesaplanır.
- Bu bootstrap referansı B9'da yalnızca sınırlı bir simülasyonla incelenmiştir (deneysel).
- N(0,1) örtük dağılım, {…} Gauss–Hermite düğümü, tol = {…}.
- Etkin kestirim motoru: Python mirt 1.2.0. Sayısal çözücü ayarları doğrudan kütüphaneye aktarılır.
- Kütüphane varsayılanıdır;
- İkili MTK kestirimi Python mirt 1.2.0 ile yapılır; çıkarımsal raporlama bilimsel kullanım sınırlarıyla birlikte sunulur.
- Aşağıdaki özet, Python mirt kütüphanesinin doğrudan ürettiği çıktıdır.
- Parametre kurtarma ve R mirt eşdeğerliği henüz sertifikalı değildir.
- Python mirt — kütüphane kestirim özeti
- Parametre metriği veya çıkarımsal doğrulama iddiası yok.
- kestirim: kütüphane ham özeti.
- Parametre dönüşümü ve SH henüz bağımsız eşleştirmeden geçmediği için resmî analiz sonuçlarına eklenmez;

## ui/dif34_bootstrap_view.py

- Bu sayfa LR istatistiğinin sıfır dağılımını, kestirilen sıfır modelinden (incelenen madde gruplar arasında eşit, odak ortalama/SS serbest) simülasyonla elde eder.

## ui/dif_center_view.py

- Yedi yöntem — gerçek destek ve kanıt durumu
- Uysal ve ark. (2019), DOI 10.21031/epod.534312: PDF bu oturumda sağlanmadı; makaleyle eşdeğerlik iddiası yok.
- Genel FWER sertifikası yok.
- tam gözlenen bilgi ve çapa belirsizliği.
- Tek havuzlanmış ML kalibrasyonu, GH61 EAP.

## ui/dif_classical_view.py

- Ayrıntı: validation/DIF_VALIDATION.md.
- MH tek biçimli olmayan DIF'e duyarsızdır (önceden tanımlı simülasyonda güç %18–41).

## ui/dimensionality_localfit_view.py

- karar üretilmez.
- Kalibrasyon motoru: {…} — durum: {…}
- NOT CERTIFIED: 1PL/2PL p/BH-FDR keşifseldir;

## ui/equating_view.py

- **WITHHELD / KAPSAM DIŞI**

## ui/generalizability_advanced_view.py

- Deterministik örnekler ve bilimsel kapsam
- Yerel R yoksa REML NOT EXECUTED. facet doğrudan kurulmaz: zorunlu dışlanan bağımlılıkları vardır. Sabit yüzeyler, genel çok değişkenli REML ve keyfi evren/hata tanımları UNSUPPORTED. PRMSE/VAR: bağımsız yöntem tanımı doğrulanmadı; hesap ve sertifikasyon kapalı.
- Yeni REML G/D sayısal kanıtı: p×i, p×r, p×i×r ve p×(r:i) kayıtlı örnekleri. p×(i:r) örnekleri tekil bulundu; G/Phi doğrulaması NOT CERTIFIED, güvenli ret doğrulandı. Diğer veriler için genel geçerlilik iddiası yoktur.
- evrensel tasarım sertifikası değildir.
- Katsayı güven aralığı ve genel sertifika verilmez;
- bağımsız sayısal kanıt yalnız kayıtlı fikstür kapsamındadır.
- genel optimalite/sertifika iddiası yoktur.

## ui/generalizability_view.py

- GeneralizIT ANOVA / isteğe bağlı R lme4 REML · Rastgele yüzeyler · Genel sertifika değildir
- ANOVA dengeli/tam veriyi kullanır.
- Sabit yüzeyler ve (p:r) × i kapalıdır.
- G/Phi/D çıkarımları kapalı.
- Çalıştırılan veri ve ayarları taşıyan .py/ZIP: ortak </> Python Kodları sekmesinde.

## ui/grm_dif_view.py

- R mirt karşılaştırması yoktur.
- Yöntem ve bilimsel kapsam
- Yakınsama, bilgi matrisi ve quadrature denetimi

## ui/irt_b14_view.py

- Doğrulama: GRM/PCM/GPCM/NRM R mirt 1.48 ile sayısal uyum (tek veri seti;
- genel sertifika değildir.
- validation/r_mirt_polytomous) ve Monte Carlo geri kazanımı (validation/POLYTOMOUS_MC_VALIDATION.md);
- Doğru anahtarına göre 0/1 yapmak istiyorsanız B13 ikili MTK kullanın.
- RSM, Python mirt fit_mirt API'sinde bulunmadığı için bu pilot sayfada kestirilmez. Tam RSM analizi (ortak adımlar, SH, bilgi, kişi kestirimleri, uyum, RSM–PCM testi) için kenar çubuğundaki 'RSM — Derecelendirme Ölçeği Modeli' sayfasını kullanın.
- Motor çıktılarının varlığı tek başına bilimsel geçerliği kanıtlamaz; model, veri ve bağımsız referans incelemesi gerekir.
- Kişi kimlikleri eklenmez.
- Parametre SH, model uyumu ve karşılaştırma yorumları bağımsız doğrulama tamamlanmadan kesin bilimsel kanıt olarak sunulmaz.

## ui/irt_multidim_view.py

- API ve bağımsız doğrulama kapsamı
- Kayıtlı 2D/3D 2PL/GRM karşılaştırmaları kayıtlı kapsamda sayısal uygulama doğrulamasıdır; çıkarımsal sertifikasyon değildir. Native profiller validation/mirt_stage1; ayrı SciPy profil/kısıt/engel matrisi validation/mirt_phase3 raporundadır.

## ui/irt_python_library_view.py

- Python mirt 1.2.0 | Sonuç ekranı sürümü: nine-model-report-v2 | Bağımsız bilimsel sertifika veya formel DIF değildir.
- Nominal kategoriler için ordinal Infit/Outfit/S-X² sunulmaz.
- MAP: kütüphane varsayılan önselleri; mevcut bilimsel kullanım sınırları geçerlidir.
- 4PL çoklu başlangıç: standart hassasiyet (tol 1e-4, max_iter 500); seçilen çözüm sertifikalı 4PL çözücü ayarının (tol ≤ 1e-10) dışındadır.
- MAP için klasik AIC/BIC karşılaştırması sunulmaz.
- MAP veya c=0/d=1 sınırlarında Wilks p kapalıdır.
- bilimsel sertifika anlamına gelmez.
- 3PL MAP/N3000/J12 için ayrı etiketli kısıtlı Gauss referansı yalnız doğrulanmış çözücü kapsamında sunulur;
- 3PL/4PL ve ortak-serbest-a 1PL için klasik χ² p/karar kapalı.
- 4PL için ayrı standartlaştırılmış artık Q ve kısıtlı referans p yalnız N3000/J12, max_iter=500, tol=1e-4, GH61 profilinde doğrulandı.
- Sabit-a 1PL/2PL referans kontrolü genel sertifika değildir.
- kullanıcı DGP’si sertifikalanmaz.
- Çok kategorili S-X² kapalıdır.
- SH/GA bu ortak tabloda üretilmez.
- Wright Map: bu model için bağımsız bilimsel doğrulama kapısı henüz açılmadı.
- Diğer tüm durumlar NOT CERTIFIED;
- SCOPED CERTIFIED yalnız P4-C1 kapsamında: N=2000, 10 madde, 4 kategori, ML, 21 düğüm, max_iter 500, tol 1e-4;
- 4PL c/d için tek-adım Wald GA NOT CERTIFIED;
- Teknik ayrıntı: {…}
- Yalnız referans N3000/J12 MAP/GH61 koşulları. Kalibrasyon verisindeki kişilere bu aralık sertifikası uygulanmaz.
- J30 doğrulanmadı.

## ui/irt_solver_controls.py

- Standart mod: max_iter={…}, tol={…}, n_quadpts={…}.
- Düğüm sayısı doğruluğu etkiler;
- Gerçek mirt.fit_mirt ayarları;

## ui/mfrm_view.py

- FACETS ile tam eşdeğerlik iddia edilmez.
- Motor: R TAM {…} (MML).
- TAM kaynak koddan derlenecektir.

## ui/missing_completion_view.py

- artık varyansı veya çoklu atama belirsizliği eklenmez.
- SH/GA/p üretilmez.

## ui/python_mirt_dif_view.py

- Doğrulanmış API destek matrisi
- RSM seçeneği kapalıdır.
- Bu public çok gruplu API’de a=1;
- {…} kütüphane kestirimi;
- NOT CERTIFIED — p/q ve kararlar kapalı; betimsel LR ve kütüphane eğrileri.
- SH/test/p üretilmez;
- kategori alanı veya yanlılık sertifikası değildir.

## ui/raschpy_mfrm_view.py

- Motor: RaschPy {…} (Apache-2.0), düzenlileştirilmiş ikili bileşik olabilirlik (RCL). R/TAM sayfasından bağımsızdır; TAM (MML) ile eşdeğer kestirim varsayılmaz. Durumlar modele ve çıktıya göre kanıta dayanır; kapsama kanıtı olmayan standart hatalar gösterilmez.
- Bu modelin ({…}) parametreleri NOT CERTIFIED: önceden kaydedilmiş geri kazanım ölçütü örnek veri setlerinde karşılanmadı.
- Standart hatalar: kapsama kanıtı olmayan madde, eşik ve puanlayıcı SE'leri gösterilmez.
- Bu tablo için bağımsız doğrulama yoktur (NOT CERTIFIED); RaschPy çıktısı olarak betimsel yorumlayın.
- tüm bireylerin tam tablosu Excel/CSV dosyasındadır.
- İleri Düzey / Teknik Ayrıntılar

## ui/rater_reliability_view.py

- Bilimsel sertifika: 30/30 yöntem önkayıtlı simülasyon protokolünde (CERT_PROTOCOL.json, R-A1/R-A2) CERTIFIED;
- Sayısal doğrulama: Python motorları bağımsız R referanslarıyla örnek verilerde uyumlu (Kanıt durumu).
- yalnız protokolün simülasyon tasarımları kapsamındadır, kullanıcı verisi için kanıt değildir.
- Kanıt: {…}.
- Motor: {…}.

## ui/reproducible_view.py

- kod üretilmeden boş bir alan gösterilmez.
- GENERATED / UNVERIFIED — Gerçek hesaplama girdileri kullanılır.
- Kod üretimi bağımsız bilimsel doğrulama değildir.
- Python yalnız aynı mevcut motoru tekrar çağırır.
- requirements-repro.txt kurulumundan sonra analysis.py çalıştırın.
