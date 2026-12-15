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

- Tüm analizlere uygun örnekler ve CSV/XLSX/TSV indirmeleri sayfanın üstündeki ortak Örnek Veri Setleri bölümündedir.
- <div class="success-card"> <b>🧪 Matematiksel Doğrulama ve Eşdeğerlik Kanıtı:</b><br> İkili veri setinde örneklem varyansı (ddof=1) tutarlılığı sağlandığından: <br><b>Cronbach Alfa (α)</b> = {…} | <b>KR-20</b> = {…} <br>Mutlak Fark: <b>{…}</b> (Virgülden sonra 12+ basamak birebir özdeşlik sağlanmıştır). </div>
- Rasch analizi tamamlandı ({…} sn).
- RaschPy) daha farklı değer verebilir.
- Genel uyum B8 kestirimleri (b, σ, WLE θ) üzerinden yeniden kestirim yapmadan hesaplanır. Her istatistiğin sınıfı (çıkarımsal/betimsel) tabloda belirtilir.
- Bu bootstrap referansı B9'da yalnızca sınırlı bir simülasyonla incelenmiştir (deneysel).
- 1PL: Sabit a=1 (Rasch benzeri).
- 2PL: a,b;
- 3PL: a,b,c;
- 4PL: a,b,c,d.
- Neden dışlanıyor? Her uyarı ne demek ve nasıl düzeltilir?
- 1PL (a = 1), 2PL, 3PL ve 4PL aynı 0/1 matris üzerinde Python mirt marjinal ML (EM) ile kestirilir;
- N(0,1) örtük dağılım, {…} Gauss–Hermite düğümü, tol = {…}.
- Dört modeli aynı veriyle kestirmek ve karşılaştırmak için düğmeye basın.
- Etkin kestirim motoru: Python mirt 1.2.0. Sayısal çözücü ayarları doğrudan kütüphaneye aktarılır.
- Kütüphane varsayılanıdır;
- Bilimsel kullanım sınırı:
- Bu kutucuklar yalnızca sağdaki rapor görünümünü değiştirir;
- İkili MTK kestirimi Python mirt 1.2.0 ile yapılır; çıkarımsal raporlama bilimsel kullanım sınırlarıyla birlikte sunulur.
- Python mirt analizi tamamlandı. Çıktılar ayrı kaydedildi.
- Aşağıdaki özet, Python mirt kütüphanesinin doğrudan ürettiği çıktıdır.
- ICC/IIF/TIF: Python mirt katsayılarından bağımsız analitik eğriler. Parametre kurtarma ve R mirt eşdeğerliği henüz sertifikalı değildir.
- Python mirt — kütüphane kestirim özeti
- Parametre metriği veya çıkarımsal doğrulama iddiası yok.
- kestirim: kütüphane ham özeti.
- Parametre dönüşümü ve SH henüz bağımsız eşleştirmeden geçmediği için resmî analiz sonuçlarına eklenmez; AIC/BIC karşılaştırması 'MTK: Karşılaştırma' sayfasında betimsel olarak sunulur.

## ui/dif34_bootstrap_view.py

- Bu sayfa LR istatistiğinin sıfır dağılımını, kestirilen sıfır modelinden (incelenen madde gruplar arasında eşit, odak ortalama/SS serbest) simülasyonla elde eder.

## ui/dif_center_view.py

- Yedi yöntem — gerçek destek ve kanıt durumu
- Uysal ve ark. (2019), DOI 10.21031/epod.534312: PDF bu oturumda sağlanmadı; makaleyle eşdeğerlik iddiası yok.
- 1PL Lord: ayrı Rasch, a=1/μ=0/σ serbest;
- Genel FWER sertifikası yok.
- Wald: mevcut eşzamanlı MML.
- Tek havuzlanmış ML kalibrasyonu, GH61 EAP.

## ui/dif_classical_view.py

- Ayrıntı: validation/DIF_VALIDATION.md.
- MH tek biçimli olmayan DIF'e duyarsızdır (önceden tanımlı simülasyonda güç %18–41).

## ui/dimensionality_localfit_view.py

- karar üretilmez.
- Kalibrasyon motoru: {…} — durum: {…}
- NOT CERTIFIED: 1PL/2PL p/BH-FDR keşifseldir;

## ui/equating_view.py

- NRM: yalnız Haebara bağlantılama (EXPERIMENTAL);
- **WITHHELD / KAPSAM DIŞI**

## ui/example_datasets_view.py

- Kendi Veri Setimi Nasıl Hazırlamalıyım?
- Üretici parametreler ve veri sözlüğü

## ui/generalizability_advanced_view.py

- Deterministik örnekler ve bilimsel kapsam
- Yerel R yoksa REML NOT EXECUTED. facet doğrudan kurulmaz: zorunlu dışlanan bağımlılıkları vardır. Sabit yüzeyler, genel çok değişkenli REML ve keyfi evren/hata tanımları UNSUPPORTED. PRMSE/VAR: bağımsız yöntem tanımı doğrulanmadı; hesap ve sertifikasyon kapalı.
- Yeni REML G/D sayısal kanıtı: p×i, p×r, p×i×r ve p×(r:i) kayıtlı örnekleri. p×(i:r) sıfır-sınırında yalnız tanımlanmış kovaryans yapısı ve varyans-KKT kapıları geçerse nokta G/Phi/SEM/D açıktır. Diğer veriler için genel geçerlilik iddiası yoktur.
- evrensel tasarım sertifikası değildir.
- Yerel iç maksimum: durağanlık ve Hessian sertifikalı;
- genel optimalite iddiası yoktur.
- örnekleme belirsizliği, güven aralığı ve karar hata oranı verilmez.
- Katsayı güven aralığı ve genel sertifika verilmez;
- bağımsız sayısal kanıt yalnız kayıtlı fikstür kapsamındadır.
- genel optimalite/sertifika iddiası yoktur.

## ui/generalizability_view.py

- GeneralizIT ANOVA / isteğe bağlı R lme4 REML · Rastgele yüzeyler · Genel sertifika değildir
- Sabit yüzeyler ve (p:r) × i kapalıdır.
- G/Phi/D çıkarımları kapalı.
- Çalıştırılan veri ve ayarları taşıyan .py/ZIP: ortak </> Python Kodları sekmesinde.

## ui/grm_dif_view.py

- R mirt karşılaştırması yoktur.
- Yöntem ve bilimsel kapsam
- Yakınsama, bilgi matrisi ve quadrature denetimi

## ui/irt_assumptions_view.py

- İkili ve çok kategorili MTK analizleri öncesinde bilimsel ön kontrol.

## ui/irt_b14_view.py

- Doğrulama: GRM/PCM/GPCM/NRM R mirt 1.48 ile sayısal uyum (tek veri seti;
- genel sertifika değildir.
- validation/r_mirt_polytomous) ve Monte Carlo geri kazanımı (validation/POLYTOMOUS_MC_VALIDATION.md);
- Doğru anahtarına göre 0/1 yapmak istiyorsanız B13 ikili MTK kullanın.
- RSM, Python mirt fit_mirt API'sinde bulunmadığı için bu pilot sayfada kestirilmez.
- Motor çıktılarının varlığı tek başına bilimsel geçerliği kanıtlamaz; model, veri ve bağımsız referans incelemesi gerekir.
- Bu eğriler doğrudan kestirilen modelin olasılık fonksiyonundan hesaplanır; modelin bağımsız bilimsel geçerliği ayrıca doğrulanmalıdır.
- Kişi kimlikleri eklenmez.
- Parametre SH, model uyumu ve karşılaştırma yorumları bağımsız doğrulama tamamlanmadan kesin bilimsel kanıt olarak sunulmaz.

## ui/irt_dif_multimodel_view.py

- Rasch için ayrı doğrulanmış ortak çok gruplu DIF analizi mevcuttur.

## ui/irt_multidim_view.py

- API ve bağımsız doğrulama kapsamı
- Kayıtlı 2D/3D 2PL/GRM karşılaştırmaları kayıtlı kapsamda sayısal uygulama doğrulamasıdır; çıkarımsal sertifikasyon değildir. Native profiller validation/mirt_stage1; ayrı SciPy profil/kısıt/engel matrisi validation/mirt_phase3 raporundadır.
- Tamamen yanıtsız kişilere puan verilmez;

## ui/irt_python_library_view.py

- Python mirt 1.2.0 | Sonuç ekranı sürümü: nine-model-report-v2 | Bağımsız bilimsel sertifika veya formel DIF değildir.
- Seçimler yalnızca görünümü ve dışa aktarımı etkiler;
- Varsayılan: tüm mevcut çıktılar.
- Nominal kategoriler için ordinal Infit/Outfit/S-X² sunulmaz.
- Varsayılan seçimler mevcut raporun bütün grafiklerini korur. Seçimler hesaplamayı değil yalnızca sunumu etkiler.
- Rasch: a=1; θ~N(0,1). Yerel serbest-σ Rasch ekranından ayrıdır.
- MAP: kütüphane varsayılan önselleri; mevcut bilimsel kullanım sınırları geçerlidir.
- boş değerlerden sıra puanı üretilmez.
- 4PL çoklu başlangıç: standart hassasiyet (tol 1e-4, max_iter 500); seçilen çözüm sertifikalı 4PL çözücü ayarının (tol ≤ 1e-10) dışındadır.
- GA/p kapalı.
- Eksik yanıtlı GPCM EAP/SS için eşleşen bağımsız R kanıtı yok: puanlar WITHHELD.
- 4PL ML: kütüphane EM d ≥ .5 sınırı kaldırıldı; aynı olabilirlik d ∈ [0,1] ile L-BFGS-B yöntemiyle iyileştirildi (ΔLogLik +{…}). EM SH'leri bu noktaya ait olmadığından SH/GA üretilmez. R mirt 1.48 sıkı referansı yakınsamadı; eşik uyumu tam sertifika değildir.
- Yalnızca bu oturumda aynı madde verisi, kategori kodlaması ve ML yöntemiyle yakınsamış modeller karşılaştırılır. MAP için klasik AIC/BIC karşılaştırması sunulmaz. Düşük AIC/BIC göreli uyumu gösterir, bilimsel geçerlik kanıtı değildir.
- MAP ve doğrulanmamış 4PL ML analizi klasik ML AIC/BIC karşılaştırmasına dahil edilmez.
- Karşılaştırma için aynı veriyle en az iki ML modeli çalıştırın.
- MAP veya c=0/d=1 sınırlarında Wilks p kapalıdır.
- p/GA gösterilmez.
- 3PL MAP/N3000/J12 için ayrı etiketli kısıtlı Gauss referansı yalnız doğrulanmış çözücü kapsamında sunulur;
- 3PL/4PL ve ortak-serbest-a 1PL için klasik χ² p/karar kapalı.
- 4PL için ayrı standartlaştırılmış artık Q ve kısıtlı referans p yalnız N3000/J12, max_iter=500, tol=1e-4, GH61 profilinde doğrulandı.
- Sabit-a 1PL/2PL referans kontrolü genel sertifika değildir.
- Varsayılan D4 ayarları (50000/1e-10) değiştirilmez ve yeni Q kapsamı dışındadır;
- kullanıcı DGP’si sertifikalanmaz.
- Çok kategorili S-X² kapalıdır.
- SH/GA bu ortak tabloda üretilmez.
- a: ayırt edicilik;
- b: güçlük/eşik/adım. c/d: alt/üst asimptot.
- N(0,1) EAP; SH(θ) posterior SS’dir, bilgi SEM’i değildir.
- Wright Map: bu model için bağımsız bilimsel doğrulama kapısı henüz açılmadı.
- Diğer tüm durumlar NOT CERTIFIED;
- NRM yalnız Oakes SH.
- SCOPED CERTIFIED yalnız P4-C1 kapsamında: N=2000, 10 madde, 4 kategori, ML, 21 düğüm, max_iter 500, tol 1e-4;
- 4PL c/d için tek-adım Wald GA NOT CERTIFIED;
- Teknik ayrıntı: {…}
- Yalnız referans N3000/J12 MAP/GH61 koşulları. Kalibrasyon verisindeki kişilere bu aralık sertifikası uygulanmaz.
- J30 doğrulanmadı.

## ui/irt_rsm_view.py

- Andrich (1978) RSM: tüm maddeler ortak adım (eşik) parametrelerini paylaşır;
- Bu sayfa PCM değildir;
- PCM yalnızca iç içe model karşılaştırmasında alternatif olarak kestirilir.

## ui/irt_solver_controls.py

- Standart mod: max_iter={…}, tol={…}, n_quadpts={…}.
- Düğüm sayısı doğruluğu etkiler;
- Gerçek mirt.fit_mirt ayarları;
- MAP: logposterior değişimi.
- ML: marjinal logLik;
- küçük grid önerilmez.

## ui/mfrm_view.py

- FACETS ile tam eşdeğerlik iddia edilmez.
- Motor: R TAM {…} (MML).
- TAM kaynak koddan derlenecektir.

## ui/missing_advisor_view.py

- Kayıp veri önerisinin gerekçesi

## ui/missing_completion_view.py

- artık varyansı veya çoklu atama belirsizliği eklenmez.
- SH/GA/p üretilmez.

## ui/python_mirt_dif_view.py

- Doğrulanmış API destek matrisi
- RSM, Wald, c/u DIF, otomatik çapa seçimi ve ortak-serbest-a 1PL desteklenmiyor. RSM seçeneği kapalıdır.
- Bu public çok gruplu API’de a=1; ortak serbest a 1PL değildir.
- {…} kütüphane kestirimi;
- NOT CERTIFIED — p/q ve kararlar kapalı; betimsel LR ve kütüphane eğrileri.
- SH/test/p üretilmez;
- kategori alanı veya yanlılık sertifikası değildir.

## ui/raschpy_mfrm_view.py

- Motor: RaschPy {…} (Apache-2.0), düzenlileştirilmiş ikili bileşik olabilirlik (RCL). R/TAM sayfasından bağımsızdır; TAM (MML) ile eşdeğer kestirim varsayılmaz. Durumlar modele ve çıktıya göre kanıta dayanır; kapsama kanıtı olmayan standart hatalar gösterilmez.
- Kestirim tamamlandı ({…} sn).
- Bu modelin ({…}) parametreleri NOT CERTIFIED: önceden kaydedilmiş geri kazanım ölçütü örnek veri setlerinde karşılanmadı. Sonuçları doğrulanmış bulgu olarak yorumlamayın.
- Standart hatalar: kapsama kanıtı olmayan madde, eşik ve puanlayıcı SE'leri gösterilmez.
- Bu tablo için bağımsız doğrulama yoktur (NOT CERTIFIED); RaschPy çıktısı olarak betimsel yorumlayın.
- İleri Düzey / Teknik Ayrıntılar
- **Bağımsız özdeşlik denetimleri** (RaschPy kodu kullanılmadan yeniden hesaplanır)
- **Desteklenmeyen özellikler**

## ui/rater_reliability_view.py

- 30 yöntem. Sayısal doğrulama: Python motorları bağımsız R referanslarıyla örnek verilerde uyumlu (Kanıt durumu). Bilimsel sertifika: 30/30 yöntem önkayıtlı simülasyon protokolünde (CERT_PROTOCOL.json, R-A1/R-A2) CERTIFIED; yalnız protokolün simülasyon tasarımları kapsamındadır, kullanıcı verisi için kanıt değildir.
- Kanıt: {…}.
- Motor: {…}.
