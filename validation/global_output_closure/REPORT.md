# İlk düşük maliyetli küresel çıktı kapanışı

Policy D geçerlidir. Başlangıç main: `45d5ab02e4a3dea9a69bea4ee0bb131fa6327f2e`.
Üretim değişikliklerinden önce main CI doğrulandı: run46992315429, **2355 passed /39 skipped**, bağımsız R ve bilimsel/tarayıcı kontrolleri başarılı.

## Önce → sonra

| Aile | Önce | Bu batch sonrası | Bilimsel sınır |
|---|---|---|---|
| GRM / PCM / GPCM birey | EAP | EAP + MAP + MLE + WLE + EAPsum | Sabit madde katsayılarına koşullu sayısal yöntem doğrulaması |
| NRM birey | EAP | EAP + MAP + MLE + WLE | Otomatik ordinal kod-toplamı EAPsum kullanılmaz |
| İkili 1PL–4PL | #249 ML/MAP ve beş birey yöntemi | Aynen korundu | 19 mevcut kayıt yeni kazanım sayılmadı |
| RSM | Ortak madde/adım/örtük-SD SH; beklenen-bilgi WLE SH | Aynen korundu | #247 yeniden çalıştırılmadı; sayısal SH eşitliği GA kapsaması değildir |
| MIRT | Mevcut CFA/EFA/bifaktör/blok profilleri ve sabit-katsayılı MAP/TIF/kovaryans kayıtları | Aynen korundu | #246 KKT ve 3D MNRM sabit-parametre kanıtı yeniden açılmadı |
| DIF | Sayısal doğrulamalar ve sınırlı tarama | Aynen korundu | Genel FWER sertifikası eklenmedi |
| MFRM | 5 sertifikalı /10 sınırlı /5 kapalı çıktı grubu | Aynen korundu | Etkileşim/ZSTD/4-yüzey eksikleri yeni doğrulama gerektirir |
| G Kuramı | Dengeli/eksik-hücre REML, matris MoM, profil varyans GA kayıtları | Aynen korundu | Tekil örneklerde güvenli ret; genel kapsama iddiası yok |
| KTK / eşitleme / puanlayıcı / eksik veri / diğer ekranlar | Mevcut kanıt ve kapılar | Aynen korundu | Envanterdeki eski özetler genel sertifika olarak kullanılmadı |

**15 yeni model×birey-yöntemi sayısal profil**, **0 yeni çıkarımsal sertifika**.
Kapsam: her modelde bir arşivlenmiş R katsayı kümesi, N(0,1), J8/C4; 39 tanı satırı
(32 mevcut yanıt, iki tek-etiket örüntüsü, dört kısmen eksik, bir tamamen eksik).
EAPsum 34 eksiksiz satırda toplam-puan posteriorudur; yanıt-örüntüsü EAP'si değildir.
Bu, yeni madde kalibrasyonu veya bütün veri üreteçleri için doğruluk garantisi değildir.

## Gerçek bağımsız R sonuçları

Python mirt1.2.0; R4.6.1 /mirt1.48; NumPy2.4.6, SciPy1.17.1, pandas3.1.2.
Katsayılar ve kodlama değişmedi. Yeni Python/R madde kalibrasyonu: **0/0**; yeni bilimsel Monte Carlo kampanyası: **0**.

| Çıktı | En büyük mutlak R–Python farkı |
|---|---:|
| MAP/MLE/WLE θ | 3.13273e-6 |
| MAP ters log-posterior eğrilik belirsizliği | 4.59705e-5 |
| MLE/WLE gözlenen-madde beklenen Fisher SH | 1.47679e-6 |
| EAPsum θ | 1.33227e-14 |
| EAPsum posterior SS | 1.70974e-14 |
| İki NRM tek-etiket MLE θ /SH | 1.55444e-6 /3.37310e-7 |
| Aynı NRM olabilirlik amacı | 2.15295e-12 |

Önceden kaydedilen θ1e-3, SH `1e-5+1e-3×|R|`, KKT1e-5 ve integrasyon1e-6 kapıları değişmedi.
Yeni GPCM MAP yolunda yalnız mevcut KKT sınırını aşan üç satır, aynı posterior ve [-6,6] sınırlarıyla
en fazla üç iniş Newton adımıyla düzeltildi. Bağımsız kategorik türev denetimi: skor farkı ≤1.25e-9,
Hessian göreli farkı ≤2.43e-8. Eski EAP ve bütün madde kestirimleri değişmedi.

### R API tanımlarında doğrulanan iki ayrım

1. R1.48 `fscores.internal.R` yanıt-örüntüsü özyinelemesinde `expected.info` aktarılmıyor.
İlk istek beklenen bilgi olmasına rağmen eğrilik SH'si döndü. Eski sonuçlar korunarak,
aynı θ ve gözlenen-madde alt modellerinde gerçek `mirt::testinfo` referansı alındı.
Python SH'lerini keyfî ölçeklemek veya eski eğrilik referansını başarılı ilan etmek gerekmedi.
2. Aynı kaynak ML için ham minimum/maksimum kod örüntülerini ±Inf yapıyor.
Bu kestirme, bu NRM katsayılarında geçerli değil. Gerçek `mirt::probtrace` olabilirliğinde
bağımsız `stats::optimize` (Brent) iki iç tepe buldu; pozitif eğrilik, daha kötü uçlar,
aynı amaç ve KKT doğrulandı. R'nin eski ±Inf çıktıları silinmedi.
Kaynak: https://github.com/philchalmers/mirt/blob/v1.48/R/fscores.internal.R

MAP belirsizliği posterior SS veya frequentist örnekleme SH değildir.
WLE SH'si beklenen Fisher tanımıdır; ağırlıklı amaç eğriliğiyle aynı sayılmaz.
Hiçbir yeni güven/credible aralık kapsaması iddia edilmez.

## Üretim ve regresyon

Kütüphane ve B14 ekranlarında bağımsız birey yöntemi seçimi vardır; madde kestirimi tekrar çalışmaz.
Varsayılan EAP eski işleve aynen devredilir. Kimlik/sıra/eksik maskeleri korunur; tamamen yanıtsız
kişiler puanlanmaz. Sonlu olmayan veya sınırda MLE, başarısız KKT ve EAPsum eksik veri güvenli reddedilir.
NRM kodları başarı puanı gibi toplanmaz.

Seçilen tablo CSV/XLSX ve B14 ZIP'e taşınır; genel akademik DOCX gerçek seçili tabloyu kullanır.
Python/ZIP tekrar üretimi gerçek kayıtlı çağrıyı yürütür. Yeni çağrılar POSTPROCESS'tir;
Word/cache tazeliği yeni kalibrasyon gibi işaretlenmez. Yeni teknik başarı anlatısı eklenmedi.

25 farklı hedefli test: ilk run47004781480'de23 geçti; iki hata ayrı run47005751755'te düzeltildi
ve yalnız iki başarısız test tekrar çalıştırılarak geçti. Hatalardan biri NRM referans ayrımı,
diğeri rapor API'sinin DataFrame kopyalamasını yanlışlıkla nesne-kimliği sözleşmesi sayan yeni testti;
tam sayısal eşitlik ve gerçek CSV/XLSX/ZIP denetimleri korundu.
Gerçek Streamlit kullanıcı akışları dört modelde, gerçek DOCX ve gerçek Python-script replay denetlendi.
Yerel tam test veya yeni bilimsel deney kampanyası yapılmadı.
Zorunlu mevcut CI değişmedi; onun önceden var olan quick-regresyon çalışmaları yeni bilimsel kanıt sayılmaz.

## Kanıt kökeni ve yeniden üretim

- Ön kayıt: `8a800554f7a3fadea79804cc2d448e638f894ac4`.
- İlk gerçek R puanlama: run46995497793; PCM sabit-a setter hatası R sonuçlarından sonra Python sarmalayıcısında oluştu.
- Tamamlanan R/GRM puanları önbellekten kullanıldı: run46997057373.
- Gradyan/tanım tanısı: run46997881445; eşleşmeyen eski SH sonuçları korunur.
- Beklenen-bilgi R referansı: run46998603333, sıfır yeniden puanlama.
- Yeni ordinal EAPsum: run47001149915.
- Nominal kenar referansı +iki hedefli test: run47005751755.
- `ORIGINAL_EVIDENCE.json`, `MATCHED_ORIGINAL_REPORT.json`, `FAILURES.json` ve
  `INTEGRATION_FAILURES.json` negatif kanıtı; `EVIDENCE.json`, `EAPSUM_EVIDENCE.json`
  ve `NRM_EXTREME_MLE.json` gerçek sayısal çıktıları saklar.
- Her yöntem betiği sabit katsayılarla çalışır; yeniden üretim için Rscript1.48 ve mevcut requirements yeterlidir.
  `compare.py OUTPUT` ilk ham referansı, `reference_information.R OUTPUT` beklenen bilgiyi,
  `matched.py NEW_OUTPUT OUTPUT` karşılaştırmayı üretir. EAPsum ve nominal-kenar betikleri
  aynı OUTPUT veri/katsayı dosyalarını kullanır. Sonuçları kanonik arşiv dosyalarının üzerine yazmayın.

## Küresel karar

Bu ilk ucuz batch **tam küresel sertifikasyon değildir**.
`INVENTORY.json` kanıt haritası mevcut defterlerin yerine geçen yeni bir sertifika defteri değildir.
Eski, örtüşen ve farklı kapsam birimlerini toplayarak küresel sertifika sayısı üretilmedi.
Kalan doğrulama aileleri ve nedenleri `NEXT_GAPS.md` içindedir.
**GLOBAL AVOIDABLE WITHHELD OUTPUTS = 0 iddiası yok; tam küresel hücre sayımı tamamlanmadı.**
**GLOBAL SCIENTIFIC OUTPUT CLOSURE: NO.**
