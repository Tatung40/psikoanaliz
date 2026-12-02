# İkili MTK yöntem portföyü — Faz A sonucu

Bilimsel backend tamamlandı; ortak UI/DOCX entegrasyonu Claude temizliği sonrasında yapılacaktır.
Bu kayıt üretim arayüzü kapanışı veya çıkarımsal sertifikasyon değildir.

- Python mirt 1.2.0, R mirt 1.48 / R4.6.1; numpy2.4.6, scipy1.17.1, pandas3.1.2.
- Dört model × beş birey yöntemi: tanımlı, iç-sınırdaki ve sonlu referans satırlarında
  kayıtlı sayısal kapılar PASS. 39 tanısal satır/model, kimlikler ve eksik maskeleri korunur.
  EAPsum yalnız eksiksiz satırlarda; uç/sınır MLE ve tamamen eksik bireyler bastırılır.
- Yeni sayısal kayıtlar:16 birey yöntem/model grubu ve3 ek madde-MAP profili.
  EAP'nin4 kontrol grubu regresyon kanıtıdır; eski EAP/default çıktısı değiştirilmedi.
  Yeni çıkarımsal/GA-kapsama sertifikası:0.
- Yeni item-MAP profilleri: sabit-a1PL b-normal; ortak-a1PL ve2PL fiziksel a-lognormal,
  b mevcut kutuda düz. Diğer modellerin/default önsellerin yerine geçirilmez.
- R ortak-a önsel çarpımı kesin lognormal özdeşliğiyle eşlenmiştir; ham R logPrior,
  açık normalizasyon sabiti ve kayıtlı hedefin logPrior değeri birlikte saklanır.
- Madde-MAP gerçek bağımsız son çıktıları: tüm1000 1PL ve1200 2PL birey;
  gerçek R probtrace/iteminfo/testinfo/fscores. Python'da R katsayılarını puanlamak
  yalnız aktarım tanısıdır; bağımsız R çıktısı yerine kullanılmaz.
- Madde kalibrasyonu: Python6 (ilk3 fit tanı metadata'sı dış-hata öncesinde
  kaydedilmediğinden bir kez tekrarlandı), R4 (3profil + yanlış önsel sayımı düzeltilen
  tek ortak-a fit). Birey doğrulamasında item kalibrasyonu0, Monte Carlo0.
- İlk hatalar, yanlış-amaç ortak-a FAIL'i, yanlış tam-form eksik-SH çıktıları ve
  bütün ham düzeltme kayıtları EVIDENCE.json ve özgün Actions arşivlerinde saklanır.

## En büyük sayısal farklar

| Birey yöntemi | Theta max | Belirsizlik max |
|---|---:|---:|
| EAP | 2.371808e-11 | 1.856360e-11 |
| MAP | 2.426375e-6 | 7.013849e-5 |
| ML | 2.277495e-6 | 1.200370e-5 |
| WLE | 1.823397e-6 | 1.275338e-6 |
| EAPsum | 7.308376e-12 | 9.798717e-12 |

Bunlar koşullu, tanımlı referans satırlarıdır; ret sayıları/kimlikleri ayrı ham rapordadır.
SH tanımları README.md'dedir. Sayısal SE yakınlığı örnekleme kapsaması değildir.

| Madde-MAP profili | a/b max | LogLik farkı | Penalize amaç farkı | Gerçek R EAP max | Gerçek R TIF max |
|---|---:|---:|---:|---:|---:|
| 1PL_fixed | 2.876766e-6 | 2.118559e-7 | 2.839258e-9 | 1.862587e-6 | 1.738249e-6 |
| 1PL_common | 3.538785e-5 | 8.112829e-5 | 6.766752e-8 | 5.827311e-6 | 4.030396e-5 |
| 2PL | 2.327107e-5 | 4.947244e-6 | 1.656512e-8 | 9.332105e-6 | 2.275428e-5 |

## Doğrulanmış API/kaynaklar

- [Python mirt1.2.0 fscores](https://github.com/Cameron-Lyons/mirt/blob/v1.2.0/src/mirt/scoring/__init__.py)
- [R mirt1.48 fscores ve WLE/EAPsum kaynakları](https://github.com/philchalmers/mirt/blob/v1.48/R/fscores.internal.R)
- [R PRIOR sözdizimi](https://github.com/philchalmers/mirt/blob/v1.48/R/mirt.model.R)
- Warm (1989), Weighted likelihood estimation of ability in item response theory,
  Psychometrika54,427–450; iki kütüphanenin WLE kaynaklarının başvurusudur.

## Üretim sınırlamaları ve devir

Mevcut ML/3PL/4PL MAP, tüm eski sertifikalar, DIF/MIRT, EAP ve bilimsel kapılar değişmedi.
Yeni MAP madde SH/GA, klasik ML AIC/BIC/LRT çıkarımı açılmadı.
EAPsum eksikli değildir; bazı MLE örüntülerinde sonlu optimum yoktur.
MAP eğrilik belirsizliği posterior SS veya sıkçı örnekleme SH değildir.
Ortak-a1PL beş birey yöntemi için ayrı bir ek katsayı fikstürü sınanmamıştır;
genel2PL kod yolunun özel halidir, bağımsız sayısal kayıtlar test edilen katsayılarla sınırlıdır.

Shared UI, sunum yardımcıları, navigasyon, akademik raporlar ve merkezi kılavuza dokunulmadı.
UI temizliği birleşince bağımsız yöntem kontrolleri, no-refit cache, kişi grafikleri,
DOCX ve yeniden üretilebilir kod/manifest alanları entegre edilmeli ve test edilmelidir.
CSV/XLSX backend roundtrip testleri PR'dadır; mevcut ekran indirme akışı henüz doğrulanmadı.
Bu nedenle FULL PORTFOLIO / MERGE READY: NO; bilimsel backend: READY FOR INTEGRATION.
