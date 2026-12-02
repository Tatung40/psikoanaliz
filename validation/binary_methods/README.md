# İkili MTK kestirim yöntemleri — bağımsız sayısal doğrulama

## Kapsam ve izolasyon

Çalışma dalı: `feature/binary-estimation-methods`. Mevcut ML, 3PL/4PL MAP,
EAP, DIF ve MIRT yolları değiştirilmez. Phase A arşivinin ardından modüller ortak UI ve raporlara bağlanır;
üretim sözleşmesi ve çıkarım sınırları PRODUCTION_INTEGRATION.md'dedir.
Bu belge ayrı yöntem belgesidir; merkezi kullanıcı kılavuzu değiştirilmez.

## Birey yöntemleri

`core.irt_binary_methods.person_scores(outcome, responses, method=..., identifiers=...)`
tek boyutlu 1PL–4PL için mevcut kalibre edilmiş modeli kullanır; hiçbir madde uyumu çağırmaz.

| Yöntem | Amaç | Belirsizlik | Güvenli sınır |
|---|---|---|---|
| EAP | Yanıt örüntüsüne koşullu posterior ortalaması | Posterior SS | Eski GH241/121/481 yolu aynen delege edilir; eski eksiksiz-veri kuralı korunur |
| MAP | N(0,1) önselli log-posterior modu | Ters gözlenen log-posterior eğriliği | ±6 sınır, iki-adımlı durağanlık denetimi; sınır/başarısız satır bastırılır |
| MLE | Gözlenen yanıtların log-olabilirlik maksimumu | Gözlenen maddelerin beklenen Fisher bilgisi | Uç örüntüde sonlu değer uydurulmaz; sınır/başarısız satır bastırılır |
| WLE | Warm ağırlıklı logL + .5 log I | Gözlenen maddelerin beklenen Fisher bilgisi | R varsayılan ağırlıklı-amaç eğriliği SH ile karıştırılmaz |
| EAPsum | Lord–Wingersky toplam-puan dağılımına koşullu posterior ortalaması | Toplam-puana koşullu posterior SS | Örüntü EAP değildir; R eksik-yanıt kısıtı nedeniyle eksikli seçenek kapalı; GH241/481 denetimi |

MAP/MLE/WLE eksik yanıtları olabilirlikten dışlar, yanıt/madde yerine koymaz.
Tamamen eksik birey kimliği/sırası korunur ama yetenek ve belirsizlik bastırılır.
Kimlikler benzersiz, eksiksiz ve aynı sırada olmalıdır. Birey yöntemi değiştirmek
madde kestirimini veya madde parametrelerini değiştirmez. Kalibrasyon belirsizliği
bu koşullu birey belirsizliklerine dahil değildir; GA kapsaması sertifikası yoktur.

## İlave madde-MAP profilleri

`core.irt_binary_item_map.fit_binary_item_map` yalnız yeni 1PL/2PL MAP profillerini
gerçek yerel `mirt.fit_mirt(priors=...)` API'siyle çalıştırır.

- Sabit-a 1PL: a=1, b~N(0,2).
- Ortak serbest-a 1PL ve 2PL: fiziksel a~LogNormal(0,.5), b mevcut [-6,6] kutusunda
  düz önsel. Bu profil, 3PL/4PL'nin mevcut b-normal önseliyle aynı olarak adlandırılmaz.
- Ortak-a eşitlik kısıtında Python'un madde başına önsel çarpımı korunur.
  R'nin bağlı koordinat başına bir önsel sayması için kesin lognormal çarpım
  dönüşümü COMMON_A_AMENDMENT.json'da kayıtlıdır. Yoğunluk sabiti açıkça raporlanır;
  kestirim amacı değiştirilmez.
- Latent N(0,1), fiziksel a/b sınırları ve varsayılan çözüm ayarları korunur.
- MAP noktasındaki LogLik klasik ML maksimumu değildir. Klasik AIC/BIC/LRT,
  madde SH/GA geçerliliği veya kapsama sertifikası bu çalışmadan çıkarılmaz.

## Gerçek bağımsız R referansı

Python mirt1.2.0 ve R mirt1.48 kullanılır. Sabit madde katsayıları ve yanıtlar
mevcut irt_b10/irt_b11 arşivlerinden alınır. 39 tanısal satır/model: ilk32 yanıt,
iki uç örüntü, dört önceden belirlenmiş eksik maskesi, bir tamamen eksik satır.
Uygulanamaz satırlar kayıtlı ret politikasıyla korunur; sessiz çıkarma yapılmaz.

R `fscores(expected.info=TRUE)` eksik örüntülerde tam formun bilgisini kullanır.
Bu nedenle yalnız bu satırlarda, aynı sabit katsayıların gözlenen madde alt-modeliyle
gerçek R API'si çağrılır. Eski tam-form sonuçları da saklanır.
Madde kalibrasyonu yapılmaz. EAP/EAPsum ve geçen diğer puanlamalar tekrar üretilmez;
özgün R çıktıları arşivden yeniden kullanılır.

Madde-MAP son karşılaştırması gerçek R `probtrace`, `iteminfo`, `testinfo` ve
`fscores` çıktılarını R'nin kendi kalibrasyon noktasında değerlendirir.
Python motorunu R katsayılarında değerlendirmek yalnız aktarım tanısıdır;
bağımsız R kanıtı diye sunulmaz.

## Tekrar üretilebilir komutlar

İlk sabit-parametre referansı:
`python -m validation.binary_methods.compare OUTPUT`

R çıktıları önceden mevcutsa (R veya madde uyumu çalıştırmaz):
`python -m validation.binary_methods.compare OUTPUT CACHED_REFERENCE`

İlave madde-MAP ilk protokolü:
`python -m validation.binary_methods.item_map OUTPUT`

Ortak-a düzeltmesi yalnız kayıtlı özgün sonuçlar mevcutken ve açık talimatla:
`python -m validation.binary_methods.finish CACHED_MAP OUTPUT`.
Bu son komut bir R ortak-a uyumu yapar; sıradan arşiv/CI kontrolünde kullanılmaz.

Backend testleri:
`python -m pytest -q tests/test_binary_methods.py`

## Entegrasyon kontrol noktası

UI temizliği birleşince güncel main ile senkronize ol; eski UI değişikliklerini geri
getirme. Madde ve birey yöntemi kontrollerini bağımsız bağla; birey yöntemi kalibrasyon
cache anahtarına girmesin. Yeni yöntem/belirsizlik alanlarını ekran, grafik, DOCX,
CSV/XLSX, kod ve manifestlerde aynı sonuç nesnesinden aktar. EAP varsayılanını,
çıkarım kapılarını, ham sonuçları ve eski sertifikaları koru. Gerçek dışa aktarımları,
rerun/cache ve değişen-ayar geçersizleştirmesini test et. Bu entegrasyon ve zorunlu
exact-head CI geçmeden PR hazır veya portföy tamamlandı sayılmaz.

## Entegrasyon için dar arayüz sözleşmesi

- Madde-MAP: yeni fonksiyon; eski ML veya 3PL/4PL MAP yönlendirmesini değiştirme.
- Birey puanlama: `person_scores` yalnız türetilmiş sonuçtur, yeni kalibrasyon değildir.
  Ortak sonuç-yakalama/cache sınıflandırmasında POSTPROCESS olarak ele alınmalıdır.
- `identifiers` ve yanıt satırları aynı sıradadır; bastırılan satırlar yerinde tutulur.
- SH alanı ham uyumluluk alanıdır; sunumda `Belirsizlik türü` ile seçili yöntemin
  doğru terimini göster. MAP eğriliğini posterior SS veya örnekleme SH diye etiketleme.
- DOCX veya diğer raporları bu dalda değiştirme. Yeni person yöntemi/önsel profilinin
  provenance ve çıktı-cache alanlarını UI temizliği sonrası birlikte ekle.
