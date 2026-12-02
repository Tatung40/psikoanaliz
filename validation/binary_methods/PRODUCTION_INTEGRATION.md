# İkili kestirim portföyü — üretim entegrasyonu

Policy D uygulanır. Bağımsız sayısal kanıt: değiştirilmeyen `EVIDENCE.json`;
16 yeni birey-yöntem/model grubu ve 3 madde-MAP profili. Eski EAP karşılaştırmaları
regresyon kanıtıdır; yeni çıkarımsal sertifika verilmez.

| Madde modeli | ML | MAP | Varsayılan |
|---|---|---|---|
| 1PL, sabit a=1 | Mevcut motor | b~N(0,2) | Ortak-a ekranı varsayılanı korunur |
| 1PL, ortak serbest a | Mevcut eşitlik kısıtı | a~LogNormal(0,.5), b düz kutu önseli | ML |
| 2PL | Mevcut motor | a~LogNormal(0,.5), b düz kutu önseli | ML |
| 3PL | Mevcut sınırlı yol | Mevcut varsayılan önseller | MAP |
| 4PL | Mevcut sınırlı yol | Mevcut varsayılan önseller | MAP |

Yeni madde-MAP profilleri `fit_binary_item_map` üzerinden çağrılır. Önsel çarpımı,
kutular ve ortak-a tanımlaması değiştirilmez. Yeni 1PL/2PL MAP profillerinde madde
SH/GA, küresel çıkarım ve madde-uyum p değerleri kapalıdır. MAP noktasındaki AIC/BIC
betimseldir; klasik ML seçimi veya Wilks testi değildir. Eski 3PL/4PL kapıları aynıdır.

Birey kontrolü madde kontrolünden bağımsızdır; varsayılan **EAP** kalır.
EAP mevcut GH241 yoluna aynen delege edilir. MAP, MLE, WLE ve EAPsum,
kalibre edilmiş nesnede çalışır; yöntem değişimi madde kestirimini çağırmaz.
Yöntem ve belirsizlik tanımı tablolara, CSV/XLSX/ZIP/DOCX ve grafiklere taşınır.

- MAP: ters gözlenen log-posterior eğriliği; posterior SS veya frekansçı örnekleme SH değildir.
- MLE/WLE: gözlenen maddelerin beklenen Fisher bilgisine koşullu SH.
  WLE'nin R varsayılan ağırlıklı-amaç eğriliği SH'siyle eşit olduğu iddia edilmez.
- EAPsum: toplam puana koşullu posterior SS; örüntü EAP'si değildir.
- EAPsum eksik yanıtta reddedilir. Diğer yöntemlerin mevcut eksik-yanıt davranışı korunur.
- Tamamen eksik kişilerin kimliği/sırası korunur; yanıt-temelli puan/belirsizlik verilmez.
- Uç veya sınırdaki MLE'de sonlu yetenek uydurulmaz. KKT ve aralık kapıları değişmez.
- Koşullu birey belirsizliği kalibrasyon belirsizliğini veya GA kapsamasını sertifikalandırmaz.

## Cache ve tekrarlanabilirlik

Madde anahtarı veri/kimlik/sıra, kategori kodlaması, madde yöntemi, 1PL tanımlaması
ve çözüm ayarlarını kapsar; birey yöntemi bu anahtara girmez.
Birey anahtarı madde anahtarı, puanlama sürümü ve seçili yöntemi kapsar.
Session dışına fit veya puan taşınmaz. Yönteme geri dönüldüğünde gerçek özgün
üretici kaydı içe alınır; sahte üretici oluşturulmaz. Kayıt hatası başarıya çevrilmez.
DOCX ve paket anahtarları seçili yöntemi/gerçek kişi içeriğini kapsar.

`tests/test_binary_methods_ui.py`: gerçek yerel puanlama, seçici yönlendirme,
cache/oturum izolasyonu, ret kapıları, gerçek dosyalar ve dondurulmuş bağımlılıkla
Python replay. `validation/browser_binary_methods_integration.py`: gerçek
`app.py` + Chromium, değiştirilmeyen arşiv katsayılarıyla test-sürecine özel fit
cache'i; beş kişi yöntemi, tüm kişi satırları, dosyalar, DOCX ve betik replay.
Bunlar yazılım entegrasyon kontrolleridir; yeni kalibrasyon veya bilimsel doğrulama
deneyi değildir. Test cache'i beklenmeyen veri/model çağrısını reddeder.
