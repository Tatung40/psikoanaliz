# Kalan doğrulama gereksinimleri — çalıştırılmamış sonraki adımlar

Bu liste yeni bir sertifika veya sonuçlara göre gevşetilmiş kabul planı değildir.
İlk ucuz batch'te yeni Monte Carlo yoktur. Uygulanamayan çıktı ile doğrulanmamış çıktıyı ayırır.

| Aile / çıktı | Tam neden / en küçük sonraki kontrol |
|---|---|
| Madde SH/GA, özellikle MAP | Penalize eğrilik posterior belirsizliğidir; otomatik olarak MAP örnekleme kovaryansı değildir. Mevcut P1/P4-C1 kapıları korunur. Önce gerçek serbest-parametre merkezinde tüm ortak bilgi/kovaryans ve doğru delta dönüşümü için arşivlenmiş R objesi gerekir; yalnız sabit/non-estimated katsayılardan kovaryans icat edilemez. Sayısal eşleşme yeni GA kapsaması değildir. |
| Yeni çıkarımsal kapsam | Gerekirse mevcut önkayıtlı bias/coverage/Type-I/power ve dataset-cluster MCSE kapılarıyla ayrı, bağımsız onay protokolü gerekir. Bu batch böyle kampanya başlatmadı; mevcut başarısız çalışmalar tekrar edilmez. |
| RSM ek birey yöntemleri | Mevcut EAP/WLE ve #247 SH kanıtı zaten kullanılabilir. MAP/MLE/EAPsum için gerçek serbest-σ ölçeği ve R tanımı ayrıca eşleştirilmelidir; unit-variance 1PL ile sessiz özdeşleştirilmez. |
| MIRT ek yöntem/SH/GA | Mevcut numerik kayıtlar ve 3D MNRM sabit-parametre doğrulaması korunur. MIRT WLE varsa gerçek çok boyutlu hedef/SH matrisi R API'sinden doğrulanmalıdır; keyfî skaler bilgi indirgemesi yapılamaz. Hessian karşılaştırması GA kapsaması sağlamaz. |
| NRM EAPsum | Sayısal kategori kodlarının otomatik ordinal toplamı nominal yeniden etiketlemeye değişmez değildir. Açık, anlamlı puan ağırlıkları tanımlanmadan destek iddia edilmez; matematiksel olarak tüm puanlı nominal modellerin imkânsızlığı ileri sürülmez. |
| EAPsum eksik veri | Aynı toplam farklı gözlenen madde formlarını temsil eder. Bu batch yalnız eksiksiz-form score posteriorunu doğruladı; yanıt-örüntüsü EAP veya atama ile ikame edilmez. |
| NRM madde uyumu | Ordinal ham-puan S-X2/Infit/Outfit uygunluğu varsayılmaz. Belgelenmiş nominal R alternatifi, uygun sıfır hipotezi ve gerekli size/power kanıtı olmadan p açılmaz. Yokluğu matematiksel imkânsızlık sayılmaz. |
| Eşitleme SEE/GA | Geçerli gerçek madde kovaryansı, çapa belirsizliği ve aynı eşitleme estimandı gerekir. Önce sağlanan, geçerli kovaryansla R propagation hesabı karşılaştırılabilir; bu kovaryansın örnekleme geçerliliği veya GA kapsaması ayrıca kanıt gerektirir. |
| MFRM kapalı beş grup | Etkileşim LR/ZSTD/katsayı/SH ve dört-yüzey modeli için mevcut R yakınsama/kanıt eksikliği korunur. Uygun yakınsamış referans olmadan kapı açılmaz; başarısız TAM örneği genel matematiksel imkânsızlık değildir. |
| DIF genel hata kontrolü | Sayısal Lord/Wald/LR uyumu genel FWER kontrolü değildir. Tarama çıktıları ile çıkarımsal sertifikalar ayrıdır; yeni p/GA açılmadı. |
| G Kuramı / eksik veri | Tekil REML tasarımları, kanıtsız PRMSE/VAR/genel MV kapsamı; tekli atama belirsizliği/Rubin pooling gibi mevcut kapsam dışları korunur. Normal EM/Little asimptotik varsayımları doğrudan veriden kanıtlanmış sayılmaz. |
| Diğer modüller | Mevcut KTK, puanlayıcı, boyutluluk ve yerel bağımsızlık kayıtları yeniden sertifikalanmadı. 30 puanlayıcı sertifikası ve mevcut diğer kapılar korunur; kapsam dışı bütün kombinasyonlar için genel R eşdeğerliği iddia edilmez. |

Burada 12 başlık vardır; bunlar birbirinden bağımsız, evrensel çıktı hücreleri değildir.
Bu sayıyı küresel olarak kapalı çıktı sayısı gibi sunmak yanlış olur.
Yeni protokol gerekirse önce gerçek API/estimand, mevcut uygulanabilir eşikler, serbest-parametre
haritası, sınır/tekillik ve başarısızlık politikası sabitlenir; sonra en küçük yeterli deney yapılır.
Policy D gereği köklü yöntem sınırlılıklarını ortadan kaldırmak için yeni istatistik icat etme zorunluluğu yoktur.
