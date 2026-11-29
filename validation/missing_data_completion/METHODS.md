# Eksik veri — Phase A yöntem ve entegrasyon notları

Bu belge ayrı yöntem dokümanıdır; merkezi kullanıcı kılavuzu ve UI Phase B'ye bırakılır.
Kalıcı Policy D geçerlidir. Sayısal referans eşdeğerliği çıkarımsal sertifika değildir.

## Veri bütünlüğü
Gerçek eksiklik yalnız orijinal NA/None/NaN maskesinden sayılır. A/B/C/D ve diğer etiketler sayısal dönüştürme başarısız diye kayıp sayılamaz. Nominal kodlar başarı sırası/uzaklık değildir. Numerik kodlu nominal veri yalnız değerlerinden belirlenemez; NRM yolu veya açık değişken şeması gerekir. Seçilmeyen sütunlar, kimlikler, indeks ve gözlenen hücreler korunur. Sonsuz sayılar kayıp değildir ve reddedilir.

## Mevcut tek atama API'si
core.missing_imputation.diagnose / apply mevcut çağrılarla geriye uyumludur; apply isteğe bağlı açık variable_types şeması da alır.
- keep: hiçbir atama yok.
- listwise: yalnız seçili sütunlara göre tam kayıt; dışlanan satırlar açıkça değişir.
- zero: yalnız sayısal puanlama kararı; kayıp=yanlış varsayımı araştırmacının sorumluluğunda.
- mode: mevcut sklearn SimpleImputer most_frequent; nominal etiketler, nullable ve kategori sütunları korunur. Eşit sıklıkta kategori için kütüphanenin küçük değer kuralı; sıralı başarı yorumu yok.
- median/KNN: sayısal tek atama; nominal etiketlerde kapalı. İkili veride kesirli sonuç için açık 0.5 yuvarlama onayı. Tamamen boş sütuna sahte kategori atanmaz. KNN tüm eksik satırlarda gözlenen sütun ortalamasına dönebilir; bu bilgi kazanımı değildir.
Tek atama dağılımı/ilişkileri değiştirebilir ve belirsizliği küçültebilir; geçerli p/GA veya mekanizma tanısı üretmez.

## Deterministik regresyon
core.missing_regression.regression_impute(frame,targets,predictors,variable_types=...).
Hedefler açık continuous; yordayıcılar continuous veya 0/1 binary. Otomatik dummy/ordinal kodlama yok.
Her hedef için ORİJİNAL veride gözlenen hedef/yordayıcı tam kayıtları kullanılır, eğitim N'i raporlanır; çıktı satırları silinmez. Atanacak hedef satırının yordayıcısı eksikse yöntem reddeder; zincirleme atama yapılmaz.
statsmodels OLS QR, merkezlenmiş/standartlaştırılmış tam-rank tasarım; katsayılar özgün ölçeğe döndürülür. Standardize tasarım koşul sayısı <=1e8; artık serbestlik derecesi >0.
Artık çekilişi yok; yalnız koşullu ortalama doldurulur. Katsayı/RMSE/R2 betimseldir; atama sonrası SE/CI/p veya multiple-imputation geçerliliği sunulmaz.

## Gaussian EM ve Little MCAR
Yalnız açık sürekli değişken şeması ve normal-model varsayımı altında.
EM: gözlenen çok değişkenli normal olabilirliğin ML kestirimi; gözlenmeyen hücrelerin koşullu beklenen yeterli istatistikleri. Covariance çıktısı değişkenlerin ML kovaryansıdır, parametre kestirim kovaryansı/SH değildir.
Pozitif tanımlılık, tanımlanabilirlik, sonlu amaç ve yakınsama zorunlu; ridge/pseudoinverse ile geçerlilik üretilmez. Tamamen boş satırlar bilgi taşımaz; sayılır, olabilirlikten ayrılır ve doldurulmaz.
Little: normal ML ortalama/kovaryansıyla örüntü ortalamalarının kuadratik farkı; df=sum(p_pattern)-p. Chi-square p yalnız belirtilen normal/asimptotik koşullar ve geçerli uyum altında kullanılabilir. Red MAR/MNAR ayrımı değildir; reddetmeme MCAR kanıtı değildir. Sayısal R testi, Tip-I/coverage sertifikası değildir.
Sürekli joint-normal modelin doğru belirtimi ve kayıp mekanizmasının gözlenen-olabilirlik için göz ardı edilebilirliği ayrıca varsayılır; oranlardan saptanamaz.

## Kapsam dışı
MICE, PMM, missForest, multilevel atama, Rubin pooling ve generic FIML bu geliştirmede yoktur. FIML veri çerçevesini doldurma değil, analize özgü gözlenen olabilirlik yöntemidir. Mevcut IRT/DIF motorlarının eksik-veri kapıları değiştirilmez.

## Phase B sözleşmesi
Claude UI temizliği birleştirilmeden app.py, ui/, navigasyon, ortak sunum ve merkezi kılavuz değişmez. Yeni motorlar bağımsız API'dir; mevcut yöntem menüsüne sessizce eklenmez. Sonrasında güncel main üzerine entegrasyon; gerçek veri/ayar/maskeyle cache geçersizleştirme, sonuç/uyarı/indirme tutarlılığı ve temiz UI politikasına uyum gerekir.

apply(...,variable_types=...) isteğe bağlı açık sütun şemasıdır. Sayısal kodlu nominal/sıralı veri bildirildiğinde median/KNN/zero reddedilir; yalnız etiket koruyan keep/listwise/mode uygulanır. Geriye uyumlu çağrıda kategori yapısı değerlerden kesin olarak çıkarılamaz; Phase B bu şemayı kullanıcıdan almalıdır.
