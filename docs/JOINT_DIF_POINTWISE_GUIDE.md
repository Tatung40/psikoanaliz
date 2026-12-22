# Ortak 3PL/4PL DIF: asimptotik konservatif sınır düzeltmesi

Bu yöntem, sabit ve düzenli her gerçek sıfır hipotezi parametresinde noktasal
asimptotik konservatif çıkarım sağlar. Kullanılan karışım LR'nin gerçek sıfır
dağılımı değildir; Gauss konisi limitini stokastik olarak üstten sınırlayan
bir referanstır. Sonlu örneklemde kesinlik, en güçlü test veya en elverişsiz
dağılım iddiası yoktur. Bilgi sıfıra giderken veya hesaplama sınırlarına
yaklaşırken tekdüze geçerlik ileri sürülmez.

## Hipotez ve kapsam

Kapsam 12 ikili madde, üç bağımsız grup, önceden belirlenmiş iki incelenen
madde ve kalan maddelerin eşit çapa parametreleridir. Çapalar da kestirilir.
Referans dağılımı N(0,1); diğer grupların ortalama ve varyansları serbesttir.
Her maddeye özgü sıfır hipotezinde diğer incelenen madde serbest kalır.
Omnibus eğim ve konumu birlikte, uniform konumu eşit eğimler altında,
nonuniform eğimi serbest konumlar altında sınar. Uniform etki yorumu eşit
eğim varsayımına bağlıdır. İkili alt modeller ayrı ikili estimandlardır.
Serbestlik derecesi saklanan H1−H0 parametre sayısı farkıdır: üç grupta
4/2/2, ikili alt modellerde 2/1/1.

Tüm alt modellerde alt asimptotlar gruplar arasında eşittir. 3PL'de 12
serbest ortak g vardır, u=1 sabittir; 4PL'de 12 g ve 12 u vardır.
Bu yüzden m sırasıyla 12 ve 24 olarak sabittir. Gözlenen etkin sınır
sayısına veya sadece incelenen maddeye göre azaltılmaz.

    p = 0.5 Pr(chi2_(df+m-1) >= LR) + 0.5 Pr(chi2_(df+m) >= LR)

## Varsayımlar ve sayısal uygunluk

Matematiksel varsayımlar: tanımlanabilir marjinal model, pozitif grup
oranları, pozitif tanımlı etkin artık Fisher bilgisi, tutarlı global
olabilirlik maksimumları veya olabilirlik kaybı o_p(1) olan sayısal
yaklaşımlar ve ihmal edilebilir sayısal yaklaşım hatası. Yazılımın yakınsama
bayrağı bunları tek başına kanıtlamaz. Zayıf tanımlanabilirlik ciddi bir
sınırlamadır. Sabit 61 düğüm kullanımı tek başına asimptotik ihmal
edilebilirlik teoremi değildir; kayıtlı GH201 karşılaştırması sayısal tanıdır.

Operasyonel kontroller: başarılı yakınsama; sonlu olabilirlikler ve
negatif olmayan imzalı LR; fiziksel native/common KKT ≤1e-5/kişi;
pozitif eğrilik ve etkin artık bilgi; koşul sayısı ≤1e8; eğrilik kararlılığı
≤.001; olabilirlik eşleme farkı ≤1e-5; aynı veri, model, katsayı,
quadrature, kaynak ve ortam kimliği. Üretim Python çekirdeğinin aynı fiziksel
noktalardaki olabilirlik, skor ve KKT aritmetiği, kaynak ve sürüme bağlı
bağımsız R CI sertifikasıyla sınanır; bu sertifika kullanıcı verisini içermez.

Gerçek model sınırları g=0 ve u=1 olabilir. Hesaplama kutusunun a=.1/5,
|b|=6, g=.5 ve u=.5 duvarlarında sonuç verilmez. Yerel kovaryans ridge'i,
tekil bilgi, g≥u veya g=u=.5 düzleşmesi de sonucu engeller. Etkinlik için
1e-6 toleransı yalnız sayısal tanıdır; tekdüze ayırma sabiti değildir.
Negatif LR sıfıra kırpılmaz. Başarısız kontrollerden sonra başka bir p
referansına geçilmez.

Yeni kestirimler için aynı kestirime ait fiziksel KKT, tam ve etkin artık
bilgi ile değişmez kimlik kaydı gerekir. Eksik kayıtta güvenilir p-değeri
hesaplanamadığı açıklanır. Kaynak/sürüm CI sertifikası sayısal çekirdeği
doğrular; kullanıcının kestirimine ait tanıların yerine geçmez. Üretim yolunda
R modeli yeniden kestirilmez. Koşulları geçmiş veriye göre onaylayan bir
seçilim iddiası yoktur.

## Çoklu karşılaştırmalar ve raporlama

Her üç-grup DIF ailesi iki madde içerir (M=2). Her ailede üç ikili
karşılaştırmanın iki maddesi birlikte planlanır (M=6). Aileler birbiriyle
birleştirilmez. Eksik/uygunsuz üye içeride p=1 yuvasını korur; aile
küçülmez. Sıralı p değerleri Holm'da M−k+1 ile çarpılır, birikimli
maksimum ve 1 üst sınırı uygulanır. Eksik üyeler kullanıcı tablosunda
boş kalır. Sabit sonlu ailede bu işlem, keyfi bağımlılık altında noktasal
asimptotik FWER kontrolünü korur.

Ana sonuç tablosu LR, df, p ve Holm değerlerini gösterir. Motor, sürüm,
geliştirme durumu, hash, satır bazında yakınsama veya tekrarlanan kestirim
yöntemi normal tablo ve dışa aktarımlara taşınmaz; teknik ayrıntılar bu
kılavuz ve yeniden üretilebilirlik kayıtlarında tutulur. p değeri madde yanlılığının
kanıtı veya otomatik madde silme önerisi değildir. Arşivdeki 3PL 10/9
ve 4PL 6/4 ham/Holm sayıları yalnız değişmez LR'lerin aritmetik regresyon
kontrolüdür; tüm satırların yeni hesaplama-duvarı/aynı-kestirim tanılarından
geçtiğini veya sonlu örneklem kalibrasyonunu göstermez.

English scope: pointwise asymptotically conservative at each fixed regular
null parameter, conditional on the stated likelihood/cone assumptions.
No uniform, finite-sample, exact-mixture or optimality claim is made.
Proof and reproducibility: validation/boundary_cone/POINTWISE_BOUND_PROTOCOL.md;
arithmetic-only R comparison: validation/evidence/joint_dif_pointwise/ARITHMETIC_CROSSCHECK.json.
