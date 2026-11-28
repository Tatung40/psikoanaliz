"""Scientific scope of the equating & linking module (Policy D), derived from archived independent R evidence.

Evidence: validation/equating/r_reference_run_46173192602.txt and r_reference_run_46173780153.txt
(R 4.6.1; equate 2.0.9; plink 1.5.1; equateIRT 2.5.2). Numerical agreement on recorded deterministic
fixtures is not inferential validity; standard errors and confidence intervals are WITHHELD.
"""
CERT = "NUMERICALLY CERTIFIED / SCOPED"
LIMITED = "LIMITED EVIDENCE / NOT CERTIFIED"

CTT_SCOPE = [
    dict(Desen="EG, SG", Yöntem="Ortalama (eşit puan aralığı)", Durum=CERT, Referans="equate 2.0.9", Maks_fark="1.8e-15", Tolerans="1e-9"),
    dict(Desen="EG, SG", Yöntem="Doğrusal", Durum=CERT, Referans="equate 2.0.9", Maks_fark="4.8e-14", Tolerans="1e-9"),
    dict(Desen="EG, SG", Yöntem="Eşit yüzdelikli", Durum=CERT, Referans="equate 2.0.9", Maks_fark="5.3e-14", Tolerans="1e-9"),
    dict(Desen="EG, SG", Yöntem="Eşit yüzdelikli + loglinear ön düzgünleştirme", Durum=LIMITED, Referans="equate 2.0.9",
         Maks_fark="5.0e-9", Tolerans="1e-9", Not="R glm varsayılan yakınsama ölçütü (epsilon 1e-8) ile sınırlı; tolerans gevşetilmedi"),
    dict(Desen="NEAT", Yöntem="Ortalama: nominal ağırlık, Tucker, Levine (iç çapa), zincirleme", Durum=CERT, Referans="equate 2.0.9", Maks_fark="3.7e-14", Tolerans="1e-9"),
    dict(Desen="NEAT", Yöntem="Doğrusal: nominal ağırlık, Tucker, Levine (iç çapa), Braun–Holland, zincirleme; Levine gerçek puan",
         Durum=CERT, Referans="equate 2.0.9", Maks_fark="5.2e-14", Tolerans="1e-9", Not="Tucker/Levine/nominal: örneklem (N-1) momentleri (R equate kuralı)"),
    dict(Desen="NEAT", Yöntem="Eşit yüzdelikli: zincirleme", Durum=CERT, Referans="equate 2.0.9", Maks_fark="5.0e-14", Tolerans="1e-9"),
    dict(Desen="NEAT", Yöntem="Eşit yüzdelikli: frekans kestirimi", Durum=LIMITED, Referans="equate 2.0.9", Maks_fark="2.6e-9",
         Tolerans="1e-9", Not="Aynı algoritma yapısı; ~1e-9 düzeyindeki fark iki odaklı denemede açıklanamadı"),
]
IRT_SCOPE = [
    dict(Model="3PL, 2PL, GRM, GPCM, karma (3PL+GPCM)", Yöntem="Ortalama/Ortalama, Ortalama/Sigma, Haebara, Stocking–Lord (Q1 ve simetrik)",
         Durum=CERT, Referans="plink 1.5.1", Maks_fark="1.3e-6", Tolerans="1e-5 (plink sabitleri 6 ondalık yazdırır)"),
    dict(Model="1PL/Rasch, PCM", Yöntem="Ortalama kaydırma (A=1)", Durum=CERT, Referans="plink 1.5.1 (Mean/Mean, A=1)", Maks_fark="5.6e-7", Tolerans="1e-5"),
    dict(Model="3PL, 2PL, GRM, GPCM, karma; 1PL/PCM (A=1)", Yöntem="MTK gerçek puan eşitleme", Durum=CERT, Referans="plink 1.5.1",
         Maks_fark="1.1e-5", Tolerans="1e-4"),
    dict(Model="3PL, 2PL, GRM, GPCM, karma; 1PL/PCM (A=1)", Yöntem="MTK gözlenen puan eşitleme (Lord–Wingersky, sentetik popülasyon)",
         Durum=CERT + " (iç puanlar)", Referans="plink 1.5.1", Maks_fark="1.1e-5", Tolerans="1e-4",
         Not="En düşük puan: plink 0'a sabitler; bu modül Kolen–Brennan sürekleştirmesini korur (kırpma yok)"),
]
WITHHELD = {
    "NRM": "Bağlantılama WITHHELD (plink negatif/dejenere A üretti; olumsuz kanıt arşivlendi); puan eşitleme reddedilir (sıralı olmayan kategoriler).",
    "1PL/PCM serbest A (Haebara, Stocking–Lord, Ortalama/Sigma)": "Rasch tanımlamasını bozar (eğimler 1'den sapar); WITHHELD.",
    "Levine (dış çapa)": "R equate varsayılanı iç çapadır; dış çapa formülü R ile karşılaştırılmadı; WITHHELD.",
    "Ortalama eşitleme (farklı puan aralıkları)": "R equate ölçek oranlı eğim kullanır; reddedilir.",
    "Standart hatalar, güven aralıkları, bootstrap": "Kapsama kanıtı yok; WITHHELD.",
    "Dairesel yay (circle-arc), dengelenmiş tek grup, son düzgünleştirme": "Bu sürümde uygulanmadı / R'de belgelenmiş karşılığı yok; KAPSAM DIŞI.",
    "RSM": "plink'te ayrı model yok; R referansı yok; KAPSAM DIŞI.",
    "Çok gruplu / zincir bağlantılama, eşzamanlı kalibrasyon": "R desteği var (plink, equateIRT) ancak bu sürümde uygulanmadı; KAPSAM DIŞI.",
    "Çok boyutlu eşitleme": "KAPSAM DIŞI.",
}


def scope_label(kind, *args):
    if kind == "ctt":
        design, type_, method, degree = args
        if degree:
            return LIMITED + " (loglinear ön düzgünleştirme)"
        if method == "frequency estimation":
            return LIMITED + " (frekans kestirimi)"
        return CERT + f" — KTK {design}; R equate 2.0.9"
    family, method, symmetric = args
    if kind == "link":
        return CERT + f" — {family}; {method}; R plink 1.5.1"
    return CERT + f" — {family}; bağlantılama {method}; eşitleme motoru R plink 1.5.1 ile (Stocking–Lord / A=1) doğrulandı"
