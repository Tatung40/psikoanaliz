"""Scientific scope of the equating & linking module (Policy D), derived from archived independent R evidence.

Evidence: validation/equating/r_reference_run_46173192602.txt, r_reference_run_46173780153.txt and the
separately registered gap-closure run r_reference_gap_run_46183580176.txt (R 4.6.1; equate 2.0.9; plink 1.5.1;
equateIRT 2.5.2). Numerical agreement on recorded deterministic
fixtures is not inferential validity; standard errors and confidence intervals are WITHHELD.
"""
CERT = "NUMERICALLY CERTIFIED / SCOPED"
LIMITED = "LIMITED EVIDENCE / NOT CERTIFIED"

CTT_SCOPE = [
    dict(Desen="EG, SG", Yöntem="Ortalama (eşit veya farklı puan aralığı; eğim = aralık oranı), doğrusal, eşit yüzdelikli, dairesel yay",
         Durum=CERT, Referans="equate 2.0.9", Maks_fark="5.3e-14", Tolerans="1e-9", Not="Örneklem (N-1) momentleri; eşit olmayan N fixture ile doğrulandı"),
    dict(Desen="EG, SG", Yöntem="Eşit yüzdelikli + loglinear ön düzgünleştirme", Durum=CERT + " (yüksek hassasiyetli R referansı)",
         Referans="equate 2.0.9 sf() + glm(epsilon=1e-12)", Maks_fark="5.0e-14", Tolerans="1e-9",
         Not="R varsayılanı (glm epsilon 1e-8) ile 2.5e-9: R'nin erken durması; varsayılan-R eşdeğerliği iddia edilmez"),
    dict(Desen="CB", Yöntem="Ortalama, doğrusal (iki sıralama momentleri eşit ağırlıkla)", Durum=CERT, Referans="equate 2.0.9 design='cb'", Maks_fark="4.6e-14", Tolerans="1e-9"),
    dict(Desen="NEAT", Yöntem="Ortalama/doğrusal: nominal ağırlık, Tucker, Levine (iç ve dış çapa), Braun–Holland, zincirleme; Levine gerçek puan (iç/dış)",
         Durum=CERT, Referans="equate 2.0.9", Maks_fark="5.2e-14", Tolerans="1e-9"),
    dict(Desen="NEAT", Yöntem="Eşit yüzdelikli: frekans kestirimi, zincirleme; dairesel yay (5 yöntem)", Durum=CERT, Referans="equate 2.0.9",
         Maks_fark="7.6e-14", Tolerans="1e-9", Not="equate equip ters çevirme kuralları (10 ondalık yüzdelik sıra, sıfır frekans ortalaması)"),
]
IRT_SCOPE = [
    dict(Model="3PL, 2PL, GRM, GPCM, karma (3PL+GPCM)", Yöntem="Ortalama/Ortalama, Ortalama/Sigma, Haebara, Stocking–Lord (Q1 ve simetrik)",
         Durum=CERT, Referans="plink 1.5.1", Maks_fark="1.3e-6", Tolerans="1e-5 (plink sabitleri 6 ondalık yazdırır)"),
    dict(Model="2PL/3PL", Yöntem="Ortalama/Geometrik ortalama", Durum=CERT, Referans="equateIRT 2.5.2", Maks_fark="4.0e-15", Tolerans="1e-6"),
    dict(Model="1PL/Rasch, PCM", Yöntem="Ortalama kaydırma (A=1); 1PL: Haebara ve Stocking–Lord (A=1)", Durum=CERT,
         Referans="plink 1.5.1; equateIRT 2.5.2 (itmp=1)", Maks_fark="2.8e-8", Tolerans="1e-5 / 1e-6"),
    dict(Model="3PL, 1PL (≥3 form)", Yöntem="Doğrudan, zincir, ters zincir, ağırlıksız bisektör; zincir gerçek puan eşitleme",
         Durum=CERT, Referans="equateIRT 2.5.2 alldirec/chainec/bisectorec/score", Maks_fark="2.4e-8", Tolerans="1e-6"),
    dict(Model="3PL, GRM (3 grup)", Yöntem="Çok gruplu ardışık bağlantılama (çift sabitleri)", Durum=CERT, Referans="plink 1.5.1", Maks_fark="1.2e-6", Tolerans="1e-5"),
    dict(Model="NRM", Yöntem="Haebara (Q1 ve simetrik)", Durum=CERT + " (yalnız plink belgelenmiş act.nrm örneği)", Referans="plink 1.5.1",
         Maks_fark="4.6e-7", Tolerans="1e-5", Not="Üretimde EXPERIMENTAL: az çapalı sentetik veride plink dejenere A üretti"),
    dict(Model="3PL, 2PL, GRM, GPCM, karma; 1PL/PCM (A=1)", Yöntem="MTK gerçek puan eşitleme", Durum=CERT, Referans="plink 1.5.1",
         Maks_fark="1.1e-5", Tolerans="1e-4"),
    dict(Model="3PL, 2PL, GRM, GPCM, karma; 1PL/PCM (A=1)", Yöntem="MTK gözlenen puan eşitleme (Lord–Wingersky, sentetik popülasyon)",
         Durum=CERT + " (iç puanlar)", Referans="plink 1.5.1", Maks_fark="1.1e-5", Tolerans="1e-4",
         Not="En düşük puan: plink 0'a sabitler; bu modül Kolen–Brennan sürekleştirmesini korur (kırpma yok)"),
]
WITHHELD = {
    "NRM puan eşitleme; NRM Ortalama/Ortalama, Ortalama/Sigma, Stocking–Lord": "Sıralı olmayan kategoriler; anlamlı beklenen puan/konum yok. Sentetik az çapalı fixture'da plink negatif/dejenere A üretti (olumsuz kanıt korundu).",
    "1PL/PCM serbest A (Haebara, Stocking–Lord, Ortalama/Sigma)": "Rasch tanımlamasını bozar; plink serbest A ile eğimleri değiştirmeden ölçekler (tutarsız); WITHHELD.",
    "Ağırlıklı bisektör, standart hatalar, güven aralıkları, bootstrap": "Kovaryans/kapsama kanıtı yok; WITHHELD.",
    "CB eşit yüzdelikli": "equate bu yolda iki grubun yalnız X marjinallerini eşler (X→Y değil); belgelenmiş geçerli yöntem değil; KAPSAM DIŞI.",
    "Son düzgünleştirme (kübik spline)": "equate/plink/equateIRT'de yok (yalnız Equating Recipes, C); KAPSAM DIŞI.",
    "Çekirdek (kernel) eşitleme": "R desteği var (kequate) ancak bu sürümde uygulanmadı; UYGULANMADI.",
    "Eşzamanlı çoklu form bağlantılama (equateMultiple)": "R desteği var (equateMultiple) ancak bu sürümde uygulanmadı; UYGULANMADI.",
    "Çok kategorili zincir/bisektör (equateIRT)": "equateIRT yalnız iki kategorili; çok kategorili için yalnız plink çift sabitleri doğrulandı.",
    "RSM": "plink/equateIRT'de ayrı model yok; R referansı yok; KAPSAM DIŞI.",
    "Çok boyutlu eşitleme": "KAPSAM DIŞI.",
}


def scope_label(kind, *args):
    if kind == "ctt":
        design, type_, method, degree = args
        if degree:
            return CERT + " — loglinear ön düzgünleştirme; yüksek hassasiyetli R referansı (glm epsilon 1e-12); varsayılan-R eşdeğerliği iddia edilmez"
        return CERT + f" — KTK {design}; R equate 2.0.9"
    family, method, symmetric = args
    if kind == "network":
        return CERT + f" — {family}; {method}; doğrudan/zincir/bisektör R equateIRT 2.5.2"
    if "NRM" in family:
        return "EXPERIMENTAL — NRM Haebara; R plink eşdeğerliği yalnız belgelenmiş act.nrm örneğinde"
    if kind == "link":
        return CERT + f" — {family}; {method}; R plink 1.5.1"
    return CERT + f" — {family}; bağlantılama {method}; eşitleme motoru R plink 1.5.1 ile (Stocking–Lord / A=1) doğrulandı"
