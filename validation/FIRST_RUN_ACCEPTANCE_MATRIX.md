# İlk çalıştırma kabul matrisi (gerçek Chromium, gerçek app.py)

Her satır yeni bir oturumda rotanın kendi deterministik örnek verisiyle tek hesaplama tıklamasıdır. Word/betik/ZIP ilk çalıştırmanın indirilen dosyalarıdır; replay ZIP'in kendi `analysis.py` dosyasının izole yorumlayıcıda çalıştırılmasıdır. Üretici: `validation/browser_first_run_matrix.py`. Kalibrasyon kampanyası ve Monte Carlo yok.

| Rota | Hesaplama | İlk çalıştırma | DOCX | Betik | CSV/XLSX | ZIP | Replay | Masaüstü | Mobil | Sıfır-teori UI | Kayıtlı çağrılar | Durum |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10. Raporlama | otomatik | PASS | PASS | PASS | PASS (2) | PASS | PASS | PASS | PASS | PASS | 6 kayıt; aynı çağrı en çok 2× | PASS |
| 3. Puanlama & Veri Hazırlama | 🎯 Veriyi Cevap Anahtarına Göre Puanla | PASS | N/A | PASS | PASS (3) | PASS | PASS | PASS | PASS | PASS | 2 kayıt; aynı çağrı en çok 1× | PASS — Word/betik bu ekranın kapsamında değil (veri hazırlama ekranı) |
| 3B. Betimsel İstatistikler | otomatik | PASS | PASS | PASS | PASS (9) | PASS | PASS | PASS | PASS | PASS | 2 kayıt; aynı çağrı en çok 0× | PASS |
| 4. Test İstatistikleri | otomatik | PASS | PASS | PASS | PASS (1) | PASS | PASS | PASS | PASS | PASS | 3 kayıt; aynı çağrı en çok 1× | PASS |
| 5. Madde Analizi | otomatik | PASS | PASS | PASS | PASS (3) | PASS | PASS | PASS | PASS | PASS | 2 kayıt; aynı çağrı en çok 1× | PASS |
| 6. Çeldirici Analizi | otomatik | PASS | PASS | PASS | PASS (1) | PASS | PASS | PASS | PASS | PASS | 4 kayıt; aynı çağrı en çok 1× | PASS |
| 7. Güvenirlik & Ölçme Hatası | otomatik | PASS | PASS | PASS | PASS (1) | PASS | PASS | PASS | PASS | PASS | 1 kayıt; aynı çağrı en çok 1× | PASS |
| 8. Grup Bazlı Analizler | otomatik | PASS | PASS | PASS | PASS (1) | PASS | PASS | PASS | PASS | PASS | 3 kayıt; aynı çağrı en çok 1× | PASS |
| 9. Bilimsel Grafikler | otomatik | PASS | PASS | PASS | PASS (1) | PASS | PASS | PASS | PASS | PASS | 12 kayıt; aynı çağrı en çok 2× | PASS |
| Boyutluluk ve Faktör Analizi | Boyutluluk analizini çalıştır | PASS | PASS | PASS | PASS (4) | PASS | PASS | PASS | PASS | PASS | 3 kayıt; aynı çağrı en çok 1× | PASS |
| Eksik Veri ve Atama | ▶ Seçili yöntemi uygula | PASS | PASS | PASS | PASS (1) | PASS | PASS | PASS | PASS | PASS | 4 kayıt; aynı çağrı en çok 1× | PASS |
| Genellenebilirlik Kuramı (G ve D Çalışmaları) | G ve D çalışmalarını çalıştır | PASS | PASS | PASS | PASS (5) | PASS | PASS | PASS | PASS | PASS | 6 kayıt; aynı çağrı en çok 2× | PASS |
| KTK: Çift Motor Rapor | KTK raporu hesapla | PASS | PASS | PASS | PASS (3) | PASS | PASS | PASS | PASS | PASS | 7 kayıt; aynı çağrı en çok 0× | PASS |
| MTK: 1PL | Hesapla | PASS | PASS | PASS | PASS (8) | PASS | PASS | PASS | PASS | PASS | 4 kayıt; aynı çağrı en çok 1× | PASS |
| MTK: 2PL | Hesapla | PASS | PASS | PASS | PASS (8) | PASS | PASS | PASS | PASS | PASS | 6 kayıt; aynı çağrı en çok 1× | PASS |
| MTK: 3PL | Hesapla | PASS | PASS | PASS | PASS (8) | PASS | PASS | PASS | PASS | PASS | 4 kayıt; aynı çağrı en çok 1× | PASS |
| MTK: 3PL/4PL Bootstrap DIF | ▶️ Bootstrap DIF testini çalıştır | PASS | PASS | N/A | PASS (2) | N/A | N/A | PASS | PASS | PASS | 0 kayıt; aynı çağrı en çok 0× | PASS |
| MTK: 4PL | Hesapla | PASS | PASS | PASS | PASS (8) | PASS | PASS | PASS | PASS | PASS | 4 kayıt; aynı çağrı en çok 1× | PASS |
| MTK: DIF Analiz Merkezi | DIF merkezini çalıştır | PASS | PASS | PASS | PASS (3) | PASS | PASS | PASS | PASS | PASS | 8 kayıt; aynı çağrı en çok 5× | PASS |
| MTK: GRM Formel DIF | GRM formel DIF hesapla | PASS | PASS | PASS | PASS (2) | PASS | PASS | PASS | PASS | PASS | 9 kayıt; aynı çağrı en çok 6× | PASS |
| MTK: Gözlenen Puan DIF | ▶️ DIF analizini çalıştır | PASS | PASS | PASS | PASS (3) | PASS | PASS | PASS | PASS | PASS | 1 kayıt; aynı çağrı en çok 1× | PASS |
| MTK: Karşılaştırma | ▶️ Model Karşılaştırması | PASS | PASS | PASS | PASS (3) | PASS | PASS | PASS | PASS | PASS | 8 kayıt; aynı çağrı en çok 4× | PASS |
| MTK: Python mirt 1PL | Hesapla | PASS | PASS | PASS | PASS (10) | PASS | PASS | PASS | PASS | PASS | 10 kayıt; aynı çağrı en çok 2× | PASS |
| MTK: Python mirt 2PL | Hesapla | PASS | PASS | PASS | PASS (10) | PASS | PASS | PASS | PASS | PASS | 12 kayıt; aynı çağrı en çok 2× | PASS |
| MTK: Python mirt 3PL | Hesapla | PASS | PASS | PASS | PASS (10) | PASS | PASS | PASS | PASS | PASS | 9 kayıt; aynı çağrı en çok 2× | PASS |
| MTK: Python mirt 4PL | Hesapla | PASS | PASS | PASS | PASS (10) | PASS | PASS | PASS | PASS | PASS | 9 kayıt; aynı çağrı en çok 2× | PASS |
| MTK: Python mirt DIF | Hesapla | PASS | PASS | PASS | PASS (3) | PASS | PASS | PASS | PASS | PASS | 5 kayıt; aynı çağrı en çok 1× | PASS |
| MTK: Python mirt GPCM | Model Karşılaştırması | PASS | PASS | PASS | PASS (1) | PASS | PASS | PASS | PASS | PASS | 4 kayıt; aynı çağrı en çok 0× | PASS |
| MTK: Python mirt GRM | Hesapla | PASS | PASS | PASS | PASS (10) | PASS | PASS | PASS | PASS | PASS | 9 kayıt; aynı çağrı en çok 1× | PASS |
| MTK: Python mirt NRM | Model Karşılaştırması | PASS | PASS | PASS | PASS (1) | PASS | PASS | PASS | PASS | PASS | 4 kayıt; aynı çağrı en çok 0× | PASS |
| MTK: Python mirt PCM | Model Karşılaştırması | PASS | PASS | PASS | PASS (1) | PASS | PASS | PASS | PASS | PASS | 4 kayıt; aynı çağrı en çok 0× | PASS |
| MTK: Python mirt Rasch | Hesapla | PASS | PASS | PASS | PASS (14) | PASS | PASS | PASS | PASS | PASS | 12 kayıt; aynı çağrı en çok 2× | PASS |
| MTK: RSM | Model Karşılaştırması | PASS | PASS | PASS | PASS (1) | PASS | PASS | PASS | PASS | PASS | 4 kayıt; aynı çağrı en çok 0× | PASS |
| MTK: Rasch | ▶️ Rasch Analizini Başlat | PASS | PASS | PASS | PASS (6) | PASS | PASS | PASS | PASS | PASS | 1 kayıt; aynı çağrı en çok 1× | PASS |
| MTK: RaschPy MFRM (Deneysel) | Hesapla | PASS | PASS | PASS | PASS (1) | PASS | PASS | PASS | PASS | PASS | 8 kayıt; aynı çağrı en çok 1× | PASS |
| MTK: Varsayım Denetimi | 🧪 Varsayımları kontrol et | PASS | PASS | PASS | PASS (2) | PASS | PASS | PASS | PASS | PASS | 1 kayıt; aynı çağrı en çok 0× | PASS |
| MTK: Çok Kategorili B14 | Model Karşılaştırması | PASS | PASS | PASS | PASS (2) | PASS | PASS | PASS | PASS | PASS | 4 kayıt; aynı çağrı en çok 0× | PASS |
| MTK: Çok Kategorili Formel DIF | Formel DIF hesapla | PASS | PASS | PASS | PASS (2) | PASS | PASS | PASS | PASS | PASS | 9 kayıt; aynı çağrı en çok 6× | PASS |
| MTK: Çok Modelli DIF Taraması | Grup farklılık taramasını çalıştır | PASS | PASS | PASS | PASS (2) | PASS | PASS | PASS | PASS | PASS | 1 kayıt; aynı çağrı en çok 1× | PASS |
| MTK: Çok Yüzeyli Rasch (MFRM) | MFRM kestirimini çalıştır | BLOCKED | N/A | N/A | N/A | N/A | N/A | BLOCKED | BLOCKED | PASS | 0 kayıt; aynı çağrı en çok 0× | BLOCKED — runtime unavailable: MFRM motoru kullanılamıyor: R TAM paketi kurulu değil. |
| Puanlayıcı Güvenirliği ve Uyum | Seçili analizleri çalıştır | PASS | PASS | PASS | PASS (6) | PASS | PASS | PASS | PASS | PASS | 49 kayıt; aynı çağrı en çok 0× | PASS |
| Test Eşitleme: KTK | Eşitlemeyi çalıştır | PASS | PASS | PASS | PASS (3) | PASS | PASS | PASS | PASS | PASS | 3 kayıt; aynı çağrı en çok 2× | PASS |
| Test Eşitleme: MTK Bağlantılama | Analizi çalıştır | PASS | PASS | PASS | PASS (3) | PASS | PASS | PASS | PASS | PASS | 64 kayıt; aynı çağrı en çok 40× | PASS |
| Test Eşitleme: MTK Puan Eşitleme | Analizi çalıştır | PASS | PASS | PASS | PASS (3) | PASS | PASS | PASS | PASS | PASS | 65 kayıt; aynı çağrı en çok 40× | PASS |
| Yerel Bağımsızlık ve Madde Uyumu | Analizi çalıştır | PASS | PASS | PASS | PASS (4) | PASS | PASS | PASS | PASS | PASS | 3 kayıt; aynı çağrı en çok 1× | PASS |
| Çok Boyutlu MTK (MIRT) | MIRT kestir | PASS | PASS | PASS | PASS (3) | PASS | PASS | PASS | PASS | PASS | 4 kayıt; aynı çağrı en çok 1× | PASS |

Özet: {'PASS': 45, 'BLOCKED': 1} (toplam 46 rota, 92 rota×cihaz çalıştırması).
