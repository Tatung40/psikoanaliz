# Test Bağlama ve Test Eşitleme / Test Linking and Test Equating

**TR** Veri kaynağını açıkça seçin. Örnek dosyalar yeniden indirilebilir ve
yüklenebilir. Yükleme boş veya geçersizse hiçbir örnek dosya devreye girmez.
UTF-8, virgülle ayrılmış başlıklar, ondalık nokta kullanın. X başlangıç,
Y referans formudur. Ortak (Çapa) Maddeler iki formda aynı kimliği, aynı
yapıyı ve aynı kategori sırasını temsil etmelidir. Bu bilimsel varsayımlar
kimliklerden doğrulanamaz. Örnekler alıştırma amaçlıdır.

**EN** Choose a data source first. Download any example from the selected
route and upload it again as a template. Use UTF-8 CSV, headers, comma
delimiters and decimal points. X is the starting form and Y the reference.
The same ID must name the same anchor with the same category order.
Content equivalence, comparable reliability, independence and absence of
anchor drift require substantive review. Examples are for instruction.

| Desen / Design | Sütunlar / Fields | Kullanım / Use |
|---|---|---|
| EG | form,score | X and Y independent equivalent groups |
| SG | x,y | Same participants, paired rows |
| CB | group,x,y | 1 takes X first, 2 takes Y first |
| NEAT | group,total,anchor | P takes X, Q takes Y. Common test on the same scale |

Use the declared score limits, which can exceed the largest observed score.
For Levine, declare whether the anchor contributes to the total. The external
example is the original NEAT table. In the illustrative internal example,
the total is anchor plus round(12 × original total / 20). Ranges are 0–20
and 0–8. This construction demonstrates inclusion only.

All fixed-parameter files have form,item. Use X,Y or X,Y,Z for three-form
chains. Multiple-form networks use distinct form labels. Parameters enter
on the difficulty scale with D=1.7, except nominal logits with D=1.

| Model | Fields after form,item |
|---|---|
| 1PL / Rasch | b, fixed a=1 and c=0 |
| 2PL | a,b, fixed c=0 |
| 3PL | a,b,c |
| 4PL | a,b,c,d with lower and upper response probabilities 0 ≤ c < d ≤ 1 |
| GRM | ncat,a,b1,… ordered thresholds |
| GPCM | ncat,a,b1,… step difficulties |
| PCM | ncat,b1,… step difficulties, fixed a=1 |
| RSM | ncat,b,tau1,… with tau1=0 and identical steps within each form |
| NRM | a1,…,aK,c1,…,cK for nominal logits aₖθ+cₖ |
| Mixed | Separate 3PL and GPCM files on matching scales. Match IDs within each file |

The remaining CSV templates are generated explicitly from
`validation/equating/fixtures`. The dichotomous templates set the stated
fixed parameters for 1PL and 2PL only when creating examples. Uploaded
parameters are checked without replacement. The NRM example is the existing
act.nrm comparison from plink. The short 4PL and RSM forms are hand-specified
numerical examples. Neither raw responses nor fitted covariance matrices
are inferred from these CSVs.

**ML** Download both JSON files for the selected model. The X/Y packet pairs
use separate archived cohorts, full ML covariance and D=1. See
`validation/linking_review/packets.py` for exact source files, original
producer calls and the verified 3PL archive. Do not edit coefficients, reorder
items, reuse a form twice or substitute a diagonal covariance. Declare
independent calibration only when justified. A free-slope curve alignment
of PCM packets changes the slope to 1/A. Use the fixed shift to preserve PCM.
