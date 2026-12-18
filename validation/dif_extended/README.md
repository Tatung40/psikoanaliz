# Extended DIF | Genişletilmiş DMF

Research preview on a0f9f1926098744a3e524b9aa31cfe93a6995f28. Scope independent of the historical 699 cells.
Policy D remains in force. No inferential certification or release approval.
The panel uses the shared dataset, not the legacy panel's separate file upload.

## Prospective numerical contract

Use the two SHA-256 fixtures from ../dif_classical_r/PROTOCOL.json unchanged.
First three item columns are anchors, fourth the target. Zero-based row index
modulo 3 creates a deterministic test factor. Modulo 5 and 7 create two adjustment
variables. These are software contrasts without demographic interpretation.
Each design is one family. The ordinary binary family has CMH, three logits,
and a multigroup Rasch LR. Adjusted binary has three logits and one MIMIC LR.
Ordinal has CMH and three logits, or only three logits with covariates.
Exact row order, df, finite outputs and no missing comparisons required.

* G × K generalized CMH uses U = sum vec(O − rc'/n) restricted to G−1 and K−1.
  The stratum covariance is n²/(n−1) times the Kronecker product of multinomial
  unit covariance matrices for the two marginal proportions. Statistic U'V⁻¹U.
  Fixed margins, no continuity correction. No direction or common odds ratio
  is implied. Label reversal with independent count-scale elimination gave
  0.9224039622665455 and 1.870613172231051 (maximum change 6.44e-15).
* Binary logit or cumulative logit logit P(Y≤k)=cut[k]−Xβ for ordinal items.
  M0 includes standardized fixed-anchor sum and numeric nuisance covariates.
  M1 adds group indicators. M2 adds all score × group interactions.
  Compare 1:0, 2:1 and 2:0 with df d,d,2d where d=G−1. Uniform means the
  additive comparison, not a main effect adjusted for interactions.
  Report increment of (1−exp(2(ll_null−ll)/N))/(1−exp(2ll_null/N)).
* Binary marginal Rasch: logit P(Yij=1|e)=e+bj+zi'γ+1(j=target)gi'δ.
  e standard normal, independent of causes z (group indicators and optional
  numeric covariates); first observed group is reference. No free latent intercept.
  All anchor direct effects fixed to zero. Only target direct group effects
  freed jointly. Test δ=0, df d. Without covariates this is equal-variance
  multigroup Rasch. With covariates this is a single-factor MIMIC model.
  Numeric causes act through the latent mean only. 41 fixed normal nodes.
  Neither free slopes nor unequal latent variances are represented.
* No adaptive anchor selection. Select invariant anchors externally, disjoint
  from every target. Prespecify score direction and measurement levels.
  Require complete data, categories 0..K−1, 2–12 observed groups of ≥50,
  all target categories represented per group, full rank and successful fits.
  Intersection uses observed tuples only. Batch does not mutually adjust groups.
  Use one Holm family across all rows. Abort on any failed member.
  No test of proportional odds, anchor validity or local independence is implied.

Reference R 4.6.1 stats::mantelhaen.test, stats::glm, MASS 7.3-65
(b6a22745b13067d5341de210612fbed15828d0a6) polr and independent stats::optim integration
using Jacobi eigendecomposition, uncompressed response rows and log probabilities.
The latter checks the specified likelihood, not agreement with mirt or lavaan.
R source archived by commit pin, not redistributed. Run Rscript
validation/dif_extended/reference.R then python -m validation.dif_extended.check
from repository root. Absolute tolerances before execution:

| Output | Limit |
|---|---|
| CMH | 1e−10 |
| Binary LR and ΔR² | 1e−6 |
| Ordinal LR / ΔR² | 1e−3 / 1e−5 |
| Rasch and MIMIC LR | 1e−6 (same likelihood evaluation target as binary LR) |
| Raw and Holm p | 1e−9 + 1e−6 × R value |
| df | exact |

Relative discrepancies use |R| as denominator, undefined at zero. The CI artifact
includes aggregate comparisons only. Resolve failures before showing p-values.
Never use numerical equivalence to infer size, FWER, power or coverage.
The legacy difR, difNLR, coin and mirt comparisons remain confined to their
archived designs (../DIF_CERTIFICATION_MATRIX.md). No new lordif or lavaan
equivalence claim. Separate prospective studies would need anchor contamination,
impact, unequal discrimination, intersection sparsity, multiplicity and nonconvergence
accounted for before opening inferential decisions. No CIs or decisions are issued.

## Türkçe yöntem ve sınırlar

Ortak veride ilk kategori 0 olmalı, eksik yanıt bulunmamalıdır. Önceden seçilen
değişmez çapalar hedef maddelerden ayrılır. Ayrı analizlerde her gruplama
değişkeni tek başına, kesişimsel analizde gözlenen birleşimler birlikte incelenir.
Sayısal eş değişkenler lojit modeline veya gizil ortalamaya girer. CMH eş
değişkenle kullanılmaz. Her grupta en az 50 kişi ve tüm hedef kategorileri gerekir.
Sıralı lojitte orantılı odds varsayımı araştırmacı tarafından değerlendirilmelidir.
Rasch ve MIMIC yalnız ikili yanıtlarda, sabit birim yük ve artık varyansı ile
hedef maddenin doğrudan grup etkisini sınar. Çapalar otomatik arındırılmaz.
Tek biçimli, etkileşim ve ortak lojit karşılaştırmalarında etki büyüklüğü
Nagelkerke ΔR² değeridir. Holm ailesi tüm satırları içerir. Sayısal uyum, hata
denetimini veya yanlılığı kanıtlamaz. Karar ve güven aralığı sunulmaz.

## Attribution and references

AI-assisted implementation and drafting (OpenAI Codex), pending human scientific,
licence and authorship review. No external source implementation copied. Existing
Python stack only. R and MASS (GPL-2 or GPL-3) used for validation via documented APIs. Retain
project GPL notices, third-party notices and corresponding-source obligations
in licenses/DISTRIBUTION_NOTICE.md. Do not distribute participant files or
sensitive column names. No legal clearance or journal endorsement.

* [R conditional independence tests](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/mantelhaen.test.html)
* [MASS proportional odds](https://stat.ethz.ch/R-manual/R-devel/library/MASS/html/polr.html)
* [McCullagh (1980), ordinal regression](https://doi.org/10.1111/j.2517-6161.1980.tb01109.x)
* [Muthén (1989), latent variable modeling in heterogeneous populations](https://doi.org/10.1007/BF02296397)
* [Holm (1979), sequentially rejective testing](https://www.jstor.org/stable/4615733)
