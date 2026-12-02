# Targeted MIRT scientific closure (Policy D)

Baseline main472f6b9093345c6b34f37fe08edc0059d36fba5a. No Monte Carlo or inference certificates.
This report distinguishes numerical conditional calculations from calibration and population inference.

## Corrected production paths
- Native PCM/GPCM post-fit likelihood now uses cumulative category log-softmax on an isolated scoring model. Public python-mirt fscores/ability_posterior retain their own prior, quadrature and posterior machinery. Parameters, masks, probabilities, information and stored calibration logLik/AIC/BIC are unchanged. Native calibration's probability floor is explicitly retained, not silently certified as a different objective.
- Actual R coefficients of M255 MGPCM were evaluated independently by R mirt1.48 with NO M-step.375 diagnostic persons are PUBLIC archived ordinal rows plus25 fixed patterns, NOT a replay of the absent private1365-person cohort. At identical R parameters: EAP maxgap1.021405e-14, SD1.212988e-13, log-likelihood arithmetic1.136868e-12; probabilities bitwise unchanged. Legacy floored scoring on these diagnostics differed by EAP.912045/SD.697320. With the cached independent Python coefficients, corrected EAP/SD gaps are.000182075/.0000938768. Calibration outputs and original M255 native/common likelihood failure remain PARTIAL.
- GRM high-precision continuation previously reused raw1–5 responses rather than prepared0–4 codes. It now uses the exact default-fit coded data and informative row mask. Complete already-coded reference fixtures retain identical data. Ordinary missing-data support and prior-only suppression remain unchanged; no new missing-profile certificate.
- Explicit optional MGPCM positive-triangular orthogonal EFA2D high precision is connected to the existing UI/report/export contract. Native EM only, default cold stage followed by own-start continuation using existing HIGH_PRECISION. It remains EXPERIMENTAL on user data; no automatic trigger or arbitrary-EFA certificate.
- TIF/directional identities no longer inherit independent model-level numerical certification in Output_scope. Values retained; MAP/full posterior covariance/TIF have no new independent acceptance thresholds or inferential certificate.

## Independent EFA MGPCM evidence
Same pre-existing N350/J15/C5 ordinal responses (dataSHAa84377db0930a9b2664411fd098efd29e6939bfc78bfe9556f4f573db66e55a1), not new simulations. FixedN(0,I), positive triangular2D,89parameters (29slopes+60steps), GH15², no priors; R's d/adjacent-intercept and native centered-step transformations explicitly checked.
Default tol1e-7: both converged, but Pgap.000106637043>unchanged.0001; original FAIL preserved.
Prospective own-start precision amendment aab72b284ef6f9b04955d6aca6d2f089f3b8d988, before continuation:
Python existing HIGH_PRECISION tol1e-11/max3000/item_ftol1e-14/maxitem200; R same model/SLSQP boxes with EM TOL1e-11. Each engine starts from ITS OWN saved solution.
All original gates PASS: slopes4.72035e-7, adjacentintercepts6.65412e-7, centeredsteps3.54066e-6, P5.89271e-7, IIF6.23227e-7, all350-person EAP1.22971e-6/SD2.00047e-7, covariance0, commonLL8.64020e-11. Count89/AIC/BIC identities valid. Native logLik improvement Python2.10544e-6/R6.00267e-11 supports a stopping-accuracy explanation; no global-optimum claim.
Warm optimization runtime Python.325s/R12.939s; complete continuation evidence27.405s including postprocessing. This is not a full user-facing latency claim.
MAP5.87448e-6, TIF2.36722e-6, posteriorcovariance1.84916e-7 are MEASURED ONLY. No retrospectively assigned tolerance.
Production wrapper reproduces the executed native constructor/settings/start/mask/data contract; cached-fit/real export tests verify integration without repeating successful calibrations. Same public library APIs, not a new estimator.

## 3D MNRM: fixed mapping PASS; calibration NOT COMPLETED
For the between-item N350/J12/C4 case, ordinary R nominal is exactly equivalent: a fixed to item-axis pattern, ak0/d0 fixed0, all other ak/d free (including lastak), boundsak[-5,5]/d[-6,6],75free coordinates including3correlations. Not equivalent to arbitrary within-item category vectors.
Actual old matrix-score/new native-nominal R preflight: P/IIF/prior/EAP/SD identical.144 native parameter derivative comparisons at two steps pass; maxabsoluteerror2.84732e-10.
One analytic-SLSQP unaccelerated fit and ONE prospectively registered native Ramsay alternative each reached the600s technical budget BEFORE a terminal parameter table. No repeated BOBYQA, no third attempt, no bound clipping. No terminal convergence, parameter/eigenvalue or end-to-end equality claim. This is a recorded computational limitation, not evidence of structural nonidentifiability or a proven optimizer defect. NativeR3D calibration remains NOT CERTIFIED / NOT COMPLETED; existing experimental Python path is not promoted.

## Existing EFA/bifactor evidence reused
M2PL EFA2D and MGRM EFA2D explicit precision; GRM bifactor4D precision and GPCM bifactor4D retained. Their historical EAP/SD comparisons concern FIRST16 persons using native R probabilities/common-grid posterior, not native Rfscores or all-person coverage. New MGPCM EFA evidence concerns all350 persons.
Binary bifactor dual nonconvergence/P8 recovery failure and unsupported PCM testlet parameterization remain WITHHELD. No new bifactor fits.
Four withheld Phase3 free-asymptote profiles are unchanged and not reopened. No item SE/CI/p, Wilks or frequentist person-uncertainty gate opened.

## Provenance, archives and limits
- Protocol92f8775fa190363fee365b2efaa4d3edc0a224c0, EFA design141710a078bcaa0ebdc61246e942a11985c4a594, precisionaab72b284ef6f9b04955d6aca6d2f089f3b8d988, Ramsayd86caf70e4f249a77eea9f3ce3144644939cf661.
- Actual runs46808423800 (MGPCM+nominal),46810495426 (EFAdefault),46811673559 (EFAprecision),46812478345 (Ramsay).
- New fitting: one cold Python/R EFA pair + one own-start continuation pair completed; two additional R NRM attempts incomplete. Python2optimizations/R4attempts (2completed). No Monte Carlo.
- Python3.11.18/mirt1.2.0/NumPy2.4.6; R4.6.1/mirt1.48. Original cached coefficients keep their original version records.
- EVIDENCE.json retains original failure reports, fitted vectors, IDs/data, actual R outputs, checks and per-file hashes. Dense grids/binaryRDS/history omitted from the compact JSON remain in original workflow artifacts. Hash audit is archival-only; it never refits missing caches.
- New R posterior values are calculated from actual R probtrace and matched GH masses. They are NOT represented as native Rfscores execution or uncertainty-coverage evidence.
- Log-likelihood arithmetic identity1e-8 was fixed in pre-execution code; it is an engineering float/CSV check, not an IIF or inferential threshold. All registered scientific criteria hashes are unchanged.
- SOURCE_AMENDMENTS records exact source changes without rewriting original pins. The ordinary native calibration prefix is byte-identical to baseline. Shared exports and reproducible ZIP include the corrected runtime module.
- Mandatory final CI checks software/integrity; CI success does not turn incomplete/failed scopes into scientific PASS.
