# lavaan robust incremental indices

## Confirmed finding — SEND, moderate severity

CRAN0.7-4 and maintainer HEAD5e80114605568b0d06fca79420865746573cc769 both silently use ordinary CFI/RNI/TLI when either correction factor is exactly1, even when the other differs. Locations are R/lav_fit_cfi.R lines48,75,123. The implemented AND test wrongly couples independent model corrections. These are three outputs of one implementation defect, not three separate reports. This verifies Grok's finding independently. It is not a new Phase2 discovery.

Brosseau-Liard and Savalei2014 equation15 motivates corrected noncentralities A=T−c*df and B=T0−c0*df0. CFI=1−max(A,0)/max(A,B,0); RNI=1−A/B; TLI=1−(A/B)*(df0/df), under the usual nonzero-denominator conditions. Each c is trace(U Gamma)/df for its own model. Setting one c=1 does not set the other c=1. With T20,df10,T0100,df020,c1,c02, expected CFI/RNI=.8333333 and TLI=.6666667, versus original .875/.875/.75. Values approach the correct result as c approaches1 from either side, but the original exact-one branch jumps. Correcting only one supplied factor is also tested. Default factors1 preserve ordinary results.

The minimal patch retains the df>0 guard but always uses the supplied/default factors in that branch. No estimation, covariance, scaling-statistic or ordinary-index definitions are changed. check.R validates both original failures and the correction against direct equations, including ordinary controls, one omitted default, and continuity. It exercises patched low-level functions and injects them only into the isolated R process namespace to test public fitMeasures. Installed source files are not edited by that injection.

## NACOV admissibility and public counterexample

Let Z1,Z2,Z3 be independent standard normal variables and A be independent, taking0 and2 with equal probability. Define X=sqrt(A)*Z1, Y=sqrt(A)*Z2, W=Z3. Their population covariance is I. In vech order(11,21,31,22,32,33), Gamma has diagonal(5,2,1,5,1,2) and covariance Gamma[1,4]=Gamma[4,1]=1, all other off-diagonals0. Isserlis moments and E(A)=1,E(A²)=2 give these entries. Its eigenvalues are strictly positive. This is an attainable fourth-moment structure, not merely an arbitrary positive matrix.

The model frees variances and XY covariance, fixing XW,YW covariances0. With identity DWLS weights its residual projection selects positions3,5, so c=1 exactly. The independence baseline selects2,3,5, giving c0=4/3. A sample covariance with XY=.5,XW=.2,YW=0, unit variances, is positive definite. The example supplies an externally known population NACOV rather than claiming to reconstruct these fourth moments from that sample covariance alone. Such moment inputs are supported. ordered=FALSE explicitly selects continuous DWLS; scaled.shifted is the supported robust test. The raw scaling a=sqrt(2) for the baseline is not c0; its shift converts it to the mean correction4/3.

Both versions return public robust CFI/RNI .8910620 and TLI .8365929. Independent corrected references are .8890337/.8890337/.8335505. The minimal patch matches to1e−12. See cran.txt and head.txt. No simulated sample is used.

## Phase2 result — no new confirmed defect

Targeted independent checks passed for robust HC0 coefficient covariance against an explicit OLS sandwich, FIML log likelihood under an observed-pattern affine Jacobian, WLSMV multigroup loading-constraint difference statistics under group reversal, and equality-constrained standardized estimates/SEs/CIs under an observed-variable change of units. Existing Holzinger–Swineford data are used with deterministic missingness/discretization. No Monte Carlo or new reference fixtures. See check.R, phase2.R and standardization.R with transcripts. This is limited coverage, not certification of all listed estimators or constraint systems. Further claims would exceed the evidence and marginal yield declined.

## Duplicates and conventions

Current issue searches for CFI/scaling, c_hat and RNI found no report of this exact-one fallback. Related #95 concerns NA indices, #443 concerns bounds/robust indices, and #662 reports a different ordinal multigroup threshold-constraint problem. The latter is already upstream and is excluded from new-report candidates. The source also documents ambiguity of standardized defined parameters referencing shared unstandardized labels, with a warning. That convention is not reported as a defect.

## Reproduction and limits

R4.5.0 with the already provisioned dependencies was used. CRAN0.7-4 and HEAD0.7-4.3502 were installed into separate scratch libraries. Use check.R with arguments LIB SOURCE PATCHED_SOURCE, where PATCHED_SOURCE is a copy with fix.patch applied. Then run phase2.R and standardization.R with the HEAD library path. Package startup versions and all assertions appear in transcripts. Source hashes and commit are pinned in sources.json. No original upstream tests/fixtures were changed. No claim of a full upstream test-suite run. The first installation attempt failed due to the private relocated R launcher. It was repaired for installation and restored afterwards. Initial public-probe attempts with unsupported WLS robust options were corrected to documented continuous DWLS/scaled.shifted before the successful archived runs.

All699 scientific status entries are preserved byte-for-byte. Only evidence is committed to the isolated audit branch. No production edits, upstream issue/email submission or merge. EMAIL READY for this single confirmed finding with the scoped reproduction. No new Phase2 finding is ready to send.
