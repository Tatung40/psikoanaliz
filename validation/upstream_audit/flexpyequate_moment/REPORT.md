# flexpyequate moment covariance audit

Source cafa63a859da2956b47c19288433e6a08a7eb261. Current main observed at the same commit on 2026-12-13. All seven public issue/PR records were inspected. No matching covariance report appeared. This does not establish novelty across private reports or other projects.

## Mathematical finding

Let phi=(u,v,u²,uv,v²), centered under the score probabilities, and q=(E u²,E uv,E v²). The empirical moment influence vector is psi=(u,v,u²−q1,uv−q2,v²−q3). For n fixed and s=n/(n−ddof), differentiate the moment map with D=diag(1,1,s,s,s). Its multinomial delta covariance is D E[psi psiᵀ] D/n. Thus means use the raw second moments; mean/covariance cross blocks multiply raw central third moments by s; the covariance/covariance block multiplies (raw fourth moments−q qᵀ) by s². This is a positive semidefinite covariance by construction.

The original implementation uses adjusted second moments in the mean block, raw third moments without Jacobian factors, and raw fourth moments minus adjusted q qᵀ. Its lower block need not be PSD. For symmetric binary support and ddof1 it is negative. This is a failure to represent a covariance, independent of competing plug-in conventions.

For the proposed example mu2=mu4=1/2 and s=6/5. Original value is (1/2−(3/5)²)/6=7/300. Corrected finite-n delta value is s²(1/2−1/4)/6=3/50=.06. Exact unbiased-sample-variance variance is [mu4−(n−3)/(n−1) mu2²]/n=7/120=.0583333. Exact count enumeration verifies this independently. Neither the delta formula nor the patch claims exact finite-sample unbiasedness. The strict leading 1/n asymptotic term drops s−1 and is 1/24 for this n, while the finite-n Jacobian approximation retains the known estimator scaling. Exact finite-n variance of general ddof-adjusted sample covariance includes extra order n⁻² terms. No simulation.

The normal=True branch retains its existing plug-in covariance with adjusted second moments and Wick fourth moments. It is a distinct documented plug-in convention. Its unchanged behavior is checked at ddof0/1; it is not asserted to equal a raw-probability Jacobian at ddof1.

## Correction scope and compatibility

The candidate corrects all distribution-free blocks including the mean block and propagates through existing equating gradients. The normal branch is unchanged. A fix confined to the fourth block would still miss asymmetric third-moment cross terms. The mean-block correction changes mean-equating SEs at ddof1. This is required for one coherent delta method but breaks the advertised R equate plug-in compatibility and its corresponding closed-form assertion. That assertion is preserved upstream; the candidate is a review proposal requiring explicit API/documentation migration. No blanket R parity claim for ddof1.

R equate source is pinned at 6f5dc04273ebc17de40f2153da377d672928f8fd. Its eglse formula uses sample-variance standardized skew/kurtosis (linear.R), while the anchor omeg function explicitly reconstructs population moments. Thus the R references do not all have identical finite-n conventions. The audit executes the pinned R source plus an independent normalized-probability finite-difference covariance in base R. Existing independent R fixture checks apply to their original ddof0 scope only.

References: multivariate delta method applied to multinomial proportions; Isserlis (1918), Biometrika 12, 134–139, for the Gaussian fourth moment; exact unbiased sample variance identity above, also derivable by expanding all repeated-index terms. The exact count-vector enumeration supplies a reference independent of that identity.

## Public communication

No upstream modification, issue, email or PR was submitted. Use the repository's official issue channel and maintainer handle takuizum. Public author record is Takumi Itamiya; no personal recipient address is inferred. Human review of the compatibility choice remains necessary. AI assistance disclosure belongs in any submission.

## Preserved execution failures

Run 49140134373 stopped on a test fixture with negative anchor covariance, which the Levine API correctly rejected. Only the downstream fixture was corrected to positive dependence. The original univariate counterexample is unchanged. Run 49140374070 stopped when the R harness incorrectly passed aggregated counts to freqtab.default. The harness was corrected to as.freqtab. Neither failure indicated a defect in the candidate covariance implementation.

Run 49140528045 executed the full deterministic Python/R probe successfully. The selected upstream pytest stage then failed to collect because PYTHONPATH was relative to the parent checkout and pytest changed directories. The later run only completes that stage, without repeating the successful probes.

A direct R source execution reproduced the original EG SEE exactly for one n6 pair. R = original = [.5725707594271322,.4714045207910317,.43725924491054124]. The coherent corrected delta SEE is [.6013439997242555,.43033148291193524,.44457243870363117]. This demonstrates the compatibility change explicitly. Neither R's normal theory nor its documented finite-n convention is called mathematically incorrect on this evidence. The defect claim concerns treating the returned matrix as a valid distribution-free moment covariance, particularly its negative variance.

The probe executed 16 SG/NEAT score-vector comparisons and four EG mean/linear comparisons across ddof0/1. It also checked the full bivariate matrix against numerical probability Jacobians, Wick blocks, baseline invariance for ddof0 and normal=True and exact finite-sample enumeration. All were passed by the corrected implementation. See RESULTS.json for aggregate values. Existing upstream tests and prior R fixtures are reused separately. No random simulation or bootstrap was run.

Selected upstream checks completed in run 49140673516: 26 PASS, 56 deselected in 1.14s. Deselection excludes simulations, bootstrap and tests specifying incompatible ddof1 closed-form conventions. The original ddof1 Braun-Holland equality assertion remains in the source and is not weakened. It would require documented migration before proposing the new semantics as a default. Current upstream main was rechecked after execution and remains cafa63a859da2956b47c19288433e6a08a7eb261.

Verdict VERIFIED. EMAIL READY for a diagnostic report with the candidate clearly labeled as a compatibility-changing proposal. Patch acceptance remains subject to the maintainer's convention/API decision. No upstream submission was made. All production and inventory files remain unchanged.
