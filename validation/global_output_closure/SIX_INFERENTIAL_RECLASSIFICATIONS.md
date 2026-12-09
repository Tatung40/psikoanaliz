# Six historical B→C corrections
These corrections were established by PR279's independent audit and already appear in INFERENTIAL_CONDITIONAL_CLOSURE.json. This PR preserves them; it does not create six new reclassifications. Historical totals A3/B50/C48 became A3/B44/C54, with all101 original inferential statuses unchanged.

| Original cell ID | Stable ID | Reason for withholding frequentist CI |
|---|---|---|
| IRT\|RSM\|MAP\|rsm_se_frozen_sigma_point/complete_nonextreme\|frequentist_person_CI95 | h699:e58e42262b3604adaf5d | Inverse posterior curvature is not sampling SE; prior shrinkage and estimated-item uncertainty are not removed by conditioning. |
| IRT\|RSM\|MAP\|rsm_se_frozen_sigma_point/complete_extreme\|frequentist_person_CI95 | h699:e21526b6decc5ccd585f | Finite posterior mode/curvature at an extreme response is not a regular interior likelihood estimator or frequentist coverage proof. |
| IRT\|RSM\|MAP\|rsm_se_frozen_sigma_point/partial_observed\|frequentist_person_CI95 | h699:7c2e16042f7656aa8777 | Partial-response posterior curvature does not establish the sampling law, shrinkage bias or interval coverage of the MAP estimator. |
| IRT\|RSM\|EAPsum\|rsm_se_frozen_sigma_point/complete_nonextreme\|frequentist_person_CI95 | h699:cde6ec204b1e0c439b84 | Conditional posterior SD is not the repeated-sampling SE of the posterior mean; normal endpoints alone do not establish coverage. |
| IRT\|RSM\|EAPsum\|rsm_se_frozen_sigma_point/complete_extreme\|frequentist_person_CI95 | h699:3efcf1a434940b2073e8 | Finite posterior moments for extreme patterns do not establish frequentist sampling uncertainty or Wald coverage. |
| MIRT\|MNRM3D_CFA\|ML\|partial\|item_CI95 | h699:de4ac7230760d460bdef | Registered partial instances failed stationarity/interior prerequisites; no matching independent R full-covariance PASS supports the former numerical-validity premise. |

Sources: INFERENTIAL_CONDITIONAL_CLOSURE.json corrections; POST_CLAUDE_AUDIT.md; global_output_batch2/RSM_EVIDENCE.json and PROTOCOL.json; MASTER_THIRD_NOMINAL_FAILURE.json; MNRM3D_INSTANCE_FAILURE.json; MNRM3D_DIAGNOSIS.json. Existing posterior outputs and historical failures remain intact. No global impossibility claim, threshold change, new research, original699 promotion or universal certification.

Prepared production addition: eight conditional complete-ML link regions only after the existing R, identification, independent-form, stationarity and full-covariance gates. Other B rows await output-specific verified gates. A3 uses existing qualified routes; C54 and31 broad dependent runtime parents remain withheld. Automatic CI must verify the prepared tests; none is claimed executed locally.
