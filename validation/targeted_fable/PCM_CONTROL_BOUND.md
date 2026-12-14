# Prospective PCM paired control bound

Archive MASTER_FOURTH_PCM_COVERAGE_EVIDENCE.json, 5000 paired dataset clusters, unchanged registered PCM population and mask. Strongest available matched candidate in this pass is complete-data coverage C controlling partial-data coverage Y. No broad-parent transfer or retrospective certificate.

Freeze beta=1 and use the archived complete-data mean .95005 as an estimated control mean only for independent future pairs. The archive mean is not the true coverage. Coefficient estimation error is absent because beta is fixed. If the future mean uses R clusters and the archive mean uses M=5000 independent clusters, variance is Var(Y-C)/R + Var(C)/M. At R=M=5000, the variance ratio is 1+2r²−2r*rho with r=SE(C)/SE(Y)=.9913020736516601.

Thus any variance saving requires rho>.9913020736516601. The most optimistic possible saving is 1.724454485115756%, even at rho=1, before the cost of fitting the extra complete-data model. This is an upper bound calculated from archived MCSEs, not a measured correlation or a forecast. Changing R to 1000 would violate the existing fixed-R confirmation gate unless separately prospectively authorized. No gate changes are proposed.

The exact paired-record audit is queued. It reads artifact16086271185 and checks all archived means and MCSEs without fits or simulations. No measured rho is currently claimed. Original inventory unchanged. The PR replay-bundle fix is on f0e4f84 and its full CI remains pending. No merge.
