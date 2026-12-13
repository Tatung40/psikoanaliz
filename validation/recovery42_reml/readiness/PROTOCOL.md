# Prospective validation of isolated multivariate REML adapter

Parent f33848ad4c0974f2e3dac3b922a623b97db0cca5. Register before executing new cases. Target h699:25bc2f18d4bcd90ac4d1 remains unsupported. This protocol authorizes no original-status change. Previous verified cases are reused by reference. No Monte Carlo, imputation workflow, prior, regularization, clipping or jitter.

## Domain and conditions

Gaussian random person and facet vectors plus independent vector residual, common dimension intercepts, one scalar per observed person/item/dimension combination. Missing coordinates are integrated under an ignorable fixed observation mask. Carry the order of dimensions through all matrices. No missing labels, duplicates, nonfinite supplied scores or disconnected parameter directions. Require full rank dimension intercept design and linear independence of every free symmetric covariance direction after projecting off the fixed effects. Require positive definite observed contrast covariance even for singular components. Only a strictly feasible interior EM step can be used. Otherwise use an observed contrast solve on PSD factors. Require matrix dual feasibility, complementarity, free score, strictly positive local curvature and strict complementarity on active null spaces. Refuse unresolved directions or ranks. No universal convergence claim.

## Frozen tests

1. Sparse coordinate omissions. Use the existing multivariate.csv, withholding only (Person 0, Item 0, A) and (Person 1, Item 3, B). Fit through the sparse conditional scatter EM path. Test the observed likelihood and gradient there. Keep the source fixture intact.
2. Zero component and pivot. Three dimensions in a 2 by 2 block, omit dimension 0 at event (1,1). Universe covariance zero. Facet covariance has zero row/column 0 and trailing block [[1,.2],[.2,1.2]]. Residual is positive definite.
3. Singular residual. Three dimensions on edges (0,0),(1,0),(1,1),(2,1), omit dimension 0 at (2,1). Residual has the rank-two matrix above. Both other components are positive definite.

For tests 2 and 3 repeat independent blocks with distinct person/item labels and common fixed effects. Use the BOUNDARY.md construction on observed rows. With q observed scalars per block use q+2 blocks, Helmert contrasts, positive definite component k (zero based) equal to (1+.2k)I+.1 ones. Fix target matrix gradients to .05 times the null projector of each component. Choose the scatter adjustment by the Frobenius dual of the observed symmetric component derivatives so that the restricted score equals these gradients. Verify scatter and identification. No target parameters enter either optimizer. These are local KKT cases. No extrapolation of the earlier uniqueness theorem.

## Fixed checks

Use independent base R QR contrasts and a different factor orientation, observed inputs only. Record preliminary codes. Accept only final solutions. Require analytic likelihood and gradient agreement at identical parameters (rtol=atol=1e-10), covariance parity between independent solutions (both 1e-8), constructed target agreement (both 1e-10), matrix PSD within 1e-10 relative scale, symmetry 1e-12 relative, dual minimum >= -1e-10 and max absolute gradient-component product <=1e-10 for boundary solutions. Free factor score <1e-10 Python and <1e-9 R. Interior Python score <1e-8. Active rank count is diagnostic until checked against exact ranks and strict complementarity. No failed initializer is a successful solver result by itself. Preserve any failed attempts. No transfer to untested rank patterns or designs.

Verify negative input, aliased design and singular observed law refusals. Check fresh-process offline replay at 1e-8, source tamper rejection, ordered labelled CSV/XLSX tables, settings, reproducible capture and evidence limits. Replay a single new input. Verify all original inventory bytes against ca41df9. Keep individual observations and replay packages local to the runner. Public evidence contains aggregate checks and component matrices only.

The project still requires independent scientific review of the original broad scope, actual application integration, exports, warnings, replay and full regression before deployment. The existing generalizability protocol explicitly defers general multivariate REML. This adds feasibility evidence only.
