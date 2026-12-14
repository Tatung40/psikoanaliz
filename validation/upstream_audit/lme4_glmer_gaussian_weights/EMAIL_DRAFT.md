Subject: glmer(gaussian(link = "log")) with prior weights: zero weights give logLik -Inf; phi not scale-equivariant

Dear lme4 maintainers,

We found two issues in Gaussian glmer fits with prior weights (non-identity link). Both are present in CRAN 2.1-0 and in GitHub d6ebca5, under default glmerControl().

A. In GaussianDist::aic (src/glmFamily.cpp), nn = mu.size() and wt.log().sum() include cases with zero weight, so aic() is +Inf. Because aic() enters the glmer objective, this affects the estimates, not only the reported AIC:

  s <- sleepstudy; s$w <- ifelse(s$Days == 9, 0, 1)
  glmer(Reaction ~ Days + (1 | Subject), s, family = gaussian(link = "log"), weights = w)
  # theta stays at its start value 1, logLik = -Inf.
  # With the rows deleted: theta = 0.1237, logLik = -794.34.

Counting and log-weighting only the cases with w > 0 makes the zero-weight fit equal to the deleted-rows fit, which is the property PR #1024 established for lmer.

B. profilePhi() (src/external.cpp) uses n = sum(weights) - qEff. For Gaussian inverse-variance weights (Var = phi / w), rescaling w to c*w should give phi' = c*phi and an otherwise identical fit. With sum(weights), phi stays the same and the fit changes. With w = 1 + Days %% 3 and c = 10: theta goes from 0.1300 to 0.1342 and logLik from -895.67 to -917.03, and phi is 733 against resDev/(n - qEff) = 1471. Using the number of positive-weight cases for the Gaussian family restores the invariance (to 1e-7 with a converged phi iteration).

Separately, under default controls the damped phi iteration (maxPhiIter = 100, starting from phi = 1) does not fully converge when phi is large, leaving a relative error of about 1e-4 in phi.

Both changes are a few lines of C++. They leave unit-weight Gaussian fits and Gamma, inverse-Gaussian, binomial and lmer fits identical(), and test-weights.R, test-glmer.R and test-gamma_glmm_bias.R still pass. Patches and regression scripts are available here:
https://github.com/Tatung40/psikoanaliz/tree/4bf86d6e785d1e7c10c1bbecf62fddbf9a5ea163/validation/upstream_audit/lme4_glmer_gaussian_weights

Best regards,
