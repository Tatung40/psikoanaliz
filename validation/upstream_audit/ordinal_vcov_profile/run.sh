#!/usr/bin/env bash
# ordinal CRAN 2026.7-26 (cran/ordinal 1a2775c), original vs patched (A+B). Needs R >= 4.3, git, ucminf, numDeriv, MASS, Matrix, nlme, testthat.
set -u; src=$(cd "$(dirname "$0")" && pwd -P); cd "$(mktemp -d)"; mkdir lo lp
git init -q orig; git -C orig fetch -q --depth 1 https://github.com/cran/ordinal 1a2775c6622ce0fa3ef695cffbb6776d6f7a6501; git -C orig checkout -q FETCH_HEAD
cp -a orig patched; git -C patched apply "$src/A-vcov-eigen-scalar.diff" "$src/B-profile-zeta-index.diff"
R CMD INSTALL -l lo orig >/dev/null 2>&1; R CMD INSTALL -l lp patched >/dev/null 2>&1
for L in lo lp; do echo "== $L (expected exit: lo 3, lp 0; A=1 B=2)"; Rscript "$src/ordinal_regression.R" "$PWD/$L" 2>&1 | grep -v '^ *$'; echo "exit ${PIPESTATUS[0]}"; done
echo "== independent likelihood reference (sca.tempwarm)"; Rscript "$src/independent_scale_profile_reference.R" "$PWD/lo" 2>&1 | tail -3
echo "== unpatched vs patched: default vcov, all methods, coef tables, Wald CIs, clmm vcov"; Rscript "$src/ordinal_unchanged.R" "$PWD/lo" "$PWD/lp" 2>&1 | tail -2
echo "== upstream tests"
for L in lo lp; do (cd orig/tests && for f in test.clm.profile.R confint.R test-all.R test.general.R testCLM.R test0weights.R; do Rscript -e ".libPaths(c('$PWD/../../$L', .libPaths())); source('$f')" >/dev/null 2>&1 && echo "$L $f OK" || echo "$L $f FAIL"; done
  Rscript -e ".libPaths(c('$PWD/../../$L', .libPaths())); suppressMessages({library(testthat); library(ordinal)}); r <- as.data.frame(test_dir('testthat', reporter = 'silent', stop_on_failure = FALSE)); cat('$L testthat pass', sum(r\$passed), 'fail', sum(r\$failed), 'err', sum(r\$error), '\n')" 2>&1 | tail -1); done
Rscript -e 'cat(R.version.string, "\n")'
