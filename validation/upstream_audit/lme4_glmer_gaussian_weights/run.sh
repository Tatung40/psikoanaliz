#!/usr/bin/env bash
# Reproduce on lme4 CRAN 2.1-0 and HEAD d6ebca5 (original and patched A+B). Needs R >= 4.3, git, a C++ toolchain, lme4 deps,
# Rcpp >= 1.1.1-1.1 (cran/Rcpp 1.1.2 used) and reformulas (cran/reformulas 0.4.4), testthat.
set -u; src=$(cd "$(dirname "$0")" && pwd -P); cd "$(mktemp -d)"; mkdir dep lc lh lp
co(){ git init -q "$2"; git -C "$2" fetch -q --depth 1 "$1" "$3"; git -C "$2" checkout -q FETCH_HEAD; test "$(git -C "$2" rev-parse HEAD)" = "$3"; }
co https://github.com/cran/lme4 cran 4370052c3e7b5a6d66480ee5c652a5f1d5a2eb89
co https://github.com/lme4/lme4 head d6ebca5b6ca34c41b28edc3eaa8b1f027adbc74a
git clone -q --depth 1 https://github.com/cran/Rcpp rcpp; git clone -q --depth 1 https://github.com/cran/reformulas reformulas
export R_LIBS=$PWD/dep MAKEFLAGS=-j2
R CMD INSTALL -l dep rcpp >/dev/null 2>&1; R CMD INSTALL -l dep reformulas >/dev/null 2>&1
cp -a head patched; git -C patched apply "$src/A-GaussianDist-aic.diff" "$src/B-profilePhi-denominator.diff"
for x in "lc cran" "lh head" "lp patched"; do set -- $x; R CMD INSTALL -l $1 $2 >/dev/null 2>&1 || echo "install $2 failed"; done
for L in lc lh lp; do echo "== $L (expected exit: lc 3, lh 3, lp 0; A=1 B=2)"
  Rscript "$src/lme4_regression.R" "$PWD/$L" 2>&1 | grep -v '^Loading\|^Attaching'; echo "exit ${PIPESTATUS[0]}"; done
echo "== HEAD vs patched: unrelated outputs"; Rscript "$src/lme4_unchanged.R" "$PWD/lh" "$PWD/lp" 2>&1 | tail -3
echo "== upstream tests HEAD / patched"
for L in lh lp; do Rscript -e ".libPaths(c('$PWD/$L', .libPaths())); suppressMessages(library(testthat)); for (f in c('test-weights.R', 'test-glmer.R', 'test-gamma_glmm_bias.R')) { r <- as.data.frame(test_file(file.path('head/tests/testthat', f), reporter = 'silent', package = 'lme4', load_package = 'installed')); cat('$L', f, 'pass', sum(r\$passed), 'fail', sum(r\$failed), 'err', sum(r\$error), '\n') }" 2>&1 | grep ' pass '; done
Rscript -e 'cat(R.version.string, "Matrix", format(packageVersion("Matrix")), "RcppEigen", format(packageVersion("RcppEigen")), "\n")'
