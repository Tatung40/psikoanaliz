#!/usr/bin/env bash
# Reproduce on mice CRAN 3.20.0 and HEAD 6cc241b (original and patched A+B+C). Needs R >= 4.3, git, mice deps, testthat.
set -u; src=$(cd "$(dirname "$0")" && pwd -P); cd "$(mktemp -d)"; mkdir lc lh lp
co(){ git init -q "$2"; git -C "$2" fetch -q --depth 1 "$1" "$3"; git -C "$2" checkout -q FETCH_HEAD; test "$(git -C "$2" rev-parse HEAD)" = "$3"; }
co https://github.com/cran/mice cran fc9f117694d894bfe9f992eda54874121885c527
co https://github.com/amices/mice head 6cc241b95f911fed1a66b07aadf94b4707b73d7c
cp -a head patched; for d in A-pool.r.squared B-pool.vector C-d3.loglik; do git -C patched apply "$src/$d.diff"; done
for x in "lc cran" "lh head" "lp patched"; do set -- $x; R CMD INSTALL -l $1 $2 >/dev/null 2>&1 || echo "install $2 failed"; done
for L in lc lh lp; do echo "== $L (expected exit: lc 7, lh 7, lp 0; A=1 B=2 C=4)"
  Rscript "$src/mice_regression.R" "$PWD/$L" 2>&1 | grep -v '^Attaching\|masked from\|^The following\|^    [a-z]'; echo "exit ${PIPESTATUS[0]}"; done
echo "== HEAD vs patched: unrelated outputs"; Rscript "$src/mice_unchanged.R" "$PWD/lh" "$PWD/lp" 2>&1 | tail -5
echo "== upstream tests (pool*, D3*) HEAD / patched"
for L in lh lp; do Rscript -e ".libPaths(c('$PWD/$L', .libPaths())); suppressMessages(library(testthat)); for (f in list.files('head/tests/testthat', '^test-(pool|D3).*[.]R$', full.names = TRUE)) { r <- as.data.frame(test_file(f, reporter = 'silent', package = 'mice', load_package = 'installed')); cat('$L', basename(f), 'pass', sum(r\$passed), 'fail', sum(r\$failed), 'err', sum(r\$error), '\n') }" 2>&1 | grep ' pass '; done
Rscript -e 'cat(R.version.string, "dplyr", format(packageVersion("dplyr")), "\n")'
