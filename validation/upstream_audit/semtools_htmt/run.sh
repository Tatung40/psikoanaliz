#!/usr/bin/env bash
# Reproduce: pinned lavaan + semTools CRAN 0.5-10 and maintainer HEAD, original and patched.
set -u; src=$(cd "$(dirname "$0")" && pwd -P); cd "$(mktemp -d)"; mkdir lib libh libp
co(){ git init -q "$2"; git -C "$2" fetch -q --depth 1 "$1" "$3"; git -C "$2" checkout -q FETCH_HEAD; test "$(git -C "$2" rev-parse HEAD)" = "$3"; }
co https://github.com/cran/lavaan lv 8c665a437482c76faf5f28561f39f4352bf4606a
co https://github.com/cran/semTools cran 0bfea7c76ece2203a3008310c6ebf4e51665ffef
co https://github.com/simsem/semTools head ed95b61312c553a2f058bf8a965a48932b802a73
cp -a head patched; git -C patched apply "$src/htmt_cov2cor.diff"
export R_LIBS=$PWD/lib
R CMD INSTALL -l lib lv >/dev/null 2>&1 && R CMD INSTALL -l lib cran >/dev/null 2>&1
R CMD INSTALL -l libh head/semTools >/dev/null 2>&1 && R CMD INSTALL -l libp patched/semTools >/dev/null 2>&1
for L in lib libh libp; do echo "== $L (expected exit: lib 1, libh 1, libp 0)"
  Rscript -e ".libPaths(c('$PWD/$L', .libPaths())); source('$src/htmt_regression.R')" 2>&1 | grep -v '^#\|^This is\|^All users\|^ $'; echo "exit ${PIPESTATUS[0]}"; done
echo "== unpatched HEAD vs patched on valid correlation inputs"
Rscript "$src/htmt_unchanged.R" "$PWD/libh" "$PWD/libp" 2>&1 | grep -v '^#\|^This is\|^All users\|^ $'
