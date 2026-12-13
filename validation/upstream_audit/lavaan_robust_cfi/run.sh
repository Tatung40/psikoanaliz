#!/usr/bin/env bash
# Reproduce on lavaan CRAN 0.7-4 and maintainer HEAD 5e80114 (original and patched). Needs R >= 4.3, git, lavaan deps.
set -u; src=$(cd "$(dirname "$0")" && pwd -P); cd "$(mktemp -d)"; mkdir lc lh lp
co(){ git init -q "$2"; git -C "$2" fetch -q --depth 1 "$1" "$3"; git -C "$2" checkout -q FETCH_HEAD; test "$(git -C "$2" rev-parse HEAD)" = "$3"; }
co https://github.com/cran/lavaan cran 8c665a437482c76faf5f28561f39f4352bf4606a
co https://github.com/yrosseel/lavaan head 5e80114605568b0d06fca79420865746573cc769
cp -a head patched; git -C patched apply "$src/robust_cfi_sentinel.diff"
for x in "lc cran" "lh head" "lp patched"; do set -- $x; R CMD INSTALL -l $1 $2 >/dev/null 2>&1 || echo "install $2 failed"; done
for L in lc lh lp; do echo "== $L (expected exit: lc 1, lh 1, lp 0)"
  Rscript "$src/robust_cfi_regression.R" "$PWD/$L" 2>&1 | grep -v '^This is\|^lavaan is\|^ *$'; echo "exit ${PIPESTATUS[0]}"; done
echo "== HEAD vs patched: all fitMeasures on ML/MLR/MLMV/FIML/saturated fits"; Rscript "$src/unchanged.R" "$PWD/lh" "$PWD/lp" 2>&1 | tail -3
Rscript -e 'cat(R.version.string, "\n")'
