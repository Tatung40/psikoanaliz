#!/usr/bin/env bash
# Reproduce on CRAN psychmeta 2.7.0 and maintainer HEAD; deps: boot metafor ggplot2 progress curl dplyr tibble tidyr rlang purrr.
set -u; src=$(cd "$(dirname "$0")" && pwd -P); cd "$(mktemp -d)"; mkdir plc plh plp plq
co(){ git init -q "$2"; git -C "$2" fetch -q --depth 1 "$1" "$3"; git -C "$2" checkout -q FETCH_HEAD; test "$(git -C "$2" rev-parse HEAD)" = "$3"; }
co https://github.com/cran/psychmeta cran 2a566a62df5763675ca3e760f4d397a79a691fd7
co https://github.com/psychmeta/psychmeta head fa3a47488a443f1a0fe311bb311f0c184ecc22d0
cp -a head p1; git -C p1 apply "$src/01-rtyi.diff"; cp -a head p2; git -C p2 apply "$src/01+02-rtyi-relabel.diff"
for x in "plc cran" "plh head" "plp p1" "plq p2"; do set -- $x; R CMD INSTALL -l $1 $2 >/dev/null 2>&1 || echo "install $2 failed"; done
q='^ *$\|loaded\|citation\|^Please\|help\|^This is\|^---\|Dahlke\|psychometric meta\|doi.org\|Version check\|issues@\|work hard\|Running ma_r'
for L in plc plh plp plq; do echo "== $L (expected exit: plc 1, plh 1, plp 2, plq 0)"
  Rscript "$src/uvdrr_regression.R" "$PWD/$L" 2>&1 | grep -v "$q"; echo "exit ${PIPESTATUS[0]}"; done
echo "== CRAN vs 01 patch (changed outputs)"; Rscript "$src/uvdrr_unchanged.R" "$PWD/plc" "$PWD/plp" 2>&1 | grep -v "$q"
echo "== 01 vs 01+02 patch (changed outputs)"; Rscript "$src/uvdrr_unchanged.R" "$PWD/plp" "$PWD/plq" 2>&1 | grep -v "$q"
Rscript -e 'cat(R.version.string, "metafor", format(packageVersion("metafor")), "dplyr", format(packageVersion("dplyr")), "\n")'
