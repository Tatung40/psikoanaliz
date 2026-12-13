#!/usr/bin/env bash
set -eu
src=$(cd "$(dirname "$0")" && pwd -P)
export src JAX_ENABLE_X64=True OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1
cd "$(mktemp -d)"
echo "Scratch directory $PWD"
checkout() {
  git clone -q "$1" "$2"
  git -C "$2" checkout -q --detach "$3"
  test "$(git -C "$2" rev-parse HEAD)" = "$3"
}
checkout "${FLEX_REPO:-https://github.com/takuizum/flexpyirt.git}" flex ede8d8df756cc527ae3d6aab14f8021b34acd1db
checkout "${MIRT_REPO:-https://github.com/cran/mirt.git}" mirt 4cde10ce7be9453bacff60d21841f09dac0f9469
checkout "${TAM_REPO:-https://github.com/cran/TAM.git}" TAM ca84c6e6f8c0f4313811a40e59dbe43e6db9eac6
diff -qr -x __pycache__ flex/src/flexpyirt "$(python -c 'import importlib.util,pathlib; print(pathlib.Path(importlib.util.find_spec("flexpyirt").origin).parent)')"
cp -a flex fxpatch
for p in "$src"/patches/*.diff; do git -C fxpatch apply "$p"; done
git -C fxpatch diff --exit-code -- tests
R_INCLUDE=${R_INCLUDE:-$(Rscript -e 'cat(R.home("include"))')} \
RCPP_INCLUDE=${RCPP_INCLUDE:-$(Rscript -e 'cat(system.file("include", package="Rcpp"))')} bash "$src/native.sh"
Rscript "$src/ref.R"
bash "$src/cases.sh"
cd fxpatch
export PYTHONPATH=$PWD/src:${PYTHONPATH:-}
bash "$src/upstream.sh"
bash "$src/information.sh"
