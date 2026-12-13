#!/usr/bin/env bash
set -eu
: "${REPO:?Set REPO to a clean upstream checkout at be05f9f}"
here=$(cd "$(dirname "$0")" && pwd)
test "$(git -C "$REPO" rev-parse HEAD)" = be05f9f9d264b288363c2a0d7126de6156d31a5c
git -C "$REPO" diff --exit-code
scratch=$(mktemp -d)
git clone -q "$REPO" "$scratch/source"
git -C "$scratch/source" checkout -q --detach be05f9f9d264b288363c2a0d7126de6156d31a5c
git -C "$scratch/source" apply "$here/integrated.diff"
export PYTHONPATH="$scratch/source/src:$scratch/source/tests:${PYTHONPATH:-}" JAX_ENABLE_X64=True OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python "$here/check.py"
python "$here/policy.py"
python "$here/../profile.py" original
python "$here/../../score.py" patched
python "$here/bench.py"
cd "$scratch/source"
python -m pytest -o addopts= -q tests/test_wald_profile_ci.py::test_profile_respects_bounds tests/test_wald_profile_ci.py::test_profile_end_is_nan_when_a_refit_does_not_converge tests/test_mirt_m4_scoring.py::test_ml_3pl_bimodal_global_supremum_returns_neg_inf
