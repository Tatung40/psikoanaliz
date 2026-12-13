#!/usr/bin/env bash
set -eu
: "${REPO:?Set REPO to a clean pinned upstream checkout}"
here=$(cd "$(dirname "$0")" && pwd)
test "$(git -C "$REPO" rev-parse HEAD)" = be05f9f9d264b288363c2a0d7126de6156d31a5c
tmp=$(mktemp -d)
git clone -q "$REPO" "$tmp/source"
git -C "$tmp/source" checkout -q --detach be05f9f9d264b288363c2a0d7126de6156d31a5c
git -C "$tmp/source" apply "$here/integrated.diff"
export PYTHONPATH="$tmp/source/src:$tmp/source/tests:${PYTHONPATH:-}" JAX_ENABLE_X64=True PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$here/adversarial.py"
python "$here/warning_api.py"
python "$here/../check.py"
python "$here/../policy.py"
cd "$tmp/source"
python -m ruff check src/flexpyirt/_ml_adaptive.py src/flexpyirt/inference.py src/flexpyirt/result.py
python -m ruff format --check src/flexpyirt/_ml_adaptive.py src/flexpyirt/inference.py src/flexpyirt/result.py
python -m mypy --follow-imports=silent src/flexpyirt/_ml_adaptive.py
python -m pytest -o addopts= -q tests/test_m4_scoring.py::test_ml_diverged_sign_uses_theta_hat_unless_endpoint_dominates tests/test_mirt_m4_scoring.py::test_ml_3pl_bimodal_global_supremum_returns_neg_inf 'tests/test_mirt_m4_scoring.py::test_map_ml_wle_agree_with_mirt[v11_3pl-ML]'
