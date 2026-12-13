#!/usr/bin/env bash
set -eu
: "${REPO:?Set REPO to upstream checkout}"
test "$(git -C "$REPO" rev-parse HEAD)" = be05f9f9d264b288363c2a0d7126de6156d31a5c
here=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$REPO/src:$REPO/tests:${PYTHONPATH:-}" JAX_ENABLE_X64=True PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$here/../group.py" patched
python "$here/../score.py" patched
python "$here/profile.py" original
python "$here/probes.py"
cd "$REPO"
python -m pytest -o addopts= -q tests/test_m5_dif.py::test_set_shared_works_on_equality_classes tests/test_m5_dif.py::test_add_refuses_a_merged_class_with_different_bounds
