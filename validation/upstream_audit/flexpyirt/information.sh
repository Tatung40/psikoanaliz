set -eu
python -m pytest -o addopts= -q -v \
 tests/test_m3_3pl_4pl.py::test_fourpl_finite_grad_and_hessian_at_boundaries \
 tests/test_m3_3pl_4pl.py::test_fourpl_invalid_asymptotes_give_nan \
 tests/test_m3_priors.py::test_eval_log_prior_branch_free_gradients_and_hessians \
 tests/test_m7_information.py::test_information_closed_forms_2pl_3pl \
 tests/test_m7_information.py::test_information_matches_finite_differences_for_every_family
