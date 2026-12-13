set -eu
python -m pytest -o addopts= -q -v \
 'tests/test_mirt_m1.py::test_loglik[v1_lsat7_2pl-False]' \
 'tests/test_mirt_m1.py::test_item_parameters[v1_lsat7_2pl-False]' \
 'tests/test_mirt_m1.py::test_em_monotone[v1_lsat7_2pl-False]' \
 'tests/test_mirt_m1.py::test_oakes_se_matches_mirt_oakes[v1_lsat7_2pl-False]' \
 'tests/test_mirt_m1.py::test_oakes_equals_hessian[v1_lsat7_2pl-False]' \
 'tests/test_mirt_m1.py::test_hessian_se_matches_mirt_richardson[v1_lsat7_2pl-False]' \
 'tests/test_mirt_m4_scoring.py::test_loglik_at_mirt_estimates[missing_2pl]' \
 'tests/test_mirt_m4_scoring.py::test_eap_agrees_with_mirt[missing_2pl]' \
 'tests/test_mirt_m4_scoring.py::test_map_ml_wle_agree_with_mirt[missing_2pl-ML]' \
 'tests/test_mirt_m4_scoring.py::test_map_ml_wle_agree_with_mirt[v11_3pl-ML]' \
 'tests/test_mirt_m4_scoring.py::test_ml_3pl_bimodal_global_supremum_returns_neg_inf' \
 'tests/test_mirt_m5_dif.py::test_dif_matches_mirt[add_d-False]' \
 'tests/test_m4_scoring.py::test_ml_diverged_sign_uses_theta_hat_unless_endpoint_dominates'
