# U12 patch history
- `u12_v1_lnsrlb_info-8.patch`: first patch (lnsrlb; WARN & f>=fold -> info=-8 -> memory refresh / ABNORMAL, code 52). Superseded: `-8` already means "triangular system is singular"; it changes trajectories (39 status and 16 par changes on the 288-run harness battery).
- `u12_v2_mainlb_status51_no_pgtol_priority.diff`: status-only version (code 51). Superseded: if x moved with equal f, it could pre-empt a PGTOL convergence at the evaluated point.
- `../u12.patch` (= `../submission/lbfgsb_warning_status.diff`): final v3 = v2 + PGTOL priority.
