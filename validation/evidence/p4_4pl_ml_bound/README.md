# 4PL ML d-bound evidence (aggregates only)
Inputs (scored GercekVeri 707x25, archived R reference) are NOT committed; scripts read them from /tmp/irt.
- probe4*: matched objective; constraint (d>=.5) vs quadrature vs optimization decomposition.
- r_tight.*: R mirt 1.48 4PL, TOL 1e-8, NCYCLES 20000, 61 nodes [-6,6]. DID NOT CONVERGE (disclosed); item parameters + logLik only.
- compare_tight.*, validate_fix.*: production refinement vs tight R: a/b .025, c/d .008, |dLL| .026, EAP .007 (thresholds .05/.02/.5/.02).
Threshold agreement is not certification; 4PL ML SE/CI remain withheld after refinement.
