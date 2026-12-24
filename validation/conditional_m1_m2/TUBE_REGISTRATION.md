# Prospective linked-tube supplement

Retain the failed rectangular bounds (whitened deviations above 65 for
all four). No change to the original archive. No optimization iterations,
line searches, estimated model outputs, candidate refits or data generation.

Use a fixed formal power series at the archived center as a location
witness for an interval proof. In the exact active face, expand the
gradient of the original objective under a formal displacement h(t),
requiring the coefficients of t,t^2,t^3 to be minus the center free
score, zero, zero. Obtain them by coefficient arithmetic with the same
center linear system. Use their sum only to place a proof box. Never
accept the formal series as an estimate. No evaluations at intermediate
optimizer iterates. Independently enclose the score at the proof center,
including all active directions and outward normal signs. Test a full
ellipsoid cap of radius twice its verified whitened residual, or larger
fixed minimum 1e-10 in the archived whitening. Require strict inward
comparison. Enclose the gain directly against the archived continuous
likelihood plus the verified cap loss. Record any failures.

For a connected neighborhood use the convex hull of two such caps
around the archived and proof centers, intersected with feasibility.
Use interval Hessians at both ends, then verified interpolation along
the linked segment or direct subdivision to prove curvature throughout.
Scalar complex Cauchy bounds or interval Taylor remainders are permitted.
If only separate neighborhoods succeed, report this limitation.
No claim of a global optimum or change of historical gates.
