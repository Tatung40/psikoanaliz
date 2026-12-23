# Conditional cone calibration: research protocol

Status: **RESEARCH ONLY — NO PRODUCTION OR INFERENCE CHANGE**

Base commit: `0762ea1f5d2893df24acaa86645eaafa5c9a6aea`.

This protocol follows the fixed-(m) pointwise envelope work without modifying
`POINTWISE_BOUND_PROTOCOL.md`, V2 receipts, public p-values, Holm, the 699-cell
inventory, historical evidence or any estimator.

## 1. Gaussian experiment and target

After profiling and whitening, let

[
C_0={0}	imes K,qquad C_1=C_0+L_R,qquad
L_R={(u,Ru):uinmathbb R^d},
]

where (Ksubsetmathbb R^m) is a closed convex cone and (R) is a fixed,
finite (m	imes d) matrix. Under the null,

[
Xsim N_d(0,I_d),qquad Ysim N_m(mu,I_m),qquad Xperp Y,qquad muin K,
]

and

[
Lambda(X,Y)=operatorname{dist}^2((X,Y),C_0)
             -operatorname{dist}^2((X,Y),C_1).
]

For fixed (y), define (T_y(x)=Lambda(x,y)) and, with an independent
(X'sim N_d(0,I_d)),

[
p_{m cond}(x,y)=P{T_y(X')ge T_y(x)}.
]

This is not a beta-bound, Berger--Boos construction, chi-bar mixture, bootstrap
or response-level simulation.

## 2. Conditional validity theorem

For every fixed known finite (R), closed convex (K), and every (muin K),

[
P_mu{p_{m cond}(X,Y)lealpha}lealpha,qquad 0lealphale1.
]

The result is nonasymptotic in the stated Gaussian experiment and uniform in
the null drift (mu). Conditional on (Y=y), the law of (X) remains
(N_d(0,I_d)) and contains no (mu). The ordinary survival-rank lemma gives
conditional super-uniformity for any measurable (T_y); integrating over
(Y) proves the claim. No least-favourable drift is assumed.

The conservative right-tail definition remains valid even if atoms occur. An
exact randomized form, valid without atomlessness, is

[
p_{m rand}=P{T_y(X')>T_y(x)}
 +U,P{T_y(X')=T_y(x)},quad Usim{m Unif}(0,1).
]

## 3. Atomlessness for the registered cone functional

Write

[
q_y(u)=operatorname{dist}^2(y-Ru,K),qquad
h_y(u)=|u|^2+q_y(u).
]

Direct expansion of the minimization over (u) gives

[
T_y(x)=operatorname{dist}^2(y,K)+h_y^*(2x).
]

Squared distance to a closed convex set is continuously differentiable with
2-Lipschitz gradient. Therefore (h_y) is finite, convex, 2-strongly convex,
and has gradient Lipschitz constant at most
(2(1+|R|_{m op}^2)). Its conjugate is strongly convex; consequently
(xmapsto T_y(x)) is strongly convex. On every line parallel to a coordinate
axis, a level equation has at most two solutions. Fubini's theorem therefore
gives Lebesgue-null level sets. Since (X) has a density,
(T_y(X)) is atomless and (p_{m cond}mid Y=y) is exactly uniform.

The atom-safe super-uniform theorem in Section 2 is the controlling result.
The atomlessness argument must be independently checked before any exactness
claim is used elsewhere.

## 4. What this theorem does not establish

The theorem treats (R) and (K) as fixed and known. In joint DIF they are
derived from estimated information using the same responses that generate the
likelihood-ratio statistic. Conditioning on (Y) does not by itself make that
random plug-in geometry independent of (X). Consequently this protocol does
not authorize:

- replacing (R,K) by same-fit estimates;
- claiming finite-sample validity for the 3PL/4PL response likelihood;
- claiming uniform asymptotic transfer without a joint approximation theorem;
- changing (m=12) for 3PL or (m=24) for 4PL;
- releasing p-values, Holm values or confidence statements.

Possible future transfer routes are sample splitting with geometry fixed by an
independent split, or a proof for the joint law of the statistic and estimated
geometry. Neither route is assumed or implemented here.

## 5. Deterministic falsification and verification plan

No IRT responses are generated or fitted.

1. **Projection identity:** for (din{1,2,4}), (min{1,12,24}), verify
   the distance formula against an independent convex projection.
2. **Conditional size:** at prespecified orthant and nonorthant geometries,
   condition on fixed (y) values at the vertex, faces and interior; compare
   deterministic quadrature of (X) with the nominal tail.
3. **Atom audit:** search for flat regions and verify the strong-convexity lower
   bound numerically. A counterexample withdraws exactness but not the
   conservative right-tail theorem.
4. **Known-geometry power:** compare conditional calibration with the frozen
   geometry-free mixture bound at identical Gaussian points. This is
   descriptive and cannot promote production inference.
5. **Plug-in falsification:** construct geometries depending on (X) and show
   that the fixed-geometry proof no longer applies. No validity is inferred
   from a favourable finite grid.
6. **Monte Carlo p-value:** if random draws are used, employ an exchangeable
   add-one rank ((1+#{T_bge T_{m obs}})/(B+1)), prespecify (B), and
   report its finite-(B) resolution separately from the mathematical test.

## 6. Stop rules

Stop without production changes if any of the following occurs:

- the projection identity fails;
- the atomlessness proof is falsified;
- exact conditional size fails for fixed known geometry beyond certified
  numerical error;
- implementation requires same-fit plug-in geometry without a proof;
- the method changes the registered likelihood ratio or nuisance dimension.

A successful Gaussian audit establishes only a research theorem for known
geometry. A separate prospective protocol and explicit authorization are
required before response-level fitting, receipt integration or public output.
