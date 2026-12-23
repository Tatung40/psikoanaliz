# Conditional cone calibration: research protocol

Status: **RESEARCH ONLY — NO PRODUCTION OR INFERENCE CHANGE**

This protocol follows the fixed-\(m\) pointwise-envelope work without modifying
the production likelihood ratio, receipts, public p-values, Holm procedure,
historical evidence or status inventory.

## 1. Gaussian experiment

After profiling and whitening, let

\[
C_0=\{0\}\times K,\qquad
C_1=C_0+L_R,\qquad
L_R=\{(u,Ru):u\in\mathbb R^d\},
\]

where \(K\subset\mathbb R^m\) is a closed convex cone and \(R\) is a fixed,
finite \(m\times d\) matrix. Under the null,

\[
X\sim N_d(0,I_d),\qquad
Y\sim N_m(\mu,I_m),\qquad
X\perp Y,\qquad \mu\in K.
\]

Define

\[
\Lambda(X,Y)=\operatorname{dist}^2((X,Y),C_0)
-\operatorname{dist}^2((X,Y),C_1).
\]

For fixed \(y\), let \(T_y(x)=\Lambda(x,y)\). With an independent
\(X'\sim N_d(0,I_d)\), define

\[
p_{\mathrm{cond}}(x,y)
=P\{T_y(X')\ge T_y(x)\}.
\]

This is not a beta-bound, Berger–Boos construction, chi-bar mixture, bootstrap
or response-level simulation.

## 2. Conditional validity

For every fixed known finite \(R\), closed convex \(K\), and every \(\mu\in K\),

\[
P_\mu\{p_{\mathrm{cond}}(X,Y)\le\alpha\}\le\alpha,
\qquad 0\le\alpha\le1.
\]

Conditional on \(Y=y\), \(X\) remains \(N_d(0,I_d)\) and its law contains no
\(\mu\). The survival-rank lemma gives conditional super-uniformity for any
measurable \(T_y\); integration over \(Y\) proves the result. No
least-favourable drift is assumed.

The right-tail definition is conservative even if atoms occur. Without an
atomlessness result, exact randomization is available:

\[
p_{\mathrm{rand}}
=P\{T_y(X')>T_y(x)\}
+U\,P\{T_y(X')=T_y(x)\},
\qquad U\sim\operatorname{Unif}(0,1).
\]

## 3. Atomlessness

Write

\[
q_y(u)=\operatorname{dist}^2(y-Ru,K),\qquad
h_y(u)=\|u\|^2+q_y(u).
\]

Expanding the minimization over \(u\) gives

\[
T_y(x)=\operatorname{dist}^2(y,K)+h_y^*(2x).
\]

Squared distance to a closed convex set is continuously differentiable with
2-Lipschitz gradient. Hence \(h_y\) is finite, convex, 2-strongly convex, and
has gradient Lipschitz constant at most

\[
2(1+\|R\|_{\mathrm{op}}^2).
\]

Its conjugate is strongly convex, so \(x\mapsto T_y(x)\) is strongly convex
with modulus at least

\[
\frac{2}{1+\|R\|_{\mathrm{op}}^2}.
\]

A level equation has at most two solutions on every coordinate-parallel line.
Fubini's theorem therefore gives Lebesgue-null level sets. Since \(X\) has a
density, \(T_y(X)\) is atomless and \(p_{\mathrm{cond}}\mid Y=y\) is exactly
uniform.

The atom-safe super-uniform result in Section 2 remains the controlling claim.

## 4. Scope restriction

The theorem treats \(R\) and \(K\) as fixed and known. In joint DIF they are
derived from information estimated from the same responses that generate the
likelihood-ratio statistic. Conditioning on \(Y\) does not make this plug-in
geometry independent of \(X\). This protocol therefore does not authorize:

- replacing \(R,K\) by same-fit estimates;
- finite-sample claims for the 3PL/4PL response likelihood;
- uniform asymptotic transfer without a separate joint approximation theorem;
- changing \(m=12\) for 3PL or \(m=24\) for 4PL;
- releasing p-values, Holm values or confidence statements.

Possible future routes are sample splitting with geometry estimated from an
independent split, or a joint theorem for the statistic and estimated geometry.
Neither route is assumed or implemented.

## 5. Verification plan

No IRT responses are generated or fitted.

1. Verify the distance identity for \(d\in\{1,2,4\}\),
   \(m\in\{1,12,24\}\) against independent convex projection.
2. At prespecified fixed geometries and \(y\) values, compare deterministic
   integration over \(X\) with the conditional tail.
3. Search for flat regions and audit the strong-convexity lower bound.
4. Compare known-geometry power with the frozen geometry-free envelope.
5. Construct \(X\)-dependent plug-in geometries to demonstrate why the
   fixed-geometry proof cannot be transferred automatically.
6. If numerical draws are used, employ the exchangeable add-one rank
   \((1+\#\{T_b\ge T_{\mathrm{obs}}\})/(B+1)\) and report its resolution.

## 6. Stop rules

Stop without production changes if the projection identity fails,
atomlessness is falsified, fixed-geometry size fails beyond certified numerical
error, or implementation would require unproved same-fit plug-in geometry.

A successful Gaussian audit establishes only a fixed-known-geometry research
result. Response-level fitting or public output requires a separate prospective
protocol and explicit authorization.
