# Conditional cone calibration: mathematical review email draft

**Subject:** Request for review: exact conditional cone calibration under fixed known geometry

Dear Colleague,

I would value your independent review of the following Gaussian cone result.

Let

\[
C_0=\{0\}\times K,\qquad
C_1=C_0+\{(u,Ru):u\in\mathbb R^d\},
\]

with fixed finite \(R\), closed convex \(K\), and

\[
X\sim N_d(0,I_d),\qquad
Y\sim N_m(\mu,I_m),\qquad X\perp Y,\qquad\mu\in K.
\]

For

\[
\Lambda(X,Y)=\operatorname{dist}^2((X,Y),C_0)
-\operatorname{dist}^2((X,Y),C_1),
\]

define, conditional on \(Y=y\),

\[
p_{\mathrm{cond}}(x,y)
=P_{X'\sim N_d(0,I_d)}
\{\Lambda(X',y)\ge\Lambda(x,y)\}.
\]

Because the conditional law of \(X\) is nuisance-free,
\(p_{\mathrm{cond}}\) is super-uniform for every \(\mu\in K\). Moreover,

\[
\Lambda(x,y)=\operatorname{dist}^2(y,K)+h_y^*(2x),
\quad
h_y(u)=\|u\|^2+\operatorname{dist}^2(y-Ru,K),
\]

and \(x\mapsto\Lambda(x,y)\) is strongly convex with modulus at least

\[
\frac{2}{1+\|R\|_{\mathrm{op}}^2}.
\]

Thus its Gaussian conditional distribution is atomless, giving exact
conditional uniformity for fixed known geometry.

Protocol and algebra check:

- https://github.com/Tatung40/psikoanaliz/blob/572f386f3bef02349003086616a1f70ab3728290/validation/boundary_cone/CONDITIONAL_CALIBRATION_RESEARCH_PROTOCOL.md
- https://github.com/Tatung40/psikoanaliz/blob/572f386f3bef02349003086616a1f70ab3728290/validation/evidence/conditional_cone/FIXED_GEOMETRY_ALGEBRA.md

The scope restriction is essential: this does not justify replacing \(R,K\)
with information geometry estimated from the same responses, nor does it
establish finite-sample validity for the 3PL/4PL likelihood. I am therefore
seeking review of the fixed-known-geometry theorem only, particularly the
conjugacy/strong-convexity step and the atomlessness argument.

Best regards,

Mehmet Taha Eser
