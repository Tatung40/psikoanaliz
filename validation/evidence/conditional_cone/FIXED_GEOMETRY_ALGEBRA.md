# Fixed-geometry conditional calibration: algebra check

Status: **PASS IN THE GAUSSIAN EXPERIMENT ONLY**

No response data, fit, bootstrap, production p-value or Holm calculation is
used here.

## Strong convexity

For fixed \(y\),

\[
T_y(x)=\operatorname{dist}^2(y,K)+h_y^*(2x),\qquad
h_y(u)=\|u\|^2+\operatorname{dist}^2(y-Ru,K).
\]

The strong-convexity modulus is bounded below by

\[
\frac{2}{1+\|R\|_{\mathrm{op}}^2}>0
\]

for every finite fixed \(R\). Thus the level sets of \(T_y\) have Gaussian
measure zero and the fixed-geometry conditional distribution is atomless.

## Closed-form check

Let \(d=1\), \(m\in\{1,12,24\}\), \(K=\mathbb R_+^m\),
\(R=e_1\), and \(y=-e_1\). Coordinates after the first cancel. For
\(X\sim N(0,1)\),

\[
T_y(x)=x^2+1-\frac{(x+1)_+^2}{2}
=\begin{cases}
x^2+1,&x\le-1,\\
(x-1)^2/2,&x>-1.
\end{cases}
\]

At \(x=4\),

\[
T_y(4)=4.5,\qquad
P\{T_y(X)\ge4.5\}
=\Phi(-\sqrt{3.5})+1-\Phi(4)
=0.03071608581153.
\]

At \(x=3\),

\[
T_y(3)=2,\qquad
P\{T_y(X)\ge2\}
=\Phi(-1)+1-\Phi(3)
=0.16000515196308.
\]

The results are identical for \(m=1,12,24\) in this construction. They verify
the distance formula and conditional-tail calculation without simulation.
They do not justify same-fit plug-in geometry or transfer validity for the
3PL/4PL likelihood.
