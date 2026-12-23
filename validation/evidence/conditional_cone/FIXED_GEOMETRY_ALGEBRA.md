# Fixed-geometry conditional calibration: independent algebra check

Status: **PASS IN THE GAUSSIAN EXPERIMENT ONLY**

Related protocol:
`validation/boundary_cone/CONDITIONAL_CALIBRATION_RESEARCH_PROTOCOL.md`.

No response data, fit, bootstrap, production p-value or Holm calculation is
used here.

## Strong convexity

For fixed (y), write

[
T_y(x)=operatorname{dist}^2(y,K)+h_y^*(2x),qquad
h_y(u)=|u|^2+operatorname{dist}^2(y-Ru,K).
]

The graph subspace contribution, equivalently the smoothness/conjugacy
argument, gives the lower strong-convexity modulus

[
rac{2}{1+|R|_{m op}^2}.
]

It is strictly positive for every finite fixed (R). Hence level sets of
(T_y) have Gaussian measure zero and the fixed-geometry conditional
distribution is atomless.

## Closed-form check

Let (d=1), (min{1,12,24}), (K=mathbb R_+^m),
(R=e_1), and (y=-e_1). All nuisance coordinates after the first cancel.
For (Xsim N(0,1)),

[
T_y(x)=x^2+1-rac{(x+1)_+^2}{2}
=egin{cases}
x^2+1,&xle-1,\
(x-1)^2/2,&x>-1.
end{cases}
]

At (x=4),

[
T_y(4)=4.5,qquad
P{T_y(X)ge4.5}
=Phi(-sqrt{3.5})+1-Phi(4)
=0.03071608581153.
]

At (x=3),

[
T_y(3)=2,qquad
P{T_y(X)ge2}
=Phi(-1)+1-Phi(3)
=0.16000515196308.
]

The results are identical for (m=1,12,24) in this construction. They verify
the distance formula and conditional-tail calculation without simulation.
They do not justify same-fit plug-in geometry or transfer validity for the
3PL/4PL likelihood.
