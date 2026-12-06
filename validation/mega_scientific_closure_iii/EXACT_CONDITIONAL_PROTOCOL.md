# Known-item exact interval: prospective proof and scope
This is a new interval mechanism, not a repetition of successful RSM point/scoring references.
Use the immutable Batch2 point.json, all eight RSM items and a predetermined seven-item observed subset.
Also compare ten equal known binary Rasch difficulties against R stats::binom.test exact Clopper-Pearson intervals.

With fixed item parameters the response sum S has P_theta(S=s)=c_s exp(s theta)/Z(theta), c_s>0.
The likelihood ratio for theta2>theta1 is proportional to exp(s(theta2-theta1)), hence monotone in S.
For alpha=.05 define lower(s) by P_lower(S>=s)=alpha/2 (lower(0)=-infinity),
and upper(s) by P_upper(S<=s)=alpha/2 (upper(Smax)=+infinity).
For every fixed true theta, the rejection probabilities of the two discrete one-sided tail tests are each <=alpha/2.
Their union has probability <=alpha, so P_theta(lower(S)<=theta<=upper(S))>=.95 FOR EVERY theta.
This is an analytical finite-sample conditional coverage proof. Grid coverage is only a numerical diagnostic.
The same argument holds after conditioning on an ignorable, fixed observed-item subset; blank persons are not scored.
It does NOT establish coverage after estimating the item parameters, informative missingness, or unconditional repeated calibration.
It does not certify existing MAP/MLE/EAPsum curvature/posterior intervals.

Independent R reference: enumerate all 4^8 category vectors ONCE to obtain score coefficients; stats::uniroot in physical theta.
Native independent check: item probability convolution and scipy.optimize.brentq; binary control uses stats::binom.test.
No item optimization/calibration or Monte Carlo. Endpoints agreement<=1e-8; probability<=1e-10; infinity endpoints must match exactly.
Only matching historical cells may change; none of the seven registered RSM repeated-calibration CI cells matches this conditional interval method.
No inferential inventory promotion from this proof. CPU bound300s total (R150/Python150), actual process CPU recorded.
