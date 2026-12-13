Subject — Robust CFI/RNI/TLI fall back to ordinary formulas when one correction equals1

Dear Professor Rosseel,

I independently reproduced a branch-condition error in lavaan0.7-4 and maintainer HEAD5e801146. In R/lav_fit_cfi.R, lav_fit_cfi, lav_fit_rni and lav_fit_tli use robust noncentralities only when both c_hat and c_hat_null differ from1. Each factor belongs to a separate model, so one equal to1 should not disable the other correction.

For T20,df10,T0100,df020,c1,c02, the current CFI/RNI are .875 and TLI .75. The corrected noncentrality formulas give .8333333 and .6666667. The original values jump at exactly c=1 despite continuity of the definitions.

The attached deterministic public DWLS example supplies an attainable positive-definite NACOV, derived from explicit population fourth moments. It produces target c=1 and baseline c0=4/3. Public robust CFI/RNI are .8910620 instead of .8890337; TLI is .8365929 instead of .8335505. This supplies known population NACOV separately from the observed sample covariance.

The three-condition patch uses supplied/default factors whenever df>0. It preserves ordinary results when both factors are1 and handles a single supplied factor. Assertions verify direct formulas, continuity, defaults and public fitMeasures on both versions. Source hashes, the population construction, script and complete transcripts are included in the evidence folder.

I found related issues #95, #443 and #662, but none describing this particular branch. The report concerns one defect affecting three indices.

Kind regards,
Mehmet Taha Eser
