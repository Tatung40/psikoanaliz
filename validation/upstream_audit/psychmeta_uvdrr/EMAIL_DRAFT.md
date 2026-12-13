Subject: psychmeta 2.7.0 correct_r(): restricted X-only correction (rtyi) divides by ryy

Dear Dr. Dahlke and Dr. Wiernik,

In correct_r_uvdrr() (R/correct_r.R line 540, CRAN 2.7.0 and GitHub master fa3a474):

  rtyi <- rxyi / sqrt(ryy)

duplicates rxpi. The documented estimand of rtyi is the restricted correlation corrected for measurement error in X only, which should be rxyi / sqrt(rxxi).

  correct_r("uvdrr_x", rxyi = .3, ux = 1, rxx = .9, ryy = .4)

This returns rtyi = 0.474, but rtya = 0.316. Without restriction (ux = 1) the two should be equal. For "uvdrr_y" the same value appears as rxpi. Through correct_r(), correct_d() inherits the error in dGyi (uvdrr_g) and dgpi (uvdrr_y). ma_r() is unaffected because it calls .correct_r_uvdrr() directly.

A second, related issue: for "uvdrr_y" and "uvirr_y" with n supplied, the relabeling loop at lines 447–450 does not swap anything. It renames the list to its existing names and then copies each element onto itself. So rxpi, rtyi, rxpa and rtya come back with X and Y reversed:

  correct_r("uvdrr_y", rxyi = .3, uy = 1, rxx = .9, ryy = .4, n = 100)

The fixes:

  - rtyi <- rxyi / sqrt(ryy)
  + rtyi <- rxyi / sqrt(rxxi)

and, in the list branch:

  names(out[["correlations"]]) <- new_names
  out[["correlations"]] <- out[["correlations"]][old_names]

We checked that all other outputs of correct_r(), correct_d() and ma_r() are unchanged. Patches and regression scripts are available on request.

Best regards,
