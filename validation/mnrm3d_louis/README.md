# Frozen masked MNRM3D Louis information — qualified evidence

Independent R mirt 1.48 comparison: [run 50206219303](https://github.com/Tatung40/psikoanaliz/actions/runs/50206219303), exact commit e5669930c181c7f2441681f8ed3b641e9a821f9e. All ten comparison gates passed. Python native 70.690772 CPU s; R 196.090506 CPU s; total 266.781278 CPU s. No new item calibration or Monte Carlo.

| Metric | Reference-3 chart | Back-transformed reference-0 chart |
|---|---:|---:|
| Maximum SE difference, absolute | 6.979668513373838e-6 | 1.3108502391112609e-5 |
| Maximum standardized covariance difference | 5.286139913119385e-6 | 4.225216842288287e-6 |
| Native information conditioning | 15162.957129476768 | 21511.413385897773 |
| Native score-Jacobian stability | 2.450105515460685e-8 | 2.4501055154606803e-8 |

The exact linear information congruence gap was 2.688210484248586e-14; maximum Python/R probability gap 4.996003610813204e-16. The SE threshold is componentwise 1e-5 + 0.001*abs(R), not a global absolute threshold. Both coordinate charts pass numerical covariance and SE comparisons.

The archived point meets the alternate reference-3 interior limit (max slope 4.266041587999126), but **does not** meet the original reference-0 limit (6.963828582659804). The alternative chart was identified by exploratory inspection, so the evidence is explicitly qualified to the frozen synthetic N1050/J12/C4 masked profile. It does not establish general runtime or population coverage, independent calibration equivalence, or CI/p-value validity. The two original historical cells remain unchanged; their qualified numerical evidence is recorded separately in SCOPED_EVIDENCE.json. No production change or original 699-cell promotion.

The base64 file encodes the exact raw aggregate Actions ZIP, not a regenerated or synthetic evidence file. The ZIP and each member are SHA-256 pinned in EVIDENCE_MANIFEST.json; only aggregate parameter, matrix, diagnostic and synthetic-profile evidence is present, no participant rows. COMPARISON.json is the exact comparison artifact member. Verify the archive and all matrix gates without any fitting, new R execution or Monte Carlo:

```sh
python -m validation.mnrm3d_louis.verify
python -m unittest discover -s tests -p test_mnrm3d_frozen_louis_evidence.py
```
