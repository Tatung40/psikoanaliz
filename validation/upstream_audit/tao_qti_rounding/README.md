# TAO QTI roundTo / equalRounded — shared rounding kernel: PATCH VERIFIED

Target: oat-sa/tao-item-runner-qti-fe 72e6acaa (HEAD of develop and master). Evidence only; not submitted, not merged. No existing evidence for this target was found in this repository. Tested with Node 22.23.5 and Python 3.13.18. Run `bash run.sh`; output in [results/run.txt](results/run.txt).

## IMS QTI 2.1 semantics (information model, roundTo / equalRounded)
- **significantFigures:** figures is an integer ≥ 1. The deciding digit is the (n+1)th digit counted from the first non-zero digit.
- **decimalPlaces:** figures is an integer ≥ 0. The deciding digit is the (n+1)th digit counted from the decimal point.
- **Rounding rule:** a deciding digit of 5 or more increases the nth digit by 1; otherwise the digits after it are dropped. The rule acts on the digits, so it is sign-symmetric (−2.5 → −3).
- **Special values:** NaN → NULL; ±INF → ±INF.
- **equalRounded:** true when both values are equal after rounding. Specification example: 3.175 and 3.183 to 3 significant figures are equal; 3.175 and 3.1749 are not.

## Defects at 72e6acaa (both operators carry duplicate copies of `decimalAdjust`)
1. significantFigures rounds to n **decimal places**: 20.1145 to 3 significant figures gives 20.115 instead of 20.1.
2. decimalPlaces uses `Math.floor`: 20.1135 to 3 decimal places gives 20.113 instead of 20.114, and negative values move away from zero (−0.4 to 0 places gives −1).
3. `Math.round` rounds negative ties toward +∞ (−2.5 → −2).
4. figures = 1 is rejected for significantFigures, and negative figures are accepted for decimalPlaces.
5. roundTo(NaN) returns NaN instead of NULL.

## Kernel ([qti-rounding-kernel.diff](qti-rounding-kernel.diff))
`operators/utils/round.js` (≈30 lines) works on the digit string of `Math.abs(x).toExponential()`, the shortest round-trip decimal representation. It keeps n digits, applies the deciding-digit rule with a string carry, and returns `Number(sign + digits + 'e' + exponent)`, which is the double nearest to the exact rounded decimal. There is no BigInt and no binary scaling. Both operators call it, together with `isValidFigures`.

Boundary results:
- 0 and −0 return 0.
- 0.005 to 2 decimal places gives 0.01.
- 1.005 to 2 decimal places gives 1.01 (rounding the decimal reading, not the binary value 1.00499…).
- Number.MAX_VALUE to 1 significant figure is 2e308, which overflows to Infinity, the IEEE nearest value.
- figures arrives already truncated to an integer by the preprocessor (`integerOrVariableRef`). Non-integer literals are invalid under the schema.

## Evidence
- **Upstream QUnit tests**, run unchanged in Node with a QUnit and AMD harness (no TAO installation):
  - original source with original tests: 27/27 pass;
  - patched source with original tests: 6 fail, and these are exactly the expectations that encode the defects (20.115 ×3, dp-floor 20.114, and two equalRounded cases);
  - original source with patched tests: 33/63 fail (preserved failing evidence);
  - patched source with patched tests: 63/63 pass.
- **Independent oracle:** Python `Decimal(repr(x)).quantize(..., ROUND_HALF_UP)`, which is half away from zero. The grid has 330,121 cases: ±m·10^k (m = 1..3000, k ∈ {−9, −6, −3, −1, 297}), extreme doubles, subnormals and 2^53+1, at 1–4 and 17 significant figures and 0–4 and 20 decimal places. Original engines: 142,789 mismatches. Patched: 0.
