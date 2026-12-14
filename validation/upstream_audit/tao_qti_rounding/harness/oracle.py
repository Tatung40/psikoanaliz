# Independent reference: Python Decimal on repr(x) (shortest round-trip, same digits as JS), ROUND_HALF_UP (= half away from zero).
import sys
from decimal import Decimal, ROUND_HALF_UP, getcontext
getcontext().prec = 1000; getcontext().Emax = 10**6; getcontext().Emin = -10**6
bad = n = 0
for line in sys.stdin:
    v, mode, f, got = line.strip().split('|'); f = int(f)
    x = float(v); d = Decimal(repr(x))
    if x == 0: ref = 0.0
    else:
        q = Decimal(1).scaleb(d.adjusted() - f + 1) if mode == 'significantFigures' else Decimal(1).scaleb(-f)
        r = d.quantize(q, rounding=ROUND_HALF_UP)
        try: ref = float(r)
        except OverflowError: ref = float('inf') if r > 0 else float('-inf')
    ref = ref + 0.0
    g = float(got.replace('Infinity', 'inf'))
    n += 1
    if not (g == ref and repr(g) == repr(ref)):
        bad += 1
        if bad <= 10: print('MISMATCH', v, mode, f, got, repr(ref))
print(f'cases {n} mismatches {bad}'); sys.exit(1 if bad else 0)
