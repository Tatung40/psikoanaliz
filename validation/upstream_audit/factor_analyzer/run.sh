#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd -P)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$src/../../global_output_closure"
sha256sum -c <<'END'
8e019ad3262aff67dc17d3812344ee399dd3fef49bb4734a693eff05685afaf0  MASTER_INVENTORY.csv
d4d763152b44fae579a02bdb8e7058e489865450098095fa7e91d86c8a10c1fc  MASTER_INVENTORY.json
END
scratch=$(mktemp -d)
echo "Scratch evidence $scratch"
cd "$scratch"
git clone -q "${FA_REPO:-https://github.com/EducationalTestingService/factor_analyzer.git}" main
git -C main checkout -q de933d26808039d965c117874c67260ec5149690
test "$(git -C main rev-parse 'v0.5.1^{commit}')" = 6a1db9f9d6cb28f2725bf902c9e447c94eb6bfba
curl -fsSL https://files.pythonhosted.org/packages/28/19/089a65c4cf7ea407ab001846989b44cf83bc488a6e1fe68e950607251720/factor_analyzer-0.5.1.tar.gz -o release.tgz
echo '03703cd128ee9f91c9bd191a452b06e4a28296b5a24d11823ebb5d8250e8fdf6  release.tgz'|sha256sum -c
mkdir release
tar xf release.tgz -C release --strip-components=1
mkdir tag
git -C main archive v0.5.1 factor_analyzer |tar xf - -C tag
diff -r tag/factor_analyzer release/factor_analyzer
cp -r main patched
for p in "$src"/patches/*.diff; do git -C patched apply "$p"; done
git -C patched diff --exit-code -- tests
export PYTHONWARNINGS=ignore::FutureWarning
PYTHONPATH="$PWD/main:$src:${PYTHONPATH:-}" python -c "from base import *; np.savetxt('L',FactorAnalyzer(3,rotation=None).fit(y).loadings_)"
Rscript "$src/ref.R" >R.txt 2>&1 || { cat R.txt; exit 1; }
for d in main release patched; do
 PYTHONPATH="$PWD/$d:${PYTHONPATH:-}" python "$src/check.py" "$d" |tee "$d.txt"
done
for d in main patched; do
 (cd "$d" && python -m unittest discover -s tests) >"$d-suite.txt" 2>&1 || { grep -A10 -E '^ERROR:|^FAIL:' "$d-suite.txt"; exit 1; }
 grep -E '^Ran |^OK$' "$d-suite.txt"
done
cp -r main gamma
git -C gamma apply "$src/history/gamma.diff"
if (cd gamma && python -m unittest discover -s tests -p test_expected_rotator.py -k test_07_oblimin_minres_2_factors_gamma) >gamma.txt 2>&1; then
 echo 'Historical fixture conflict disappeared. Review required.'
 exit 1
fi
grep '^FAIL: test_07_oblimin_minres_2_factors_gamma' gamma.txt
grep '^AssertionError:' gamma.txt
PYTHONPATH="$PWD/main:${PYTHONPATH:-}" python "$src/fisher.py" |tee fisher.txt
PYTHONPATH="$PWD/gamma:${PYTHONPATH:-}" python - <<'PY'
import numpy as np
from factor_analyzer.rotator import Rotator
import factor_analyzer, pathlib
assert pathlib.Path(factor_analyzer.__file__).resolve().parents[1] == pathlib.Path("gamma").resolve()
for g in (.5,-1):
    obj=Rotator(method="oblimin",gamma=g).fit(np.loadtxt("L"))
    for label,value in [("pat",obj.loadings_),("phi",obj.phi_)]:
        target=np.loadtxt(label+str(g))
        print("GPArotation",g,label,np.max(np.abs(target-value)))
        np.testing.assert_allclose(value,target,atol=1e-6,rtol=0)
PY
Rscript "$src/scales.R" >scales-R.txt 2>&1
cat scales-R.txt
cp -r patched units
git -C units apply "$src/coordinates.diff"
git -C units diff --exit-code -- tests
for d in patched units; do
 PYTHONPATH="$PWD/$d:${PYTHONPATH:-}" python "$src/scale_check.py" |tee "$d-scales.txt"
done
PYTHONPATH="$PWD/units:${PYTHONPATH:-}" python "$src/check.py" units |tee units.txt
(cd units && python -m unittest discover -s tests) >units-suite.txt 2>&1 || { grep -A10 -E '^ERROR:|^FAIL:' units-suite.txt; exit 1; }
grep -E '^Ran |^OK$' units-suite.txt
cp -r patched equamax
git -C equamax apply "$src/history/equamax-control.diff"
if (cd equamax && python -m unittest discover -s tests) >equamax-suite.txt 2>&1; then
 echo "Unexpected fixture agreement under changed kappa"
 exit 1
fi
grep '^FAIL: test_07_equamax_minres_2_factors' equamax-suite.txt
grep '^Ran 101 tests' equamax-suite.txt
grep '^FAILED (failures=1)' equamax-suite.txt
