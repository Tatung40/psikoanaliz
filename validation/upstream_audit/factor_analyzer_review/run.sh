#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
src=$(cd "$(dirname "$0")" && pwd -P)
repo=$(git -C "$src" rev-parse --show-toplevel)
work=$(mktemp -d)
cd "$work"
our=48f47b9b5795c3aa3e491640eb7b1142ba6f83b8
other=4dda1b3d0961cc9e83d8c9c098d6b6ad827e17b1
git -C "$repo" archive "$our" validation/upstream_audit/factor_analyzer | tar xf -
git -C "$repo" archive "$other" audits/factor_analyzer | tar xf -
git clone -q "${FA_REPO:-https://github.com/EducationalTestingService/factor_analyzer.git}" main
git -C main checkout -q de933d26808039d965c117874c67260ec5149690
cp -r main cl
cp -r main codex
pkg=$work/validation/upstream_audit/factor_analyzer
(cd cl && patch -p0 --batch --fuzz=0 <../audits/factor_analyzer/corrections.diff)
for p in "$pkg"/patches/*.diff; do git -C codex apply "$p"; done
Rscript "$src/reference.R"
for d in main cl codex; do
 git -C "$d" diff --exit-code -- tests
 export PYTHONPATH="$work/$d:$pkg:$work/audits/factor_analyzer/harness:${EXTRA_LIB:-}"
 python "$src/review.py" "$d"
 if [ "$d" != main ]; then python "$src/more.py" "$d"; fi
done
