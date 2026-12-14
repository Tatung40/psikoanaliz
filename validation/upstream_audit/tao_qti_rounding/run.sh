#!/usr/bin/env bash
# oat-sa/tao-item-runner-qti-fe 72e6acaa (develop = master = HEAD): original vs patched roundTo/equalRounded. Node >= 20, Python 3, git, npm.
set -u; src=$(cd "$(dirname "$0")" && pwd -P); cd "$(mktemp -d)"
git init -q orig; git -C orig fetch -q --depth 1 https://github.com/oat-sa/tao-item-runner-qti-fe 72e6acaa0014f3f66c95e7aa5b9dcd0db3fa0c66; git -C orig checkout -q FETCH_HEAD
cp -a orig patched; git -C patched apply "$src/qti-rounding-kernel.diff"
cp "$src"/harness/* .; npm init -y >/dev/null; npm i -s lodash@4.17.21 qunit@2 >/dev/null 2>&1
T=test/scoring/processor/expressions/operators
for s in orig patched; do for t in orig patched; do
  echo "== QUnit: source=$s tests=$t (expected: orig/orig 27/27, orig/patched 33 fail, patched/orig 6 fail = bug-encoding expectations, patched/patched 63/63)"
  TAO_SRC=$PWD/$s/src node --no-warnings --import ./register.mjs run_qunit.mjs $t/$T/roundTo/test.js $t/$T/equalRounded/test.js; done; done
for s in orig patched; do echo "== operator engines vs Python Decimal ROUND_HALF_UP oracle: $s"
  ENGINE_FROM_OPERATOR=1 TAO_SRC=$PWD/$s/src node --no-warnings --import ./register.mjs kernel_grid.mjs | python3 oracle.py | tail -6; done
node --version; python3 --version
