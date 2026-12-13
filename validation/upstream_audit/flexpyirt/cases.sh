set -eu
for mode in original patched; do
  if [ "$mode" = patched ]; then code="$PWD/fxpatch/src"; else code="$PWD/flex/src"; fi
  for test in profile group score; do
    echo "$mode $test"
    PYTHONPATH="$code:$PWD/flex/tests:${PYTHONPATH:-}" python "$src/$test.py" "$mode"
  done
done
