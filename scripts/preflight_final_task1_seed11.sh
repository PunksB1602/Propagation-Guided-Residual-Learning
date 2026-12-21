#!/usr/bin/env bash
# Final pre-experiment preflight for ICASSP Task 1 seed 11 (WallPath-PI).
# Verifies repo cleanliness, environment, tests, data, readiness, and leakage
# before the long final training run. Does NOT train unless --run-training.
set -euo pipefail

ALLOW_DIRTY=0; CONVERT_IF_MISSING=0; RUN_TRAINING=0; TEST_FAIL_CLOSED=0
for a in "$@"; do case "$a" in
  --allow-dirty) ALLOW_DIRTY=1 ;;
  --convert-if-missing) CONVERT_IF_MISSING=1 ;;
  --run-training) RUN_TRAINING=1 ;;
  --test-fail-closed) TEST_FAIL_CLOSED=1 ;;
  *) echo "Unknown arg: $a"; exit 2 ;;
esac; done

CONFIG="configs/config_icassp2025_task1_final_sparse_seed11.yaml"
RAW_ROOT="data/icassp2025_indoor_raw"
CONV_ROOT="data/icassp2025_indoor_converted_task1_full"
AUDIT_DIR="results/leakage_audit/pre_final_seed11"
PY="${PYTHON:-python}"
step() { echo "==== $1 ===="; }

require_overall_pass() {
  local report="$1"

  if [ ! -f "$report" ]; then
    echo "Leakage audit did not create the expected report: $report" >&2
    return 1
  fi

  if ! grep -Eq '^[[:space:]]*OVERALL:[[:space:]]*PASS[[:space:]]*$' "$report"; then
    echo "Leakage audit report does not contain an exact OVERALL: PASS result." >&2
    return 1
  fi
}

if [ "$TEST_FAIL_CLOSED" -eq 1 ]; then
  step "Fail-closed leakage-report self-test"
  test_dir="$(mktemp -d)"
  trap 'rm -rf "$test_dir"' EXIT

  printf 'component: PASS\nOVERALL: FAIL\n' > "$test_dir/mixed.txt"
  if require_overall_pass "$test_dir/mixed.txt" 2>/dev/null; then
    echo "Self-test failed: mixed PASS/FAIL report was accepted." >&2
    exit 1
  fi

  if require_overall_pass "$test_dir/missing.txt" 2>/dev/null; then
    echo "Self-test failed: missing report was accepted." >&2
    exit 1
  fi

  printf '  OVERALL: PASS  \n' > "$test_dir/pass.txt"
  require_overall_pass "$test_dir/pass.txt"

  echo "Fail-closed self-test PASS."
  exit 0
fi

if [ "$ALLOW_DIRTY" -eq 0 ] && [ -n "$(git status --short)" ]; then
  echo "Working tree is dirty. Commit/stash or pass --allow-dirty."; git status --short; exit 1
fi
[ -d "$RAW_ROOT" ] || { echo "Missing raw data: $RAW_ROOT"; exit 1; }
[ -f "$CONFIG" ]   || { echo "Missing config: $CONFIG"; exit 1; }

step "Python version"; "$PY" --version
step "Byte-compile"; "$PY" -m compileall -q src scripts tests
step "Unit tests"; "$PY" -m pytest -q

if [ ! -d "$CONV_ROOT" ]; then
  echo "Converted Task 1 data missing. Convert with:"
  echo "  $PY scripts/converters/convert_icassp2025_indoor.py --raw-root $RAW_ROOT --task 1 --out-root $CONV_ROOT --overwrite"
  if [ "$CONVERT_IF_MISSING" -eq 1 ]; then
    step "Converting Task 1"
    "$PY" scripts/converters/convert_icassp2025_indoor.py --raw-root "$RAW_ROOT" --task 1 --out-root "$CONV_ROOT" --overwrite
  else echo "Pass --convert-if-missing to convert, or convert manually."; exit 1; fi
fi

# Canonical B1-B20 / B21-B25 split inside the converted root (always refreshed).
step "Refreshing canonical split"
"$PY" scripts/make_internal_split.py --config "$CONFIG"
echo "Canonical B1-B20 / B21-B25 split refreshed."

step "Readiness"; "$PY" scripts/verify_repo_ready.py --config "$CONFIG" --max-files 5
step "Leakage audit"
"$PY" scripts/analysis/audit_leakage.py --config "$CONFIG" --out-dir "$AUDIT_DIR" --max-samples 50 --max-feature-pixels 2000
AUDIT_REPORT="$AUDIT_DIR/leakage_audit.txt"
require_overall_pass "$AUDIT_REPORT"
cat "$AUDIT_REPORT"

echo; echo "Preflight PASS. Final seed11 training command:"
echo "  $PY scripts/train.py --config $CONFIG"
if [ "$RUN_TRAINING" -eq 1 ]; then step "Training seed11"; "$PY" scripts/train.py --config "$CONFIG";
else echo "(Pass --run-training to start. Run seed11 first; then seed22/seed33.)"; fi
