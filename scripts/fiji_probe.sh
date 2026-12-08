#!/usr/bin/env bash
# Try the ways of starting a Fiji macro from the command line and show which ones work.
# Usage: scripts/fiji_probe.sh /path/to/fiji-launcher
set -u
exe="$1"
probe="$(cd "$(dirname "$0")/.." && pwd)/tests/golden/fiji_probe/probe.ijm"
for mode in "--headless --console -batch" "--headless --console -macro" "-batch" "--console -batch"; do
  out=$(mktemp -d)/
  echo "=== $exe $mode probe.ijm $out"
  # shellcheck disable=SC2086
  timeout 180 "$exe" $mode "$probe" "$out" 2>&1 | grep -E "PROBE|Exception|ERROR|rror:" | grep -v update-desktop | head -20
  if [ -f "${out}probe.csv" ]; then echo "RESULT: $mode -> works"; else echo "RESULT: $mode -> no output"; fi
done
