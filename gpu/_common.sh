# Shared by the step scripts. Do not run this file directly.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
[ -f gpu/config.sh ] || { echo "ERROR: gpu/config.sh missing. Run: cp gpu/config.example.sh gpu/config.sh  then edit the paths in it."; exit 1; }
source gpu/config.sh
mkdir -p "$TBSHIFT_DATA" "$TBSHIFT_RUNS"
step() { echo; echo "=== $* ==="; }
