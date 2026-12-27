#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export ISAAC_SIM_ROOT="${ISAAC_SIM_ROOT:-/opt/isaac-sim-standalone-4.5.0-linux-x86_64}"
export ISAAC_ASSETS="${ISAAC_ASSETS:-/opt/isaacsim_assets/Assets/Isaac/4.5}"
export PYTHONUNBUFFERED=1
test -x "$ISAAC_SIM_ROOT/python.sh" || { echo 'Set ISAAC_SIM_ROOT to your Isaac Sim 4.5 standalone folder.'; exit 1; }
for asset in ShadowHand/shadow_hand.usd; do
  test -f "$ISAAC_ASSETS/Isaac/Robots/$asset" || { echo "Missing $asset. Check ISAAC_ASSETS."; exit 1; }
done
command -v ffmpeg >/dev/null
bash isaac_sim/link_assets.sh
exec "$ISAAC_SIM_ROOT/python.sh" code/demo.py "$@"
