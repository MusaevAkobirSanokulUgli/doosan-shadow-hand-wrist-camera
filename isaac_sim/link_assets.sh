#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
assets="${ISAAC_ASSETS:-/opt/isaacsim_assets/Assets/Isaac/4.5}"
hand="Isaac/Robots/ShadowHand/shadow_hand.usd"
test -f "$assets/$hand" || { echo "ISAAC_ASSETS must point to your local 4.5 asset pack."; exit 1; }
if ! test -e NVIDIA_ASSETS && ! test -L NVIDIA_ASSETS; then
  ln -s "$(realpath "$assets")" NVIDIA_ASSETS
fi
test "$assets/$hand" -ef "NVIDIA_ASSETS/$hand" || { echo "Existing link points to a different asset pack."; exit 1; }
