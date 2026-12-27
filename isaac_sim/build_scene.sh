#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec bash RUN_DEMO.sh --case 1 --record
