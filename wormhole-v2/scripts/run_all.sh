#!/usr/bin/env bash
# Runs every stage in order. Each stage skips work it has already done (caches keyed by SHA-256),
# so a crash or a restart resumes where it stopped.
#
# Usage (from the repository root, with the venv described in README.md active):
#   PY=python3 bash wormhole-v2/scripts/run_all.sh
set -euo pipefail
PY="${PY:-python3}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for stage in 00_env_and_models 01_stimuli 02_conditions_and_tint 03_extract_features 04_checks test_numerics 05_fit 06_report verify_verdicts; do
  echo "== ${stage}"
  "${PY}" "${HERE}/${stage}.py"
done
