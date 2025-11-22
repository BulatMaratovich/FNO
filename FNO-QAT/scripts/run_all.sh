#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

python -m quant_experiments.train --config "${PROJECT_ROOT}/configs/fno_baseline.yaml"
python -m quant_experiments.train --config "${PROJECT_ROOT}/configs/quant_lsq.yaml"
