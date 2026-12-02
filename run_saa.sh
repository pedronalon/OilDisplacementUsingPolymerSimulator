#!/usr/bin/env bash
set -euo pipefail

SEED=${1:-27}
N_SAMPLES=${2:-50}

LOG_DIR="outputs/logs"
mkdir -p "$LOG_DIR"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="${LOG_DIR}/saa_N${N_SAMPLES}_seed${SEED}_${TIMESTAMP}.log"

echo "Iniciando SAA | Seed: ${SEED} | Amostras: ${N_SAMPLES}"
echo "Log será salvo em: ${LOG_FILE}"

python -u optimization_saa.py "$SEED" "$N_SAMPLES" 2>&1 | tee "$LOG_FILE"