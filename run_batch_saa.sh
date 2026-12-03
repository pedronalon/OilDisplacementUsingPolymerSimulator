#!/usr/bin/env bash
set -uo pipefail

# Defina aqui os valores de N e as seeds que deseja testar
# N_LIST=(10 20 30 50 100 200 300 500)
# SEED_LIST=(123 27 42 456)

N_LIST=(20)
SEED_LIST=(27)

LOG_DIR="outputs/logs"
mkdir -p "$LOG_DIR"

BATCH_TIME=$(date +"%Y%m%d_%H%M%S")
SUMMARY_CSV="${LOG_DIR}/resumo_batch_${BATCH_TIME}.csv"

# Cabeçalho da tabela consolidada
echo "N_samples,seed,t_inj_otimo,E_F_otimo,tempo_s,status,log_file" > "$SUMMARY_CSV"

echo "============================================================"
echo "Iniciando bateria SAA | Resumo em: ${SUMMARY_CSV}"
echo "N_LIST    : ${N_LIST[*]}"
echo "SEED_LIST : ${SEED_LIST[*]}"
echo "============================================================"

for N in "${N_LIST[@]}"; do
    for SEED in "${SEED_LIST[@]}"; do
        TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
        LOG_FILE="${LOG_DIR}/saa_N${N}_seed${SEED}_${TIMESTAMP}.log"

        echo ""
        echo ">>> Rodando: N=${N} | Seed=${SEED}"

        # Executa o Python salvando stdout e stderr no log e mostrando no terminal
        python -u optimization_saa.py "$SEED" "$N" 2>&1 | tee "$LOG_FILE"
        EXIT_CODE=${PIPESTATUS[0]}

        if [ "$EXIT_CODE" -eq 0 ]; then
            # Extrai os valores do bloco SUMMARY do log
            T_OPT=$(grep "t_inj ótimo (SAA)" "$LOG_FILE" | awk -F':' '{print $2}' | xargs)
            EF_OPT=$(grep "E\[F\] ótimo (RP)" "$LOG_FILE" | awk -F':' '{print $2}' | xargs)
            TEMPO=$(grep "Tempo de execução" "$LOG_FILE" | awk -F':' '{print $2}' | awk '{print $1}')
            STATUS="OK"
        else
            T_OPT="NA"
            EF_OPT="NA"
            TEMPO="NA"
            STATUS="ERRO_${EXIT_CODE}"
            echo "!!! Falha em N=${N}, Seed=${SEED} (código ${EXIT_CODE}). Continuando bateria..."
        fi

        echo "${N},${SEED},${T_OPT},${EF_OPT},${TEMPO},${STATUS},${LOG_FILE}" >> "$SUMMARY_CSV"
    done
done

echo ""
echo "============================================================"
echo "Bateria finalizada! Tabela consolidada:"
echo "============================================================"
column -t -s',' "$SUMMARY_CSV"