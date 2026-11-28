#!/bin/bash
# Gera o dataset tiny pelo endpoint Serverless (vLLM) do RunPod, em segundo plano.
# Roda desacoplado do terminal/VS Code (setsid + nohup): fechar o editor não para a geração.
#
#   ./runpod_sls.sh start [HORAS] [CONCORRENCIA]   # padrão: 2h, 32 requisições simultâneas
#   ./runpod_sls.sh status                          # progresso, workers e última linha do log
#   ./runpod_sls.sh log                             # acompanha o log ao vivo (Ctrl+C só sai do log)
#   ./runpod_sls.sh stop                            # para (o que já foi gerado fica salvo)
#
# Rodar "start" de novo continua de onde parou (até o alvo de 3GB). HORAS=0 = sem limite.

DIR="$(cd "$(dirname "$0")" && pwd)"
LAB="$(dirname "$DIR")"
ENDPOINT="${RUNPOD_ENDPOINT:?defina RUNPOD_ENDPOINT}"
MODEL="RedHatAI/gemma-3-12b-it-quantized.w4a16"
OUT="$LAB/dataset_lab/data/tiny_runpod_sls"
LOG="$OUT/geracao.log"
PIDF="$OUT/geracao.pid"
mkdir -p "$OUT"

# chave: variável de ambiente RUNPOD_API_KEY
export RUNPOD_API_KEY

running() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }

case "$1" in
  start)
    if running; then echo "Já está rodando (PID $(cat "$PIDF")). Use: $0 status"; exit 1; fi
    [ -z "$RUNPOD_API_KEY" ] && { echo "Defina RUNPOD_API_KEY"; exit 1; }
    HORAS="${2:-2}"; CONC="${3:-32}"
    cd "$DIR"
    setsid nohup python3 gen_tiny.py --backend vllm \
      --base-url "https://api.runpod.ai/v2/$ENDPOINT/openai" --api-key-env RUNPOD_API_KEY \
      --model "$MODEL" --out "$OUT" --concurrency "$CONC" --max-hours "$HORAS" \
      --report-every 60 >> "$LOG" 2>&1 < /dev/null &
    echo $! > "$PIDF"
    echo "Iniciado (PID $!, ${HORAS}h, concorrência $CONC). Saída: $OUT"
    ;;
  stop)
    if running; then kill -TERM "$(cat "$PIDF")"; echo "Sinal de parada enviado. Os dados gravados estão salvos."
    else echo "Não está rodando."; fi
    ;;
  status)
    running && echo "RODANDO (PID $(cat "$PIDF"))" || echo "PARADO"
    grep -E '^\[[0-9]{2}:' "$LOG" 2>/dev/null | tail -n 1 | cut -c1-400
    grep -E '^\[(erro|AVISO)' "$LOG" 2>/dev/null | tail -n 3
    python3 -c "
import os,httpx
r=httpx.get('https://api.runpod.ai/v2/$ENDPOINT/health',headers={'Authorization':'Bearer '+os.environ['RUNPOD_API_KEY']},timeout=30).json()
print('workers:', r.get('workers'), '| jobs:', r.get('jobs'))" 2>/dev/null
    du -sh "$OUT" 2>/dev/null
    ;;
  log)
    tail -f "$LOG"
    ;;
  *)
    sed -n '2,10p' "$0"
    ;;
esac
