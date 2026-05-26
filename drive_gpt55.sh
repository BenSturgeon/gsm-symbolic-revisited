#!/bin/bash
cd /mnt/HC_Volume_105554660/gsm_symbolic_eval
set -a; . .env; set +a
UVR="uv run --with anthropic --with openai --with requests python3"
echo "[drive] waiting for gpt55 audit..."
while ! grep -q "^DONE" logs/audit_gpt55.log 2>/dev/null; do sleep 10; done
echo "[drive] audit done -> evals on gpt55-filtered"
for m in claude-opus-4-6 claude-haiku-4-5-20251001 gpt-4o; do
  s=$(echo $m | tr '/.-' '___')
  nohup $UVR run_one.py "$m" gsm_noop_100_filtered_gpt55 2000 > logs/filt55_$s.log 2>&1 &
done
wait
echo "[drive] GPT55_ALL_DONE"
