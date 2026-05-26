#!/bin/bash
cd /mnt/HC_Volume_105554660/gsm_symbolic_eval
set -a; . .env; set +a
UVR="uv run --with anthropic --with openai --with requests python3"
echo "[drive] waiting for generation..."
while ! grep -q "Saved to" logs/gen100.log 2>/dev/null; do sleep 10; done
echo "[drive] generation done -> auditing"
$UVR audit_noop_100.py > logs/audit100.log 2>&1
echo "[drive] audit done. launching noop evals (unaudited + filtered)"
for m in claude-opus-4-6 claude-haiku-4-5-20251001 gpt-4o; do
  s=$(echo $m | tr '/.-' '___')
  nohup $UVR run_one.py "$m" gsm_noop_100 1000          > logs/noop_$s.log  2>&1 &
done
# filtered needs the audit output; launch after a short beat
for m in claude-opus-4-6 claude-haiku-4-5-20251001 gpt-4o; do
  s=$(echo $m | tr '/.-' '___')
  nohup $UVR run_one.py "$m" gsm_noop_100_filtered 2000 > logs/filt_$s.log  2>&1 &
done
wait
echo "[drive] ALL_DONE"
