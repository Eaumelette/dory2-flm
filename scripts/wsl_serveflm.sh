#!/usr/bin/env bash
ROOT="${DORY2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
set +u
export FLM_CONFIG_PATH=/root/flmapp/src/model_list.json
export FLM_MODEL_PATH=/root/flmapp
export FLM_XCLBIN_PATH=/root/flmapp/src/xclbins
ln -sfn ${ROOT}/out/dory2-bf16 /root/flmapp/models/Dory2.0-4B-NPU2
F=/root/flmapp/build/flm
PORT=52625
pkill -f 'flm serve' 2>/dev/null || true
sleep 1
nohup $F serve dory2:4b > /tmp/flm_serve.log 2>&1 &
echo "server pid=$!"
for i in $(seq 1 120); do
  if curl -s -o /dev/null "http://127.0.0.1:$PORT/v1/models"; then echo "up after ${i}s"; break; fi
  sleep 1
done
echo "== /v1/models"
curl -s "http://127.0.0.1:$PORT/v1/models" | head -c 400; echo
cat > /tmp/req_flm.json <<'EOF'
{"model":"dory2:4b","messages":[{"role":"user","content":"The capital of France is"}],"max_tokens":12,"temperature":0}
EOF
echo "== /v1/chat/completions"
timeout 240 curl -s -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" --data-binary @/tmp/req_flm.json | head -c 1200; echo
echo "== server log tail"
tail -12 /tmp/flm_serve.log
