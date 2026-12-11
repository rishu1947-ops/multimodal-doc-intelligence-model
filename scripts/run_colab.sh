#!/usr/bin/env bash
# Whole derender pipeline on a Colab runtime, no Drive needed. Run in the background:
#   cd /content/docintel_proj && nohup bash scripts/run_colab.sh > /content/run.log 2>&1 &
# Progress: tail /content/run.log. Outputs: /content/out (zipped to /content/derender_outputs.zip).
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen3-VL-2B-Instruct}
N_TRAIN=${N_TRAIN:-4000}
N_VAL=${N_VAL:-150}
DTYPE=${DTYPE:-auto}
OUT=/content/out
RUN=$(basename "$MODEL" | tr 'A-Z' 'a-z')-n${N_TRAIN}
mkdir -p "$OUT"
stage() { echo; echo "=== STAGE $1 $(date +%H:%M:%S)"; }

stage install
pip -q install -U "transformers>=4.57" "peft>=0.14" accelerate
python -c "import torch,transformers,peft;print(torch.__version__,transformers.__version__,peft.__version__,torch.cuda.get_device_name())"

stage data
[ -f data/synth_charts/val.jsonl ] && [ "$(wc -l < data/synth_charts/train.jsonl)" -ge "$N_TRAIN" ] && echo "data exists, skipping" || \
python -m docintel.chartgen --out data/synth_charts --n "$N_TRAIN" --n-val "$N_VAL" --workers "$(nproc)"

stage base_eval
python -m docintel.train_derender eval --model "$MODEL" --dtype "$DTYPE" \
  --data data/synth_charts/val.jsonl data/charts_real/real.jsonl --out "$OUT/results/$RUN/base"

stage train
python -m docintel.train_derender train --model "$MODEL" --dtype "$DTYPE" --train data/synth_charts/train.jsonl \
  --out "$OUT/checkpoints/$RUN" --epochs 1 --lr 2e-4 --grad-accum 8 --save-every 100 --log-every 10

stage lora_eval
python -m docintel.train_derender eval --model "$MODEL" --dtype "$DTYPE" --adapter "$OUT/checkpoints/$RUN" \
  --data data/synth_charts/val.jsonl data/charts_real/real.jsonl --out "$OUT/results/$RUN/lora"

stage package
rm -rf "$OUT/checkpoints/$RUN"/step-*
cd /content && zip -qr derender_outputs.zip out
ls -la /content/derender_outputs.zip
stage DONE
