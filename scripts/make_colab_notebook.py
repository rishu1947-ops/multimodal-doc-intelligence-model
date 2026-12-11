"""Write train/derender_colab.ipynb and dist/colab_bundle.zip (code + real-chart eval set).

    python scripts/make_colab_notebook.py
Then in Colab: Runtime > Change runtime type > GPU, upload the notebook, run all;
upload colab_bundle.zip when the first cell asks (or put it in Drive at MyDrive/docintel/).
"""
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip().splitlines(keepends=True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip().splitlines(keepends=True)}


cells = [
    md("""
# Chart derenderer: LoRA fine-tune of Qwen3-VL on synthetic financial charts

Phase 3 of `research/architecture-report.md`, section 5.1: chart → JSON table.

1. Generate synthetic financial charts with exact ground-truth tables (`docintel/chartgen.py`).
2. Zero-shot baseline on held-out synthetic charts + **real charts from the GS 2025 Annual Report** (never trained on).
3. LoRA SFT on the language model (vision tower frozen).
4. Re-evaluate; results + adapter go to Google Drive (`MyDrive/docintel/`) so a disconnect doesn't lose them.

**Runtime:** GPU. A free T4 works (fp16, ~1 h for 6k charts); an L4/A100 is faster (bf16).
"""),
    code("""
#@title Config
MODEL = "Qwen/Qwen3-VL-2B-Instruct"   #@param ["Qwen/Qwen3-VL-2B-Instruct", "Qwen/Qwen3-VL-4B-Instruct", "Qwen/Qwen3-VL-8B-Instruct"]
N_TRAIN = 4000   #@param {type:"integer"}
N_VAL = 150      #@param {type:"integer"}
EPOCHS = 1       #@param {type:"integer"}
LR = 2e-4        #@param {type:"number"}
DTYPE = "auto"   #@param ["auto", "fp16", "bf16", "fp32"]
USE_DRIVE = False  #@param {type:"boolean"}
# USE_DRIVE=False: no auth popup; outputs stay in /content/out and get zipped + downloaded at the end.
# auto = bf16 on L4/A100, fp16 on T4. If a T4 run prints "loss keeps overflowing" or eval output is garbage, use fp32.
import os
NCPU = os.cpu_count()
RUN = MODEL.split("/")[-1].lower() + f"-n{N_TRAIN}-e{EPOCHS}"
print(RUN)
"""),
    code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
import os, zipfile, base64, io
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE = "/content/drive/MyDrive/docintel"
else:
    DRIVE = "/content/out"
os.makedirs(DRIVE, exist_ok=True)
# code + real-chart eval set, embedded so the notebook is self-contained
BUNDLE_B64 = "__BUNDLE_B64__"
os.makedirs("/content/docintel_proj", exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE_B64))).extractall("/content/docintel_proj")
%cd /content/docintel_proj
!ls
"""),
    code("""
!pip -q install -U "transformers>=4.57" "peft>=0.14" accelerate
import torch, transformers, peft
print(torch.__version__, transformers.__version__, peft.__version__)
"""),
    md("## 1 · Synthetic charts"),
    code("""
!python -m docintel.chartgen --out data/synth_charts --n {N_TRAIN} --n-val {N_VAL} --workers {NCPU}
"""),
    code("""
#@title Peek at a few training charts
import json, matplotlib.pyplot as plt
from PIL import Image
rows = [json.loads(l) for l in open("data/synth_charts/train.jsonl")][:6]
fig, axs = plt.subplots(2, 3, figsize=(18, 9))
for ax, r in zip(axs.flat, rows):
    ax.imshow(Image.open("data/synth_charts/" + r["image"])); ax.axis("off"); ax.set_title(r["type"])
plt.show()
print(rows[0]["target_text"])
"""),
    md("## 2 · Zero-shot baseline"),
    code("""
!python -m docintel.train_derender eval --model {MODEL} \\
    --data data/synth_charts/val.jsonl data/charts_real/real.jsonl --out {DRIVE}/results/{RUN}/base --dtype {DTYPE}
"""),
    md("## 3 · LoRA fine-tune\nCheckpoints every 200 optimizer steps go to Drive. If the session dies, the last one survives."),
    code("""
!python -m docintel.train_derender train --model {MODEL} --train data/synth_charts/train.jsonl \\
    --out {DRIVE}/checkpoints/{RUN} --epochs {EPOCHS} --lr {LR} --grad-accum 8 --save-every 100 --dtype {DTYPE}
"""),
    md("## 4 · Evaluate the fine-tuned adapter"),
    code("""
!python -m docintel.train_derender eval --model {MODEL} --adapter {DRIVE}/checkpoints/{RUN} \\
    --data data/synth_charts/val.jsonl data/charts_real/real.jsonl --out {DRIVE}/results/{RUN}/lora --dtype {DTYPE}
"""),
    code("""
#@title Before / after
import json, pandas as pd
R = f"{DRIVE}/results/{RUN}"
rows = []
for split in ["val", "real"]:
    for cond in ["base", "lora"]:
        s = json.load(open(f"{R}/{cond}/{split}_summary.json"))
        for k, v in s.items():
            rows.append({"split": split, "slice": k, "cond": cond, "cell_f1": v["cell_f1"],
                         "json_valid": v["json_valid"], "perfect": v["perfect_charts"]})
df = pd.DataFrame(rows).pivot_table(index=["split", "slice"], columns="cond", values=["cell_f1", "perfect", "json_valid"])
display(df.round(3))
df.round(4).to_csv(f"{R}/before_after.csv")
"""),
    code("""
#@title Real GS charts: raw outputs after fine-tuning
for r in map(json.loads, open(f"{R}/lora/real_predictions.jsonl")):
    print(f"== {r['id']}  F1={r['f1']}  ({r['correct']}/{r['n_gold']} cells)\\nPRED {r['raw']}\\nGOLD {r['gold']}\\n")
"""),
    code("""
#@title Zip results + adapter and download
import shutil
shutil.make_archive("/content/derender_outputs", "zip", DRIVE)
from google.colab import files
files.download("/content/derender_outputs.zip")
"""),
    md("""
## Next
- Download `MyDrive/docintel/results/<RUN>` (small) and bring it back to the repo under `results/derender/`.
- If synthetic F1 is high but real F1 lags: widen the house styles in `chartgen.py` (the gap shows exactly which styles).
- Bigger backbone: set `MODEL` to the 4B (T4 fits it in fp16 with LoRA; L4/A100 recommended).
"""),
]

(ROOT / "dist").mkdir(exist_ok=True)
with zipfile.ZipFile(ROOT / "dist/colab_bundle.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted((ROOT / "docintel").glob("*.py")):
        z.write(p, p.relative_to(ROOT).as_posix())
    z.write(ROOT / "scripts/run_colab.sh", "scripts/run_colab.sh")
    for p in [ROOT / "data/charts_real/real.jsonl", *sorted((ROOT / "data/charts_real/images").glob("*.png"))]:
        z.write(p, p.relative_to(ROOT).as_posix())
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                    "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 0}
(ROOT / "train").mkdir(exist_ok=True)
import base64
b64 = base64.b64encode((ROOT / "dist/colab_bundle.zip").read_bytes()).decode()
(ROOT / "train/derender_colab.ipynb").write_text(json.dumps(nb, indent=1).replace("__BUNDLE_B64__", b64), encoding="utf-8")

print("wrote train/derender_colab.ipynb (bundle embedded) and dist/colab_bundle.zip")
