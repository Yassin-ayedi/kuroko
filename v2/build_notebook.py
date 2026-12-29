"""Builds kuroko_v2_kaggle.ipynb from prep.py and train.py, so the scripts stay the single source.
Run: python -P build_notebook.py"""
import json
from pathlib import Path

here = Path(__file__).parent


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


cells = [
    md("""
# Kuroko v2: manga panels from noise, one Kaggle session

A DDPM from scratch (27.7M weights) on 128×128 manga crops from Manga109.
The data is downloaded from the gated Hugging Face repo `hal-utokyo/Manga109` with your own token,
so Manga109 is never re-uploaded anywhere.

Before saving a version:
1. **Add-ons → Secrets**: add a secret named `HF_TOKEN` and tick it for this notebook. Use a classic
   **Read** token of the Hugging Face account that has Manga109 access (a fine-grained token can fail on gated repos).
2. **Session options**: Accelerator **GPU T4 x2**, **Internet on**.
3. **Test first**: keep `TEST_RUN = True` and choose **Save Version → Save & Run All (Commit)**. It takes about
   25 minutes. Check the log: exit code 0, 2 GPUs, the loss goes down, `run/samples_000.png` exists, and the
   `pictures/s` number (that is the real speed).
4. **Full run**: set `TEST_RUN = False` and save a new version the same way. Data prep takes about 10 minutes,
   then it trains for `HOURS`, saving a checkpoint and a sample grid every 30 minutes.
5. Results are in the version's **Output** tab, folder `run/`: `samples_*.png`, `final_*.png`, `denoise.gif`,
   `model_v2.safetensors`, `ckpt.pt`, `log.txt`.

To continue later: add this version's output as an input of a new version; the script finds its `ckpt.pt`.
"""),
    code("""
HOURS = 10           # training time (Kaggle stops a version at 12 h; prep + final pictures need about 20 min)
TOTAL_HOURS = 0      # 0: the learning rate goes down over this session. Set e.g. 20 when planning 2 sessions.
BATCH = 64           # pictures per GPU per step; halved automatically if the GPU runs out of memory
EVAL_MIN = 30        # minutes between sample grids and checkpoints
TEST_RUN = True      # True: train 10 minutes only, to check everything works. Set False for the real run.
"""),
    code("%%writefile prep.py\n" + (here / "prep.py").read_text(encoding="utf-8")),
    code("%%writefile train.py\n" + (here / "train.py").read_text(encoding="utf-8")),
    code("""
import torch
n_gpu = torch.cuda.device_count()
print("GPUs:", n_gpu, [torch.cuda.get_device_name(i) for i in range(n_gpu)])
assert n_gpu > 0, "No GPU: set Accelerator to GPU T4 x2 in Session options, then save again."
"""),
    md("## Data\nDownload Manga109 (4.1 GB) and cut it into 128×128 crops with characters, text removed."),
    code("""
import os, subprocess, sys
from kaggle_secrets import UserSecretsClient
from huggingface_hub import hf_hub_download
token = UserSecretsClient().get_secret("HF_TOKEN")
zip_path = hf_hub_download("hal-utokyo/Manga109", "Manga109_released_2026_05_21.zip", repo_type="dataset",
                           token=token, local_dir="/tmp/manga")
del token
print("downloaded", zip_path, round(os.path.getsize(zip_path) / 1e9, 2), "GB")
subprocess.run([sys.executable, "prep.py", "--src", zip_path, "--out", "/tmp/data128"], check=True)
os.remove(zip_path)
"""),
    md("## Train\nOne process per GPU. The log prints every 500 steps; sample grids every 30 minutes."),
    code("""
import subprocess, sys
hours = 10 / 60 if TEST_RUN else HOURS
batch = BATCH
while True:
    args = ["train.py", "--data", "/tmp/data128", "--out", "/kaggle/working/run", "--hours", str(hours),
            "--total_hours", str(TOTAL_HOURS), "--batch", str(batch), "--eval_min", str(5 if TEST_RUN else EVAL_MIN)]
    cmd = ([sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={n_gpu}"] if n_gpu > 1 else [sys.executable]) + args
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    oom = False
    for line in p.stdout:
        oom |= "out of memory" in line.lower()
        if "warn" not in line.lower():
            print(line, end="", flush=True)
    code_ = p.wait()
    print("exit code", code_)
    if code_ != 0 and oom and batch > 8:
        batch //= 2
        print("GPU out of memory: trying again with batch", batch)
        continue
    break
"""),
    md("## Results"),
    code("""
import glob, os
from IPython.display import Image, display
run = "/kaggle/working/run"
print(open(os.path.join(run, "log.txt")).read()[-3000:])
samples = sorted(glob.glob(os.path.join(run, "samples_*.png")))
for f in samples[:1] + samples[-1:] + sorted(glob.glob(os.path.join(run, "final_*.png"))):
    print(f); display(Image(filename=f))
if os.path.exists(os.path.join(run, "denoise.gif")):
    display(Image(filename=os.path.join(run, "denoise.gif")))
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(here / "kuroko_v2_kaggle.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("written", here / "kuroko_v2_kaggle.ipynb")
