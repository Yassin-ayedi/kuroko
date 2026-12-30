# Kuroko: Manga Panels from Noise

A Denoising Diffusion Probabilistic Model written from scratch in PyTorch and trained on
[Manga109](http://www.manga109.org/en/), explained step by step in six Jupyter notebooks.

*The name: kuroko (黒子) are the stagehands of Japanese theater who dress all in black. They work on stage in plain sight, and the audience pretends not to see them.*

- **Weights:** https://huggingface.co/yAissin/kuroko

## Example: *The New Kid*, a short manga drawn by Kuroko

<table>
  <tr>
    <td><img src="assets/the_new_kid/page_00.png" alt="The New Kid, cover" width="400"></td>
    <td><img src="assets/the_new_kid/page_01.png" alt="The New Kid, page 1" width="400"></td>
  </tr>
</table>

A cover and 5 pages. **[Read the whole manga (PDF)](assets/the_new_kid/the_new_kid.pdf)**

Kuroko v2 drew 832 pictures, and the 35 clearest ones were picked by hand and put in order.
The story, dialogue and lettering were added by hand. Each drawing comes from the model unchanged,
apart from cropping, enlarging and a little sharpening. Kuroko v2 is a larger 27.7M-weight version,
trained in one Kaggle session; its notebook, code and the manga tools are in [`v2/`](v2/).

<details>
<summary>All pages</summary>

![page 2](assets/the_new_kid/page_02.png)
![page 3](assets/the_new_kid/page_03.png)
![page 4](assets/the_new_kid/page_04.png)
![page 5](assets/the_new_kid/page_05.png)

</details>

The model can't draw the same character twice, so "Kenji" and "Aiko" look different from panel to
panel; the story and the lettering hold the pages together.

## The Kuroko library: read and make mangas with one button

![The Kuroko library: a shelf of mangas drawn by Kuroko](assets/library/library_shelf.png)

A small app that runs on your own computer. It shows every manga on a shelf, opens them in a page
reader, and makes a new manga when you press the red 描 ("draw") stamp. The shelf already holds
*The New Kid* and three mangas that were made automatically (*Club of Two*, *Brother's Crush*,
*The Wrong Star*), so you can read them right after cloning.

<table>
  <tr>
    <td><img src="assets/library/library_request.png" alt="The request slip: pages, kind of story, how it's written, pictures to draw" width="300"></td>
    <td><img src="assets/library/library_progress.png" alt="Drawing a manga: the kanji comes out of noise as the steps finish" width="300"></td>
    <td><img src="assets/library/library_reader.png" alt="The page reader" width="300"></td>
  </tr>
  <tr>
    <td>Choose the pages and the kind of story</td>
    <td>Follow the 4 steps while 描 comes out of the noise</td>
    <td>Read it, or download the PDF</td>
  </tr>
</table>

```
cd v2/manga_page
python library/server.py
```

Then open http://127.0.0.1:8770 (on Windows you can double-click `library/Open Kuroko library.bat` instead).
Reading needs only Python. Making a new manga needs PyTorch and a GPU (about 15 minutes on an RTX 3050).
For a written story it also needs [Ollama](https://ollama.com) with `qwen2.5vl:3b` and `qwen3:4b-instruct`;
without Ollama, a built-in story is used. Details: [`v2/manga_page/README.md`](v2/manga_page/README.md).

## How it works

![How Kuroko draws: diffusion](assets/v2/diffusion.png)

Diffusion works in two directions with one network. **Training:** take a manga picture, add a random
amount of noise, and teach the U-Net to predict how to remove it, at every noise level from almost clean
to pure static. **Drawing:** start from pure noise and apply the U-Net 50 times; each step removes a
little noise, until a new panel appears. The U-Net itself is shown below under Step 2.

## Results: how it improved

### Step 1: the notebook model (v1)

A 9.4M-weight U-Net that predicts noise, built in the six notebooks.

64×64 samples (epoch 3, laptop RTX 3050):

![64px samples](assets/samples_64.png)

128×128 samples (epoch 2, Google Colab):

![128px samples](assets/samples_128.png)

From noise to a panel:

![denoising trajectory](assets/denoising_trajectory.png)

v1 picks up the manga look (ink blacks, line work, speech bubbles), but it draws mostly texture and
scribbles: no readable characters, and fake "text" in the bubbles. It was trained for only a few epochs.

### Step 2: what changed for v2, and why

| Problem in v1 | Change in v2 |
|---|---|
| Fake text in every bubble | Text inside speech bubbles whited out in the training data, so the model learns empty bubbles |
| Few characters, many empty panels | Crops kept only when face or body boxes cover at least 25% of them (115,350 crops) |
| Panels squashed into squares | Panel shape kept: resized by the short side, then 1–3 square crops |
| Too small to draw faces | Wider U-Net: 4 levels, up to 256 channels, 27.7M weights |
| No long-range structure | Self-attention at 32×32 and 16×16, not only at the bottleneck |
| Slow to learn shapes | v-prediction with min-SNR-5 loss weighting |
| Noisy final weights | EMA of the weights, mixed precision, 2 GPUs, 9.7 h in one Kaggle session |

![Kuroko v2 architecture](assets/v2/architecture.png)

### Step 3: v2 during training

The same 16 random seeds at four moments of the Kaggle run. Faces and figures appear in the first
2–3 hours; the later hours mostly sharpen lines and textures (held-out loss 0.182 → 0.163).

![v2 training progress](assets/v2/training_progress.png)

### Step 4: v2 final samples

![v2 128px samples](assets/v2/samples_128.png)

About a third of v2 samples show a clear face or figure, with screentone shading, speech lines and
empty bubbles. Many are still half scenes, and faces can have odd eyes or mouths up close.

## Notebooks (run in order)

| Notebook | What you build |
|---|---|
| `Phase1_Math_and_Theory` | Gaussian noise, forward process, noise schedule, Markov property, quiz |
| `Phase2_Dataset` | Manga109 XML parsing, panel extraction, `Dataset` and `DataLoader` |
| `Phase3_Forward_Process` | Cosine schedule, vectorised `q_sample`, tests |
| `Phase4_UNet` | Time embedding, ResBlock, attention, U-Net |
| `Phase5_Training` | Training loop, AdamW, cosine LR, gradient clipping, checkpoints |
| `Phase5_Training_Colab_128px` | The Google Colab version of Phase 5 used for the 128px run |
| `Phase6_Sampling` | DDPM sampler, denoising trajectory, real vs generated |
| `v2/kuroko_v2_kaggle.ipynb` | Kuroko v2: the Kaggle notebook (data prep and training in one session), see [`v2/`](v2/) |

Outputs showing real Manga109 panels were removed, because the dataset may not be redistributed.

## Model (v1, the notebooks)

| | |
|---|---|
| Network | U-Net, 3 down / 3 up blocks (64, 128, 256 channels), self-attention at the bottleneck |
| Parameters | 9,366,657 |
| Input / output | 1-channel image + timestep → predicted noise |
| Diffusion | T = 1000, cosine schedule (s = 0.008) |
| Loss / optimizer | MSE on noise / AdamW, lr 2e-4, cosine decay, gradient clip 1.0 |

| Run | Resolution | Batch | Epochs saved | Average loss | Hardware |
|---|---|---|---|---|---|
| x64 | 64×64 | 128 | 1, 2, 3 | 0.156, 0.130, 0.126 | RTX 3050 6 GB laptop |
| x128 | 128×128 | 64 | 2 (of 20 planned) | 0.100 | Google Colab |

Losses at different resolutions are not directly comparable.

## Setup

```bash
git clone https://github.com/Yassin-ayedi/kuroko.git
cd kuroko
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For a GPU, install the CUDA build of PyTorch first (see https://pytorch.org/get-started/locally/).

## Generate panels (no dataset needed)

```bash
python sample.py                       # 4 panels, 128px, 50 DDIM steps
python sample.py --steps 1000 -n 16    # full DDPM, much slower
python sample.py --size 64             # the 64px model
```

The weights are downloaded from Hugging Face on first run. From Python:

```python
from huggingface_hub import hf_hub_download
from model import load_model, sample

model = load_model(hf_hub_download("yAissin/kuroko", "model.safetensors"))
images = sample(model, n=4, image_size=128, steps=50, seed=42)   # [4, 1, 128, 128] in [0, 1]
```

## Train again

1. Request Manga109 at http://www.manga109.org/en/ (academic use only) and unpack it here:
   ```
   Manga109/
     images/<BookName>/000.jpg ...
     annotations/<BookName>.xml
   ```
2. Run the notebooks in order.
3. `Phase5_Training` is the local 64px run. For 128px on Google Colab, use `Phase5_Training_Colab_128px`
   and adjust its Google Drive paths to yours.
4. To run `Phase6_Sampling` with the trained checkpoint:
   ```bash
   hf download yAissin/kuroko --include "checkpointsx128/*" --local-dir .
   ```

To resume training, load `model_state`, `optim_state` and `sched_state` as shown in section 5.5.

## Known limitations

- Only a minimum panel side filter is applied during training. `is_good_panel` in Phase 5 is defined but not used.
- No FID or other quantitative evaluation yet.
- v2 added longer training and EMA weights. Next ideas: tell the model which book each crop comes from (one style per picture), a bigger model, and a 256px upscaler.

## Data and citation

Trained on Manga109. Its terms allow academic, non-commercial use only.

- Aizawa et al., *Building a Manga Dataset "Manga109" with Annotations for Multimedia Applications*, IEEE MultiMedia 27(2), 2020
- Matsui et al., *Sketch-based Manga Retrieval using Manga109 Dataset*, Multimedia Tools and Applications 76(20), 2017
- Ho et al., *Denoising Diffusion Probabilistic Models*, 2020 (https://arxiv.org/abs/2006.11239)
- Nichol & Dhariwal, *Improved Denoising Diffusion Probabilistic Models*, 2021 (https://arxiv.org/abs/2102.09672)
