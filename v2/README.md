# Kuroko v2

The second version of Kuroko: a 27.7M-weight U-Net trained for 9.7 hours in one Kaggle session (2× T4).
The main [README](../README.md) shows its results, the architecture and *The New Kid*.

| Folder or file | What it is |
|---|---|
| `kuroko_v2_kaggle.ipynb` | The Kaggle notebook that trained v2 (data download, data prep, training, sample grids) |
| `prep.py`, `train.py` | The scripts inside the notebook: Manga109 → 128×128 crops, and the training |
| `build_notebook.py` | Rebuilds the notebook from `prep.py` and `train.py`, so the scripts stay the single source |
| `config_v2.json`, `weights.py` | Model settings, and a helper that loads the weights (local `results/run/`, else Hugging Face) |
| `manga_page/` | *The New Kid* (`manga.py` + `story.py`) and the automatic manga maker (`make_manga.py`) |
| `demo/` | A browser demo that draws panels on the visitor's GPU (ONNX Runtime Web) |

## Train on Kaggle

1. Get access to Manga109 on Hugging Face (`hal-utokyo/Manga109`, academic use only).
2. Upload `kuroko_v2_kaggle.ipynb` to Kaggle. Under **Add-ons → Secrets**, add your Hugging Face read
   token as `HF_TOKEN`. Choose **GPU T4 x2** and turn **Internet on**.
3. Do a test run first (`TEST_RUN = True`, about 25 minutes), then the full run (`TEST_RUN = False`).
   The notebook's first cell explains every step.

The data is downloaded inside Kaggle with your own token, so Manga109 is never re-uploaded.

## Run locally

```bash
pip install torch safetensors huggingface_hub pillow numpy opencv-python
cd manga_page
python manga.py          # rebuilds The New Kid from its 35 pictures (new_kid_pics.npz), no GPU needed
python make_manga.py     # makes a new manga automatically (needs a GPU and the v2 weights)
```

`make_manga.py` also uses two local models in [Ollama](https://ollama.com) (`qwen3:4b-instruct` and
`qwen2.5vl:3b`) to write the story. See `manga_page/README.md`.

For the demo, run `python demo/export_onnx.py` to make `demo/unet.onnx` (111 MB, not in git), then serve
the `demo/` folder.
