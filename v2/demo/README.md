---
title: Kuroko v2
emoji: 🖋️
colorFrom: gray
colorTo: gray
sdk: static
app_file: index.html
pinned: false
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# Kuroko v2: manga panels from noise

A small diffusion model (27.7M weights, U-Net, v-prediction) trained from scratch on Manga109.
It draws 128×128 black-and-white manga-style panels. The model runs in the visitor's browser with
ONNX Runtime Web: on the GPU through WebGPU when available, otherwise on the CPU.

- Training: 32,000 steps, about 10 hours on 2× Tesla T4 (Kaggle), EMA weights, min-SNR weighting.
- Sampler: DDIM, eta 0, 15–50 steps.
- Data: Manga109 (Aizawa Yamasaki Matsui Lab, University of Tokyo), used under its academic-use terms.
  No Manga109 images are included in this Space; every picture is generated.
