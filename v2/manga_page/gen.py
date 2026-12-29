"""Generate many pictures on the laptop GPU and save numbered contact sheets to pick from."""
import sys, json, time, torch, numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, "..")
from train import ddim, cosine_alpha_bars
from weights import load_unet
N, B, STEPS = int(sys.argv[1]), 32, 50
SEED0 = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
TAG = sys.argv[3] if len(sys.argv) > 3 else ""
net = load_unet("cuda")
ab = cosine_alpha_bars().cuda()
out = []
t0 = time.time()
for b in range(N // B):
    x = ddim(net, B, 128, ab, steps=STEPS, eta=0.0, seed=SEED0 + b, device="cuda")
    out.append(((x.float().cpu()[:, 0] + 1) * 127.5).round().clamp(0, 255).byte().numpy())
    print(f"batch {b+1}/{N//B}  {time.time()-t0:.0f}s", flush=True)
a = np.concatenate(out); np.save(f"pics{TAG}.npy", a)
f = ImageFont.truetype("arialbd.ttf", 14)
for s in range(0, len(a), 64):            # 8x8 sheets with numbers
    sheet = Image.new("RGB", (8 * 134, 8 * 134), "white"); d = ImageDraw.Draw(sheet)
    for k in range(64):
        if s + k >= len(a): break
        r, c = divmod(k, 8)
        sheet.paste(Image.fromarray(a[s + k]).convert("RGB"), (c * 134 + 3, r * 134 + 3))
        d.rectangle((c * 134 + 3, r * 134 + 3, c * 134 + 33, r * 134 + 20), fill="yellow")
        d.text((c * 134 + 5, r * 134 + 4), f"{TAG}{s + k}", fill="black", font=f)
    sheet.save(f"sheet{TAG}_{s//64}.png")
print("done", a.shape)
