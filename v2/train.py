"""Kuroko v2: DDPM for 128x128 manga crops, made to train in one Kaggle T4 x2 session.

Changes from v1 (all aimed at clearer pictures):
  * data: shape-kept crops with characters, speech-bubble text removed (prep.py), left-right flips
  * model: wider U-Net (4 levels, 64-128-256-256 channels), attention at 32x32 and 16x16,
    scale-shift time conditioning, zero-initialised output layers
  * loss: v-prediction with min-SNR-5 weighting (learns shapes faster than plain noise MSE)
  * training: mixed precision, EMA of the weights, 2 GPUs, learning rate by time budget
  * sampling: DDIM from the EMA weights (eta 0 = no added noise, 1 = like v1)

    python train.py --data data128 --hours 10                         one GPU
    torchrun --nproc_per_node=2 train.py --data data128 --hours 10    two GPUs
    python train.py --data data128 --tiny --minutes 2 --device cpu    quick test

Every --eval_min minutes (and at the end) it writes to --out:
    ckpt.pt                   model, EMA model, optimiser, time trained (to continue later)
    samples_XXX.png           32 pictures from the same random seeds, so steps can be compared
    log.txt                   losses and speed
At the end also: model_v2.safetensors (EMA weights), final_*.png grids, denoise.gif.
A run continues from ckpt.pt in --out or under --resume_dir (for example a Kaggle input).
"""
import argparse, glob, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


# ------------------------------------------------------------------ diffusion
def cosine_alpha_bars(T=1000, s=0.008):
    t = torch.arange(T, dtype=torch.float64)
    f = torch.cos(((t / T + s) / (1 + s)) * math.pi / 2) ** 2
    f0 = math.cos((s / (1 + s)) * math.pi / 2) ** 2
    return (f / f0).clamp(1e-4, 0.9999).float()


# ------------------------------------------------------------------ model
def gn(c):
    return nn.GroupNorm(32 if c % 32 == 0 else 8, c)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, temb, dropout):
        super().__init__()
        self.n1, self.c1 = gn(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(temb, 2 * cout)
        self.n2, self.c2 = gn(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        nn.init.zeros_(self.c2.weight); nn.init.zeros_(self.c2.bias)

    def forward(self, x, te):
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.t(F.silu(te))[:, :, None, None].chunk(2, 1)
        h = self.n2(h) * (1 + scale) + shift
        h = self.c2(self.drop(F.silu(h)))
        return h + self.skip(x)


class Attn(nn.Module):
    def __init__(self, c, head_dim=64):
        super().__init__()
        self.heads = max(1, c // head_dim)
        self.n, self.qkv, self.o = gn(c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        # contiguous q, k, v (last dimension stride 1): otherwise PyTorch falls back to the slow
        # attention kernel that stores the full HW x HW score table (slow and memory hungry)
        q, k, v = (z.contiguous() for z in
                   self.qkv(self.n(x)).reshape(B, 3, self.heads, C // self.heads, H * W).transpose(-1, -2).unbind(1))
        h = F.scaled_dot_product_attention(q, k, v)                  # B, heads, HW, d
        return x + self.o(h.transpose(-1, -2).reshape(B, C, H, W))


class UNet(nn.Module):
    def __init__(self, ch=64, mult=(1, 2, 4, 4), attn_res=(32, 16), num_res=2, size=128, dropout=0.1):
        super().__init__()
        self.ch, temb = ch, ch * 4
        self.temb = nn.Sequential(nn.Linear(ch, temb), nn.SiLU(), nn.Linear(temb, temb))
        self.inp = nn.Conv2d(1, ch, 3, padding=1)
        self.down, chans, c, res = nn.ModuleList(), [ch], ch, size
        for i, m in enumerate(mult):
            for _ in range(num_res):
                blk = nn.ModuleList([ResBlock(c, ch * m, temb, dropout)])
                c = ch * m
                if res in attn_res:
                    blk.append(Attn(c))
                self.down.append(blk); chans.append(c)
            if i < len(mult) - 1:
                self.down.append(nn.ModuleList([nn.Conv2d(c, c, 3, stride=2, padding=1)]))
                chans.append(c); res //= 2
        self.mid = nn.ModuleList([ResBlock(c, c, temb, dropout), Attn(c), ResBlock(c, c, temb, dropout)])
        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(mult))):
            for j in range(num_res + 1):
                blk = nn.ModuleList([ResBlock(c + chans.pop(), ch * m, temb, dropout)])
                c = ch * m
                if res in attn_res:
                    blk.append(Attn(c))
                if i > 0 and j == num_res:
                    blk.append(nn.Upsample(scale_factor=2, mode="nearest"))
                    blk.append(nn.Conv2d(c, c, 3, padding=1)); res *= 2
                self.up.append(blk)
        self.out = nn.Sequential(gn(c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, t):
        half = self.ch // 2
        f = torch.exp(-math.log(10000) * torch.arange(half, device=x.device) / half)
        a = t.float()[:, None] * f[None]
        te = self.temb(torch.cat([a.sin(), a.cos()], 1))
        h, hs = self.inp(x), []
        hs.append(h)
        for blk in self.down:
            for layer in blk:
                h = layer(h, te) if isinstance(layer, ResBlock) else layer(h)
            hs.append(h)
        for layer in self.mid:
            h = layer(h, te) if isinstance(layer, ResBlock) else layer(h)
        for blk in self.up:
            h = torch.cat([h, hs.pop()], 1)
            for layer in blk:
                h = layer(h, te) if isinstance(layer, ResBlock) else layer(h)
        return self.out(h)


# ------------------------------------------------------------------ sampling
@torch.no_grad()
def ddim(net, n, size, ab, steps=50, eta=0.0, seed=0, device="cuda", frames=None):
    """v-prediction DDIM. eta 0: no added noise (cleaner lines); eta 1: stochastic, like v1."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 1, size, size, generator=g).to(device)
    T = len(ab)
    ts = torch.linspace(T - 1, 0, steps).round().long().tolist()
    for i, t in enumerate(ts):
        a = ab[t].item()
        a_prev = ab[ts[i + 1]].item() if i + 1 < len(ts) else 1.0
        with torch.autocast("cuda", dtype=torch.float16, enabled=str(device).startswith("cuda")):
            v = net(x, torch.full((n,), t, device=device, dtype=torch.long)).float()
        x0 = (math.sqrt(a) * x - math.sqrt(1 - a) * v).clamp(-1, 1)
        eps = (x - math.sqrt(a) * x0) / math.sqrt(1 - a)
        var = eta ** 2 * (1 - a_prev) / (1 - a) * (1 - a / a_prev)
        x = math.sqrt(a_prev) * x0 + math.sqrt(max(1 - a_prev - var, 0)) * eps
        if var > 0 and i + 1 < len(ts):
            x = x + math.sqrt(var) * torch.randn(x.shape, generator=g).to(device)
        if frames is not None:
            frames.append(x0.clone())
    return x.clamp(-1, 1)


def grid(x, nrow=8, pad=4):
    x = ((x.float().cpu().clamp(-1, 1) + 1) * 127.5).round().byte().numpy()[:, 0]
    n, s = len(x), x.shape[-1]
    rows = math.ceil(n / nrow)
    g = np.full((rows * (s + pad) + pad, nrow * (s + pad) + pad), 255, np.uint8)
    for i in range(n):
        r, c = divmod(i, nrow)
        g[pad + r * (s + pad):pad + r * (s + pad) + s, pad + c * (s + pad):pad + c * (s + pad) + s] = x[i]
    return Image.fromarray(g)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with train.npy and val.npy from prep.py")
    ap.add_argument("--out", default="run")
    ap.add_argument("--resume_dir", default="/kaggle/input")
    ap.add_argument("--hours", type=float, default=10)
    ap.add_argument("--minutes", type=float, default=0, help="overrides --hours (tests)")
    ap.add_argument("--total_hours", type=float, default=0, help="learning-rate plan over several sessions")
    ap.add_argument("--batch", type=int, default=64, help="per GPU")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--eval_min", type=float, default=30)
    ap.add_argument("--ch", type=int, default=64)
    ap.add_argument("--tiny", action="store_true", help="very small model for a quick test")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    ddp = "LOCAL_RANK" in os.environ
    if ddp:
        import torch.distributed as dist
        dist.init_process_group("nccl" if a.device == "cuda" else "gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
        dev = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}" if a.device == "cuda" else "cpu")
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
    else:
        rank, world, dev = 0, 1, torch.device(a.device if a.device != "cuda" or torch.cuda.is_available() else "cpu")
    main_proc = rank == 0
    cuda = dev.type == "cuda"
    torch.backends.cudnn.benchmark = True
    out = a.out
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a", encoding="utf-8") if main_proc else None

    def say(m):
        if main_proc:
            print(m, flush=True); logf.write(m + "\n"); logf.flush()

    # ---- data (memory-mapped: both GPU processes share one copy in RAM)
    train = np.load(os.path.join(a.data, "train.npy"), mmap_mode="r")
    val = np.load(os.path.join(a.data, "val.npy"), mmap_mode="r")
    size = train.shape[-1]
    say(f"data: {len(train)} training crops, {len(val)} held-out crops, {size}x{size}")
    vx = torch.from_numpy(np.array(val[:: max(1, len(val) // 512)][:512])).float().div(127.5).sub(1)[:, None]

    # ---- model
    cfg = dict(ch=16, mult=(1, 2, 2, 2), attn_res=(size // 8,), num_res=1, size=size) if a.tiny else \
        dict(ch=a.ch, mult=(1, 2, 4, 4), attn_res=(32, 16), num_res=2, size=size)
    ck_path = os.path.join(out, "ckpt.pt")
    if not os.path.exists(ck_path):
        found = sorted(glob.glob(os.path.join(a.resume_dir, "**", "ckpt.pt"), recursive=True))
        ck_path = found[0] if found else None
    ck = torch.load(ck_path, map_location="cpu", weights_only=False) if ck_path else None
    if ck:
        cfg = ck["cfg"]
    net = UNet(**cfg).to(dev)
    ema = UNet(**cfg).to(dev)
    ema.load_state_dict(net.state_dict()); ema.requires_grad_(False).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0)
    scaler = (torch.amp.GradScaler if hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler)(enabled=cuda)
    trained_s, step, evals = 0.0, 0, 0
    if ck:
        net.load_state_dict(ck["net"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        trained_s, step, evals = ck["trained_s"], ck["step"], ck["evals"]
        say(f"resumed from {ck_path}: step {step}, {trained_s / 3600:.2f} h trained")
    say(f"model: {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M weights {cfg}, "
        f"{world} GPU(s), batch {a.batch} per GPU")
    model = net
    if ddp:
        from torch.nn.parallel import DistributedDataParallel
        model = DistributedDataParallel(net, device_ids=[dev.index] if cuda else None)

    ab = cosine_alpha_bars().to(dev)
    snr = ab / (1 - ab)
    w_t = snr.clamp(max=5.0) / (snr + 1)                        # min-SNR-5 weight for v-prediction

    budget = a.minutes * 60 if a.minutes else a.hours * 3600
    sched_len = a.total_hours * 3600 if a.total_hours else trained_s + budget
    warm = 600 if not a.tiny else 10

    def lr_at(t):
        if t < warm:
            return a.lr * max(t, 1) / warm
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (t - warm) / max(sched_len - warm, 1)))))

    def save():
        torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), cfg=cfg,
                        trained_s=trained_s, step=step, evals=evals), os.path.join(out, "ckpt.pt"))

    @torch.no_grad()
    def evaluate():
        g = torch.Generator().manual_seed(0)
        losses = []
        for i in range(0, len(vx), 128):
            x0 = vx[i:i + 128].to(dev)
            for tv in (100, 300, 500, 700, 900):                  # fixed noise levels
                t = torch.full((len(x0),), tv, device=dev)
                e = torch.randn(x0.shape, generator=g).to(dev)
                s, n = ab[t].sqrt()[:, None, None, None], (1 - ab[t]).sqrt()[:, None, None, None]
                with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                    v = ema(s * x0 + n * e, t).float()
                losses.append(F.mse_loss(v, s * e - n * x0).item())
        name = f"samples_{evals:03d}.png"
        grid(ddim(ema, 32, size, ab, steps=50, eta=0.0, seed=0, device=dev)).save(os.path.join(out, name))
        return sum(losses) / len(losses), name

    # ---- loop
    rng = np.random.default_rng(1234 + rank + step)
    t_start = last_eval = session_start = speed_t0 = time.time()
    run_loss, n_loss, stop = 0.0, 0, False
    while not stop:
        net.train()
        idx = np.sort(rng.integers(0, len(train), a.batch))
        x0 = torch.from_numpy(np.ascontiguousarray(train[idx]))[:, None]
        x0 = x0.pin_memory().to(dev, non_blocking=True) if cuda else x0
        x0 = x0.float().div_(127.5).sub_(1)
        flip = torch.rand(a.batch, device=dev) < 0.5
        x0 = torch.where(flip[:, None, None, None], x0.flip(-1), x0)
        t = torch.randint(0, len(ab), (a.batch,), device=dev)
        e = torch.randn_like(x0)
        s, n = ab[t].sqrt()[:, None, None, None], (1 - ab[t]).sqrt()[:, None, None, None]
        for gp in opt.param_groups:
            gp["lr"] = lr_at(trained_s + time.time() - t_start)
        with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            v = model(s * x0 + n * e, t)
        loss = ((v.float() - (s * e - n * x0)) ** 2).mean((1, 2, 3)).mul(w_t[t]).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        with torch.no_grad():
            d = min(a.ema, (1 + step) / (10 + step))
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.lerp_(pn, 1 - d)
        step += 1
        run_loss += loss.item(); n_loss += 1

        if step % 50 == 0:
            now = time.time()
            flags = torch.tensor([now - last_eval > a.eval_min * 60, now - session_start > budget], device=dev)
            if ddp:
                dist.broadcast(flags, 0)
            do_eval, stop = bool(flags[0]), bool(flags[1])
            if step % 500 == 0 or step == 100 or do_eval or stop:
                el = now - session_start
                say(f"step {step}  loss {run_loss / n_loss:.4f}  lr {opt.param_groups[0]['lr']:.2e}  "
                    f"{n_loss * a.batch * world / max(now - speed_t0, 1e-3):.0f} pictures/s  "
                    f"{el / 3600:.2f}/{budget / 3600:.2f} h")
                run_loss, n_loss, speed_t0 = 0.0, 0, time.time()
            if do_eval or stop:
                trained_s += time.time() - t_start; t_start = time.time()
                if main_proc:
                    vl, name = evaluate()
                    evals += 1
                    save()
                    say(f"  held-out loss {vl:.4f}, saved ckpt.pt and {name}")
                    logf.write(json.dumps({"step": step, "hours": round(trained_s / 3600, 3), "val": round(vl, 5)}) + "\n")
                    logf.flush()
                if ddp:
                    dist.barrier()
                last_eval = t_start = speed_t0 = time.time()

    if main_proc:
        from safetensors.torch import save_file
        save_file({k: v.float().contiguous() for k, v in ema.state_dict().items()}, os.path.join(out, "model_v2.safetensors"))
        with open(os.path.join(out, "config_v2.json"), "w") as f:
            json.dump(dict(cfg, prediction="v", schedule="cosine", T=1000, s=0.008), f, indent=1)
        n = 8 if a.tiny else 32
        for steps, eta in ((50, 0.0), (50, 1.0), (250, 0.0)):
            grid(ddim(ema, n, size, ab, steps=steps, eta=eta, seed=1, device=dev)).save(
                os.path.join(out, f"final_{steps}steps_eta{eta:g}.png"))
        frames = []
        ddim(ema, 8, size, ab, steps=50, eta=0.0, seed=2, device=dev, frames=frames)
        ims = [grid(f, nrow=4) for f in frames[::2]] + [grid(frames[-1], nrow=4)] * 10
        ims[0].save(os.path.join(out, "denoise.gif"), save_all=True, append_images=ims[1:], duration=100, loop=0)
        say(f"finished: {step} steps, {trained_s / 3600:.2f} h trained in total. Files in {out}")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
