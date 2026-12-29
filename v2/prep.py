"""Build the Kuroko v2 training set from Manga109.

For every panel (frame box) whose short side is at least --min_side pixels:
  1. white out the text boxes that sit on white (inside speech bubbles), so the model learns
     empty bubbles instead of fake text; text on grey or black is left as it is
  2. resize the panel so its short side is --size pixels (the shape is kept, nothing is squashed)
  3. take 1 to 3 square crops along the long side (more crops for long panels)
  4. keep a crop only if face or body boxes cover at least --min_char of it (so the model sees
     characters, not empty speech bubbles), and it is not almost blank
Five books are held out for testing (never used in training).

    python prep.py --src Manga109 --out data128              (extracted folder)
    python prep.py --src Manga109_released_2026_05_21.zip --out data128
    python prep.py --src Manga109 --count_only              (only counts, writes nothing)

Writes train.npy and val.npy (uint8, N x size x size) and info.json.
"""
import argparse, io, json, os, time, zipfile
import xml.etree.ElementTree as ET
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw


class Source:
    """Reads Manga109 from the extracted folder or straight from the zip."""
    def __init__(self, path):
        self.path = path
        self.zip = None
        if os.path.isdir(path):
            self.root = path
        else:
            self.zip = zipfile.ZipFile(path)
            ann = [n for n in self.zip.namelist() if n.split("/")[-2:-1] == ["annotations"] and n.endswith(".xml")]
            self.root = ann[0].rsplit("annotations/", 1)[0].rstrip("/")

    def read(self, rel):
        if self.zip:
            return self.zip.read(f"{self.root}/{rel}" if self.root else rel)
        with open(os.path.join(self.root, rel), "rb") as f:
            return f.read()

    def books(self):
        if self.zip:
            pre = (self.root + "/" if self.root else "") + "annotations/"
            names = [n[len(pre):-4] for n in self.zip.namelist() if n.startswith(pre) and n.endswith(".xml")]
        else:
            names = [n[:-4] for n in os.listdir(os.path.join(self.root, "annotations")) if n.endswith(".xml")]
        return sorted(names)


def box(e):
    return [int(e.get(k)) for k in ("xmin", "ymin", "xmax", "ymax")]


def keep(c):
    return c.std() >= 12 and (c > 240).mean() <= 0.9 and (c < 15).mean() <= 0.9


_src = None


def work(job):
    global _src
    path, book, size, min_side, min_char = job
    if _src is None or _src.path != path:
        _src = Source(path)
    root = ET.fromstring(_src.read(f"annotations/{book}.xml"))
    out, n_panels, n_dropped = [], 0, 0
    for page in root.find("pages"):
        frames = [box(f) for f in page.findall("frame")]
        frames = [b for b in frames if min(b[2] - b[0], b[3] - b[1]) >= min_side]
        if not frames:
            continue
        im = Image.open(io.BytesIO(_src.read(f"images/{book}/{int(page.get('index')):03d}.jpg"))).convert("L")
        g = np.asarray(im)
        whites = []
        for t in page.findall("text"):
            x0, y0, x1, y1 = box(t)
            x0, y0 = max(x0 - 2, 0), max(y0 - 2, 0)
            x1, y1 = min(x1 + 2, g.shape[1] - 1), min(y1 + 2, g.shape[0] - 1)
            ring = np.concatenate([g[y0, x0:x1], g[y1, x0:x1], g[y0:y1, x0], g[y0:y1, x1]])
            if ring.size and np.median(ring) > 200:      # the text sits on white: a speech bubble
                whites.append((x0, y0, x1, y1))
        dr = ImageDraw.Draw(im)
        for b in whites:
            dr.rectangle(b, fill=255)
        chars = [box(e) for e in page.findall("face") + page.findall("body")]
        for b in frames:
            n_panels += 1
            p = im.crop(b)
            w, h = p.size
            k = size / min(w, h)
            p = p.resize((max(size, round(w * k)), max(size, round(h * k))), Image.LANCZOS, reducing_gap=3.0)
            a = np.asarray(p)
            long_ = max(a.shape)
            n = int(min(3, max(1, round(long_ / size))))
            tall = a.shape[0] > a.shape[1]
            for off in np.linspace(0, long_ - size, n).round().astype(int):
                c = a[off:off + size, :size] if tall else a[:size, off:off + size]
                # the crop in page pixels, to measure how much of it the face/body boxes cover
                cx0 = b[0] + (0 if tall else off) / k; cy0 = b[1] + (off if tall else 0) / k
                cx1, cy1 = cx0 + size / k, cy0 + size / k
                cover = np.zeros((16, 16), bool)
                for e in chars:
                    ix0, iy0 = max(e[0], cx0), max(e[1], cy0)
                    ix1, iy1 = min(e[2], cx1), min(e[3], cy1)
                    if ix1 > ix0 and iy1 > iy0:
                        cover[int((iy0 - cy0) / (cy1 - cy0) * 16):int(np.ceil((iy1 - cy0) / (cy1 - cy0) * 16)),
                              int((ix0 - cx0) / (cx1 - cx0) * 16):int(np.ceil((ix1 - cx0) / (cx1 - cx0) * 16))] = True
                if cover.mean() >= min_char and keep(c):
                    out.append(c.copy())
                else:
                    n_dropped += 1
    arr = np.stack(out) if out else np.zeros((0, size, size), np.uint8)
    return book, arr, n_panels, n_dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Manga109 folder or its zip")
    ap.add_argument("--out", default="data128")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--min_side", type=int, default=128)
    ap.add_argument("--min_char", type=float, default=0.25, help="share of the crop covered by face/body boxes")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--max_books", type=int, default=0, help="for a quick test")
    ap.add_argument("--count_only", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    books = Source(a.src).books()
    held = books[::22]                                   # 5 books never seen in training
    if a.max_books:
        books = books[:a.max_books]
    jobs = [(a.src, b, a.size, a.min_side, a.min_char) for b in books]
    train, val, stats = [], [], dict(panels=0, dropped=0)
    with Pool(a.workers) as pool:
        for i, (book, arr, n_p, n_d) in enumerate(pool.imap_unordered(work, jobs), 1):
            (val if book in held else train).append(arr)
            stats["panels"] += n_p; stats["dropped"] += n_d
            if i % 10 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} books, {time.time() - t0:.0f} s", flush=True)
    train = np.concatenate(train) if train else np.zeros((0, a.size, a.size), np.uint8)
    val = np.concatenate(val) if val else np.zeros((0, a.size, a.size), np.uint8)
    info = dict(size=a.size, min_side=a.min_side, min_char=a.min_char, books=len(books), held_out_books=held,
                panels_used=stats["panels"], crops_dropped=stats["dropped"],
                train_crops=len(train), val_crops=len(val), seconds=round(time.time() - t0),
                train_gb=round(train.nbytes / 1e9, 2))
    print(json.dumps(info, indent=1))
    if not a.count_only:
        os.makedirs(a.out, exist_ok=True)
        np.save(os.path.join(a.out, "train.npy"), train)
        np.save(os.path.join(a.out, "val.npy"), val)
        with open(os.path.join(a.out, "info.json"), "w") as f:
            json.dump(info, f, indent=1)
        print("saved in", a.out)


if __name__ == "__main__":
    main()
