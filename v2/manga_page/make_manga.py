"""Make a whole short manga with one command, all on this laptop and free. Pictures first, story second:

  1. Kuroko draws many pictures (laptop GPU),
  2. an anime-face detector keeps the clearest ones (pictures with a readable face),
  3. the pictures go into the panels,
  4. a local vision model (Qwen2.5-VL 3B in Ollama) says who is in each panel and their expression,
  5. a local language model (Qwen3 4B) writes one line per panel that fits that face,
  6. speech bubbles go where the picture is emptiest; everything is saved as PNG pages and one PDF.

Usage (from this folder):
  python make_manga.py                      # new manga, random seed, 3 pages
  python make_manga.py --pages 4 --genre "ghost story at school"
  python make_manga.py --seed 7 --skip 12,40   # same manga, but replace pictures 12 and 40
  python make_manga.py --seed 7 --new-story    # same pictures, new story

Without the vision model the story is written blind; without Ollama a built-in story is used.
ALWAYS look at used_pictures.png before sharing: the model can draw unsuitable pictures,
and nothing here can detect that. Replace any bad one with --skip.
"""
import argparse, json, os, random, re, sys, time, urllib.request
import numpy as np, cv2
from PIL import Image
import manga                                     # the page builder of "The New Kid"

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.dirname(HERE)
OLLAMA = "http://127.0.0.1:11434/api/chat"
LLM = "qwen3:4b-instruct"          # writes the plot (text only)
VLM = "qwen2.5vl:3b"               # looks at the panels and writes their dialogue
LAYOUTS = {5: [2, 3], 6: [2, 2, 2], 7: [2, 3, 2]}  # panels per row, all square (128 px pictures blur when stretched wide)
GENRES = ["school comedy", "cooking contest", "a secret admirer note", "sports club rivalry", "ghost story at school",
          "part-time job at a cafe", "school festival play", "two rivals in a chess club", "a love letter in the wrong locker",
          "the class election", "summer festival", "detective club case"]

# ---------------------------------------------------------------- 1. pictures
def generate(n, seed, path):
    if os.path.exists(path):
        a = np.load(path)
        if len(a) >= n: print(f"pictures: reusing {len(a)} from {path}"); return a
    import torch
    sys.path.insert(0, V2)
    from train import ddim, cosine_alpha_bars
    from weights import load_unet                     # local weights, or downloaded from Hugging Face
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_unet(dev)
    ab = cosine_alpha_bars().to(dev)
    out, t0, B = [], time.time(), 32
    for b in range((n + B - 1) // B):
        x = ddim(net, B, 128, ab, steps=50, eta=0.0, seed=seed * 100000 + b, device=dev)
        out.append(((x.float().cpu()[:, 0] + 1) * 127.5).round().clamp(0, 255).byte().numpy())
        print(f"  drawing pictures: {min((b + 1) * B, n)}/{n}  {time.time() - t0:.0f}s", flush=True)
    a = np.concatenate(out)[:n]; np.save(path, a)
    del net; torch.cuda.empty_cache() if dev == "cuda" else None
    return a

# ---------------------------------------------------------------- 2. pick clear pictures
def find_faces(a, path):
    if os.path.exists(path):
        res = json.load(open(path))
        if len(res) == len(a): return res
    cc = cv2.CascadeClassifier(os.path.join(HERE, "models/lbpcascade_animeface.xml"))
    res = []
    for x in a:
        im = cv2.equalizeHist(cv2.resize(x, (384, 384), interpolation=cv2.INTER_CUBIC))
        f, _, w = cc.detectMultiScale3(im, scaleFactor=1.08, minNeighbors=3, minSize=(60, 60), outputRejectLevels=True)
        res.append({"faces": [[int(v) / 3 for v in r] for r in f], "score": float(max(w)) if len(f) else 0.0})
    json.dump(res, open(path, "w"))
    return res

def candidates(a, faces):
    good = []
    for i, (x, f) in enumerate(zip(a, faces)):
        if not f["faces"]: continue
        white, std = (x > 217).mean(), x.std() / 255
        if white > .75 or std < .2: continue                 # mostly blank or flat grey
        edges = (cv2.Canny(cv2.resize(x, (256, 256)), 80, 160) > 0).mean()
        if edges > .21: continue                              # too busy to read
        side = max(r[2] for r in f["faces"])                  # small faces are usually busy crowd scenes
        good.append((f["score"] - 15 * edges - (1.0 if side < 28 else 0), i))   # clear face, calm picture first
    return [i for _, i in sorted(good, reverse=True)]

# ---------------------------------------------------------------- 3. story
def ask(prompt, schema, temp=0.9, model=LLM, images=None):
    msg = {"role": "user", "content": prompt}
    if images: msg["images"] = images                       # base64 PNGs, for the vision model
    body = {"model": model, "stream": False, "format": schema, "keep_alive": "2m",
            "options": {"temperature": temp, "num_ctx": 8192, "num_predict": 2500, "repeat_penalty": 1.15},
            "messages": [msg]}
    req = urllib.request.Request(OLLAMA, json.dumps(body).encode(), {"Content-Type": "application/json"})
    for attempt in range(3):          # a small model can run on forever; the cap cuts it off, and we ask again
        try:
            return json.loads(json.load(urllib.request.urlopen(req, timeout=600))["message"]["content"])
        except json.JSONDecodeError:
            body["options"]["temperature"] = min(1.2, body["options"]["temperature"] + .1)
            req = urllib.request.Request(OLLAMA, json.dumps(body).encode(), {"Content-Type": "application/json"})
    raise RuntimeError("the language model gave no usable answer")

EXAMPLE = """Example of a good script (from another manga):
  NARRATOR: APRIL. FIRST DAY AT A NEW SCHOOL.
  AIKO: HEY! YOU'RE THE NEW KID?
  KENJI: EH?! ME?
  AIKO: I'M AIKO. I SIT BEHIND YOU.   (sound BA-DUMP)
  KENJI: B-BEHIND ME?!
  NARRATOR: AND THAT'S HOW MY LONGEST YEAR BEGAN."""

def make_plot(n_pages, genre, temp, gendered=False):
    who = ({"type": "object", "properties": {"name": {"type": "string"}, "gender": {"type": "string", "enum": ["boy", "girl"]}},
            "required": ["name", "gender"]} if gendered else {"type": "string"})
    return ask(f"""Invent a short, funny manga story. Genre: {genre}.
It is drawn with random black-and-white manga pictures of faces and people, so the story must work
through DIALOGUE between characters: no action scenes, no animals or objects that must be seen.
Two or three characters with short Japanese first names (one word each), at least one boy and one girl. Keep it wholesome: a crush at most, nothing violent or adult.
Give a title (max 4 words), a one-line tagline, and the plot in {n_pages * 2 + 1} short sentences:
a clear start, a surprise twist near the end, and a funny last line.""",
        {"type": "object", "properties": {"title": {"type": "string"}, "tagline": {"type": "string"},
         "characters": {"type": "array", "items": who, "minItems": 2, "maxItems": 4}, "plot": {"type": "array", "items": {"type": "string"}}},
         "required": ["title", "tagline", "characters", "plot"]}, temp)

def write_story(n_pages, genre, temp):
    """Text-only story: the panels get pictures afterwards, so lines and pictures don't match."""
    plot = make_plot(n_pages, genre, temp)
    counts = [random.choice([6, 7]) for _ in range(n_pages - 1)] + [6]
    total, names = sum(counts), [c.split()[0].strip(",.:") for c in plot["characters"]][:3]
    line = {"type": "object", "properties": {
        "speaker": {"type": "string", "enum": names + ["NARRATOR"]}, "text": {"type": "string"},
        "sound": {"type": "string"}}, "required": ["speaker", "text", "sound"]}
    schema = {"type": "object", "properties": {"script": {"type": "array", "items": line,
              "minItems": total, "maxItems": total}}, "required": ["script"]}
    for attempt in range(3):
        script = ask(f"""Write the full dialogue script of a short manga, exactly {total} lines, one line per panel.
Title: {plot['title']}. Characters: {', '.join(names)}.
Plot: {' '.join(plot['plot'])}

Rules:
- speaker is one of {', '.join(names)}, or NARRATOR for a short caption (time, place, or a thought). Use NARRATOR for at most {n_pages + 1} lines, including the first line.
- text: what is said, max 9 words, UPPER CASE. Every line moves the story forward; never repeat a line.
- sound: a manga sound effect ("DOKI", "GULP", "BA-DUMP", "SIGH", "GASP") on about one line in seven, else "".
- Never describe actions. Show everything through what people say.
- The story builds to a surprise, and the very last line is a funny punchline said by a character.
{EXAMPLE}""", schema, temp).get("script", [])
        if len(script) >= total - 2: break
    pages, k = [], 0
    for n in counts:
        part = script[k:k + n]; k += n
        if len(part) < 5: break
        pg = []
        for j, ln in enumerate(part):
            nar = ln.get("speaker") == "NARRATOR"
            pg.append({"caption": ln.get("text", "") if nar else "", "speech": "" if nar else ln.get("text", ""),
                       "speaker": "" if nar else ln.get("speaker", ""), "sfx": ln.get("sound", ""),
                       "who": "two" if j % 3 == 2 else "one"})
        pages.append(pg)
    return {"title": plot["title"], "tagline": plot["tagline"], "characters": names, "plot": plot["plot"],
            "pages": pages, "writer": LLM}

def png64(x, side=336):
    import base64, io
    b = io.BytesIO(); Image.fromarray(x).resize((side, side), Image.LANCZOS).save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()

def describe(x, faces):
    """The vision model looks at the biggest face of one panel; the face detector says how many people there are.
    (Whole pictures or several images at once made the 3B model answer "boy, girl" for almost everything.)"""
    fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3]); m = fw * .6
    crop = np.ascontiguousarray(x[int(max(0, fy - m)):int(min(128, fy + fh + m * 1.4)), int(max(0, fx - m)):int(min(128, fx + fw + m))])
    r = ask("This is a close-up of a face from a black-and-white manga. Is it a boy, girl, man or woman, and what is the expression?",
            {"type": "object", "properties": {
                "person": {"type": "string", "enum": ["boy", "girl", "man", "woman"]},
                "expression": {"type": "string", "enum": ["happy", "surprised", "angry", "sad", "shy", "calm", "scared", "smug"]}},
             "required": ["person", "expression"]}, 0.1, model=VLM, images=[png64(crop)])
    d = f"{r.get('expression', 'calm')} {r.get('person', 'person')}"
    return d + (" with someone else" if len(faces) > 1 else "")

def write_story_seeing(pics_by_page, a, faces, genre, temp):
    """Pictures first: the vision model describes every panel, then the story model writes a line that fits each one."""
    n_pages, counts = len(pics_by_page), [len(p) for p in pics_by_page]
    seen = [[describe(a[i], faces[i]['faces']) for i in pics] for pics in pics_by_page]
    plot = make_plot(n_pages, genre, temp, gendered=True)
    cast = [(c["name"].split()[0].strip(",.:").upper(), c["gender"]) for c in plot["characters"]][:4]
    boys = [n for n, g in cast if g == "boy"] or [cast[0][0]]
    girls = [n for n, g in cast if g == "girl"] or [cast[-1][0]]
    # the code chooses who speaks in each panel, from what the vision model saw: a boy's face -> a boy character
    speakers, last, k = [], {"boy": -1, "girl": -1}, 0
    listing = []
    for pg, desc in enumerate(seen):
        listing.append(f"Page {pg + 1}:")
        for d in desc:
            g = "girl" if ("girl" in d or "woman" in d) else "boy"
            group = girls if g == "girl" else boys
            last[g] = (last[g] + 1) % len(group)                 # take turns when there are two of a gender
            who = group[last[g]]; speakers.append(who); k += 1
            listing.append(f"  panel {k}: the picture shows a {d}. {who} speaks.")
    total = len(speakers)
    line = {"type": "object", "properties": {"panel": {"type": "integer"}, "caption": {"type": "string"},
            "text": {"type": "string"}, "sound": {"type": "string"}}, "required": ["panel", "caption", "text", "sound"]}
    schema = {"type": "object", "properties": {"script": {"type": "array", "items": line,
              "minItems": total, "maxItems": total}}, "required": ["script"]}
    script = []
    for attempt in range(3):
        script = ask(f"""Write the dialogue of a short funny manga: one line for each of the {total} panels, in order.
The pictures are already drawn, and who speaks in each panel is already decided:
{chr(10).join(listing)}

Title: {plot['title']}. Characters: {', '.join(f"{n} ({g})" for n, g in cast)}.
Story plan (change details so the lines fit the panels): {' '.join(plot['plot'])}

Rules:
- text: what that panel's speaker says, max 9 words, UPPER CASE. It MUST fit the face in the picture:
  a surprised face gets a surprised line, an angry face an angry line, a happy face a cheerful line.
- caption: a short narration box (time, place, or a thought), max 7 words, or "". Use it on the first panel
  of the manga and at most once more per page.
- sound: a manga sound ("DOKI", "GULP", "BA-DUMP", "SIGH", "GASP") when it fits the face, about one panel in seven, else "".
- Every line moves the story forward; never repeat a line. Never describe actions; show them through what people say.
- The very last line is a funny punchline.
- Keep it wholesome: a crush at most, nothing violent or adult.
{EXAMPLE}""", schema, temp).get("script", [])
        if len(script) >= total: break
    script = (script + [{"caption": "", "text": "", "sound": ""}] * total)[:total]
    names = [n for n, _ in cast]
    pages, k = [], 0
    for pg, n in enumerate(counts):
        page = []
        for j in range(n):
            ln = script[k]
            page.append({"caption": ln.get("caption", ""), "speech": ln.get("text", ""), "speaker": speakers[k],
                         "sfx": ln.get("sound", ""), "seen": seen[pg][j], "who": "one"})
            k += 1
        pages.append(page)
    return {"title": plot["title"], "tagline": plot["tagline"], "characters": names, "plot": plot["plot"],
            "pages": pages, "writer": f"{LLM}, from panel descriptions by {VLM}"}

def template_story(n_pages):
    a, b = random.sample(["AIKO", "KENJI", "YUMI", "SORA", "HARU", "MEI", "REN", "NANA"], 2)
    P = lambda c="", s="", sp="", fx="", who="one": dict(caption=c, speech=s, speaker=sp, sfx=fx, who=who)
    pool = [
        [P("MONDAY. THE CLUB ROOM."), P(s=f"{b}! YOU'RE LATE AGAIN!", sp=a), P(s="I HAD A VERY GOOD REASON.", sp=b),
         P(s="...WHICH IS?", sp=a), P(s="I FORGOT WHY.", sp=b, fx="SIGH"), P(s="THIS CLUB IS DOOMED.", sp=a, who="two")],
        [P("LATER THAT DAY."), P(s="I HAVE A SECRET PLAN.", sp=b), P(s="IS IT A GOOD PLAN?", sp=a),
         P(s="IT IS A SECRET.", sp=b), P(s="SO NO.", sp=a, fx="GULP"), P(s="WE START TOMORROW!", sp=b, who="two")],
        [P("THE NEXT MORNING."), P(s="WHERE IS EVERYONE?", sp=a), P(s="THE PLAN WORKED!", sp=b, fx="DOKI"),
         P(s="WHAT DID YOU DO?!", sp=a), P(s="I TOLD THEM IT'S SUNDAY.", sp=b),
         P(s="...IT IS SUNDAY.", sp=a, who="two")],
        [P("MONDAY AGAIN."), P(s="THE PRINCIPAL WANTS TO SEE US.", sp=a), P(s="ARE WE IN TROUBLE?", sp=b, fx="GULP"),
         P(s="SHE SAYS WE'RE THE BEST CLUB.", sp=a), P(s="WE'RE THE ONLY CLUB.", sp=b), P(s="...SHE DOESN'T KNOW THAT.", sp=a, who="two")],
        [P("ONE YEAR LATER."), P(s="WE HAVE A NEW MEMBER!", sp=b, fx="DOKI"), P(s="FINALLY! WHO IS IT?", sp=a),
         P(s="ME. I JOINED AGAIN.", sp=b), P(s="YOU CAN'T JOIN TWICE.", sp=a), P(s="THEN WE'RE A CLUB OF THREE!", sp=b, who="two")],
    ]
    pages = [[dict(p) for p in pool[k]] for k in range(min(n_pages, len(pool)))]
    return {"title": "CLUB OF TWO", "tagline": "Two members. Zero plans.", "characters": [a, b], "plot": [], "pages": pages, "writer": "built-in template"}

def clean(t):
    t = (t or "").translate(str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u2026": "...", "\u2014": "-", "\u2013": "-"}))
    t = re.sub(r"^(ONE|TWO)\s*:\s*", "", (t or "").strip().upper())
    return t.strip(" \"'")

def tidy(story, n_pages, move_punchline=True):
    """Clean a freshly written story: text case and quotes, repeated lines, sound effects, layout sizes."""
    for pg in story["pages"]:
        for p in pg:
            for k in ("caption", "speech", "sfx", "speaker"): p[k] = clean(p.get(k, ""))
            p["speech"] = re.sub(r"^[A-Z\-]{2,12}\s*:\s*", "", p["speech"])     # "KAITO: HI" -> "HI"
            p["caption"] = "" if re.search(r"PAGE \d|FINAL|PANEL", p["caption"]) else p["caption"]
    story["pages"] = [pg[:7] for pg in story["pages"] if len(pg) >= 5][:n_pages]
    seen = set()
    for pg in story["pages"]:
        fx = 0
        for p in pg:
            if p["speech"] in seen: p["speech"] = ""           # the small model sometimes repeats itself
            elif p["speech"]: seen.add(p["speech"])
            if p["sfx"]:
                fx += 1
                if fx > 1: p["sfx"] = ""
    last = story["pages"][-1] if story["pages"] else []
    if move_punchline and last and not last[-1]["speech"]:     # the punchline must be said, not empty
        said = [p for p in last if p["speech"]]
        if said: last[-1]["speech"], said[-1]["speech"] = said[-1]["speech"], ""
    return story

# ---------------------------------------------------------------- 4. panels and bubbles
def place_text(img, face, p, small, end=False):
    """Choose bubble positions (fractions of the panel) where the picture is emptiest and no face is covered."""
    h, w = img.shape
    g = cv2.resize(img, (64, round(64 * h / w))).astype(np.float32) / 255
    gh, gw = g.shape
    def empty(b):
        x0, y0, x1, y1 = b
        return g[int(y0 * gh):max(int(y1 * gh), int(y0 * gh) + 1), int(x0 * gw):max(int(x1 * gw), int(x0 * gw) + 1)].mean()
    def overlap(b, c):
        return max(0, min(b[2], c[2]) - max(b[0], c[0])) * max(0, min(b[3], c[3]) - max(b[1], c[1]))
    taken, out = ([face] if face else []), []
    if end:                                                  # keep the corner for "THE END" free
        taken.append((.62, .86, .97, .97)); out.append(("box", (.62, .86, .97, .97), "THE END", {"size": 22}))
    def best(bw, bh, extra=()):
        opts = [(.02, .02), (1 - bw - .02, .02), (.02, 1 - bh - .02), (1 - bw - .02, 1 - bh - .02), ((1 - bw) / 2, .02)]
        boxes = [(x, y, x + bw, y + bh) for x, y in opts + list(extra)]
        score = lambda b: empty(b) - 3 * sum(overlap(b, t) for t in taken) / (bw * bh)
        b = max(boxes, key=score); taken.append(b); return b
    sc = 1.25 if small else 1.0                               # small panels need relatively bigger bubbles
    if p["caption"]:
        L = len(p["caption"]); bw = min(.62, (.30 + L * .009) * sc); bh = (.15 if L < 22 else .22) * sc
        out.append(("box", best(bw, bh), p["caption"], {"size": 20}))
    if p["speech"]:
        L = len(p["speech"]); bw = min(.66, (.36 + L * .008) * sc); bh = min(.46, (.26 + (L > 18) * .08) * sc)
        b = best(bw, bh)
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        tx, ty = ((face[0] + face[2]) / 2, (face[1] + face[3]) / 2) if face else (.5, .5)
        dx, dy = tx - cx, ty - cy; n = (dx * dx + dy * dy) ** .5 or 1
        r = ((dx / n * (b[2] - b[0]) / 2) ** 2 + (dy / n * (b[3] - b[1]) / 2) ** 2) ** .5   # edge of the oval
        k = min(n, r + .10)
        out.append(("say", b, p["speech"], {"tail": (cx + dx / n * k, cy + dy / n * k)}))
    if p["sfx"]:
        x, y, *_ = best(.30, .12)
        out.append(("sfx", (x, y, 0, 0), p["sfx"], {"size": 26 if small else 32, "angle": random.choice([-12, -8, 8, 12])}))
    return out

def crop_to(x, w, h):
    s, r = 128, w / h
    cw, ch = (s, round(s / r)) if r >= 1 else (round(s * r), s)
    x0, y0 = (s - cw) // 2, (s - ch) // 2
    return x[y0:y0 + ch, x0:x0 + cw], (x0, y0, cw, ch)

def build_pages(story, a, faces, order):
    """order = one picture number per panel, in reading order."""
    order, specs = list(order), []
    for pg_no, panels in enumerate(story["pages"]):
        rows, k = [], 0
        for n in LAYOUTS[len(panels)]:
            row = []
            for _ in range(n):
                p = panels[k]; k += 1
                i = order.pop(0)
                pw = (manga.INNER - (n - 1) * manga.G) // n
                img, (x0, y0, cw, ch) = crop_to(a[i], pw, pw)
                fc = None
                if faces[i]["faces"]:                                    # biggest face, in panel fractions
                    fx, fy, fw, fh = max(faces[i]["faces"], key=lambda f: f[2] * f[3])
                    fc = (max(0, (fx - x0) / cw), max(0, (fy - y0) / ch), min(1, (fx + fw - x0) / cw), min(1, (fy + fh - y0) / ch))
                end = pg_no == len(story["pages"]) - 1 and k == len(panels)
                row.append({"pic": i, "text": place_text(img, fc, p, small=n == 3, end=end)})
            rows.append(row)
        specs.append({"rows": rows})
    return specs

def review_sheet(a, used, path):
    from PIL import ImageDraw, ImageFont
    f = ImageFont.truetype("arialbd.ttf", 16); cols = 8; rows = (len(used) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 134, rows * 134), "white"); d = ImageDraw.Draw(sheet)
    for k, i in enumerate(used):
        r, c = divmod(k, cols)
        sheet.paste(Image.fromarray(a[i]).convert("RGB"), (c * 134 + 3, r * 134 + 3))
        d.rectangle((c * 134 + 3, r * 134 + 3, c * 134 + 45, r * 134 + 23), fill="yellow")
        d.text((c * 134 + 5, r * 134 + 4), str(i), fill="black", font=f)
    sheet.save(path)

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pages", type=int, default=3, help="story pages, 2-5 (plus a cover)")
    ap.add_argument("--seed", type=int, default=None, help="same seed = same pictures")
    ap.add_argument("--pics", type=int, default=1024, help="how many pictures to draw and choose from")
    ap.add_argument("--genre", default=None, help='e.g. "cooking contest"; random if not given')
    ap.add_argument("--skip", default="", help="picture numbers to leave out, e.g. 12,40")
    ap.add_argument("--new-story", action="store_true", help="write a new story even if one is saved")
    ap.add_argument("--offline", action="store_true", help="use the built-in story, no language model")
    ap.add_argument("--blind", action="store_true", help="story written without looking at the pictures (faster, lines won't fit them)")
    ap.add_argument("--temp", type=float, default=0.9, help="story randomness")
    args = ap.parse_args()
    args.pages = max(2, min(5, args.pages))
    seed = args.seed if args.seed is not None else random.randint(1, 9999)
    random.seed(seed)
    out = os.path.join(HERE, "books", f"seed{seed}"); os.makedirs(out, exist_ok=True)
    print(f"manga seed {seed}  ->  {out}")

    a = generate(args.pics, seed, os.path.join(out, "pics.npy"))
    faces = find_faces(a, os.path.join(out, "faces.json"))
    skip_file = os.path.join(out, "skipped.txt")             # skips are remembered for this seed
    skip = {int(s) for s in args.skip.split(",") if s.strip()}
    if os.path.exists(skip_file): skip |= {int(s) for s in open(skip_file).read().split()}
    if skip: open(skip_file, "w").write(" ".join(map(str, sorted(skip))))
    cands = candidates(a, faces)
    print(f"clear pictures with a face: {len(cands)} of {len(a)}")

    big = lambda i: max(r[2] for r in faces[i]["faces"]) * (1 - (a[i] > 217).mean())   # big face, not blank
    def pick(need):
        """The top pictures: cover from the first six, the rest shuffled over the panels.
        A skipped picture is swapped for the next unused one, so nothing else moves."""
        order = cands[:need]
        reserve = [i for i in cands[need:] if i not in skip]
        if len(order) < need or sum(i in skip for i in order) > len(reserve):
            sys.exit(f"only {len(cands)} clear pictures for {need} panels (+{len(skip)} skipped): run again with a bigger --pics")
        order = [reserve.pop(0) if i in skip else i for i in order]
        cover = max(order[:6], key=big); rest = [i for i in order if i != cover]
        random.Random(seed).shuffle(rest)
        return cover, rest

    sp = os.path.join(out, "story.json")
    story = None
    if os.path.exists(sp) and not args.new_story and json.load(open(sp, encoding="utf-8")).get("n_pages") == args.pages:
        story = json.load(open(sp, encoding="utf-8")); print("story: reusing", sp, "(your edits in it are kept)")
    else:
        genre = args.genre or random.choice(GENRES)
        if not args.offline and not args.blind:      # pictures first, then the vision model writes what fits them
            counts = [random.choice([6, 7]) for _ in range(args.pages - 1)] + [6]
            cover, rest = pick(sum(counts) + 1)
            by_page, k = [], 0
            for n in counts: by_page.append(rest[k:k + n]); k += n
            try:
                t = time.time(); print(f"story: {VLM} describes each panel, then {LLM} writes a {genre} that fits them...")
                story = tidy(write_story_seeing(by_page, a, faces, genre, args.temp), args.pages, move_punchline=False)
                story["pics"] = {"cover": cover, "panels": rest}
                print(f"  written in {time.time() - t:.0f}s")
            except Exception as e:
                print(f"  vision model not available ({type(e).__name__}: {e}); writing without looking")
                story = None
        if story is None and not args.offline:
            try:
                t = time.time(); print(f"story: asking {LLM} for a {genre} (it does not see the pictures)...")
                story = tidy(write_story(args.pages, genre, args.temp), args.pages); print(f"  written in {time.time() - t:.0f}s")
            except Exception as e:
                print(f"  local model not reachable ({type(e).__name__}); using the built-in story")
                story = None
        if not story or not story["pages"]:
            story = tidy(template_story(args.pages), args.pages)
        story["genre"], story["n_pages"] = genre, args.pages
        story["made_on"] = time.strftime("%Y-%m-%d")
        json.dump(story, open(sp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    if "pics" in story:          # lines were written for these exact pictures: keep them in place
        cover_pic, rest = story["pics"]["cover"], list(story["pics"]["panels"])
        reserve = [i for i in cands if i not in skip and i != cover_pic and i not in rest]
        swapped = [i for i in [cover_pic] + rest if i in skip]
        if len(swapped) > len(reserve): sys.exit("not enough clear pictures left to replace the skipped ones")
        if cover_pic in skip: cover_pic = reserve.pop(0)
        rest = [reserve.pop(0) if i in skip else i for i in rest]
        if swapped: print(f"  replaced {swapped}; their lines were written for the old pictures (--new-story rewrites all)")
    else:
        cover_pic, rest = pick(sum(len(pg) for pg in story["pages"]) + 1)
    title = clean(story["title"]) or "UNTITLED"
    specs = build_pages(story, a, faces, rest)
    manga.SETS[""] = a
    used = [cover_pic] + rest
    credit = ("Pictures drawn by Kuroko, a small AI model. Story by local AI models (see cover). Made automatically."
              if "pics" in story or story["writer"] != "built-in template" else
              "Pictures drawn by Kuroko, a small AI model. Built-in story. Made automatically.")
    lines = ["A short manga. Every picture was drawn by Kuroko,", "a 27.7M-weight diffusion model trained from scratch.",
             *[("Story: " if k == 0 else "") + w.strip() + ("," if k < len(ws) - 1 else ".")
               for ws in [story["writer"].split(", ")] for k, w in enumerate(ws)], "Picked and lettered by a script."]
    pages = [manga.build_cover({"pic": cover_pic, "tagline": clean(story["tagline"]).capitalize()}, title, lines)]
    pages += [manga.build_page(s, k + 1, title, credit) for k, s in enumerate(specs)]
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_") or "manga"
    for k, p in enumerate(pages): p.save(os.path.join(out, f"page_{k:02d}.png"))
    pdf = os.path.join(out, f"{slug}.pdf")
    pages[0].save(pdf, save_all=True, append_images=pages[1:], resolution=120)
    review_sheet(a, used, os.path.join(out, "used_pictures.png"))
    json.dump({"cover": cover_pic, "panels": rest}, open(os.path.join(out, "used_pictures.json"), "w"))
    print(f'\n"{title}" - {len(pages) - 1} pages + cover\n  {pdf}\n'
          f"  check {os.path.join(out, 'used_pictures.png')} before sharing;\n"
          f"  to replace pictures: python make_manga.py --seed {seed} --pages {args.pages} --skip <numbers>")

if __name__ == "__main__":
    main()
