"""Kuroko library: a small local web app to read every manga and start a new one.

    python server.py            then open http://127.0.0.1:8770

Only listens on this computer (127.0.0.1). It reads the mangas in ../book (The New Kid) and
../books/seed*/ (made by make_manga.py), and runs make_manga.py when you press the stamp.
Standard library only.
"""
import json, os, re, subprocess, sys, threading, time, urllib.request
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import unquote, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
MANGA = os.path.dirname(HERE)                       # .../v2/manga_page
PORT = int(os.environ.get("KUROKO_PORT", 8770))
CMD = os.environ.get("KUROKO_CMD")                  # for testing only: a script to run instead of make_manga.py
FEATURED_TAGLINE = "First day. New school. One strange promise."

# ------------------------------------------------------------------ the library
def slug(t):
    return re.sub(r"[^a-z0-9]+", "_", t.lower()).strip("_")

def clean(t):
    return (t or "").translate(str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u2026": "..."}))

def made_on(story):
    """The day the story was written, saved in story.json (file dates change when the repo is cloned)."""
    try: return time.mktime(time.strptime(story["made_on"], "%Y-%m-%d")) + 43200
    except (KeyError, TypeError, ValueError): return None

def library():
    books = []
    nk = os.path.join(MANGA, "book")
    if os.path.exists(os.path.join(nk, "the_new_kid.pdf")):
        pages = sorted(f for f in os.listdir(nk) if re.fullmatch(r"page_\d\d\.png", f))
        books.append({"id": "the-new-kid", "title": "The New Kid", "tagline": FEATURED_TAGLINE,
                      "genre": "school comedy", "made": "by hand", "featured": True,
                      "pages": [f"/files/book/{p}" for p in pages], "pdf": "/files/book/the_new_kid.pdf",
                      "date": time.mktime((2026, 12, 29, 12, 0, 0, 0, 0, -1))})   # when it was made
    root = os.path.join(MANGA, "books")
    for d in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        folder = os.path.join(root, d)
        if not (os.path.isdir(folder) and d.startswith("seed")):
            continue
        pdfs = [f for f in os.listdir(folder) if f.endswith(".pdf")]
        story = {}
        if os.path.exists(os.path.join(folder, "story.json")):
            try: story = json.load(open(os.path.join(folder, "story.json"), encoding="utf-8"))
            except ValueError: story = {}
        if not pdfs:                                  # started but not finished
            books.append({"id": d, "drawing": True, "title": "Being drawn", "seed": d[4:],
                          "date": os.path.getmtime(folder)})
            continue
        title = clean(story.get("title", "")) or "Untitled"
        pdf = slug(title) + ".pdf"
        if pdf not in pdfs:                           # an older story: take the newest PDF
            pdf = max(pdfs, key=lambda f: os.path.getmtime(os.path.join(folder, f)))
        pages = sorted(f for f in os.listdir(folder) if re.fullmatch(r"page_\d\d\.png", f))
        if story.get("pages"):                        # cover + story pages; older runs can leave extra pages
            pages = pages[:len(story["pages"]) + 1]
        writer = story.get("writer", "")
        made = ("story from the pictures" if "descriptions" in writer else
                "built-in story" if "template" in writer else "story written blind" if writer else "")
        books.append({"id": d, "title": title, "tagline": clean(story.get("tagline", "")), "seed": d[4:],
                      "genre": story.get("genre", ""), "made": made, "featured": False,
                      "pages": [f"/files/books/{d}/{p}" for p in pages], "pdf": f"/files/books/{d}/{pdf}",
                      "check": f"/files/books/{d}/used_pictures.png",
                      "date": made_on(story) or os.path.getmtime(os.path.join(folder, pdf))})
    books.sort(key=lambda b: (not b.get("featured"), -b["date"]))
    return books

def status():
    try:
        tags = json.load(urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2))
        names = [m["name"] for m in tags.get("models", [])]
        return {"ollama": True, "writer": "qwen3:4b-instruct" in names, "eyes": "qwen2.5vl:3b" in names}
    except Exception:
        return {"ollama": False, "writer": False, "eyes": False}

# ------------------------------------------------------------------ making a manga
JOB = {"running": False}
LOCK = threading.Lock()

def progress(line, job):
    """Turn the script's printed lines into a step and a share done."""
    m = re.search(r"drawing pictures: (\d+)/(\d+)", line)
    if m:
        job["step"], job["share"] = 0, 0.72 * int(m[1]) / int(m[2])
    elif line.startswith("manga seed"):
        job["seed"] = line.split()[2]
    elif line.startswith("pictures: reusing"):
        job["step"], job["share"] = 1, 0.72
    elif line.startswith("clear pictures"):
        job["step"], job["share"] = 1, 0.76
    elif line.startswith("story:"):
        job["step"], job["share"] = 2, 0.80
    elif "written in" in line:
        job["step"], job["share"] = 3, 0.95
    elif re.match(r'^".*" - \d+ pages', line):
        job["step"], job["share"], job["title"] = 4, 1.0, line.split('"')[1]

def run(args):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    cmd = [sys.executable, "-u", CMD or "make_manga.py"] + args
    p = subprocess.Popen(cmd, cwd=MANGA, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                         text=True, encoding="utf-8", errors="replace",
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    JOB["proc"] = p
    for raw in p.stdout:
        line = raw.strip()
        if not line: continue
        with LOCK:
            JOB["log"].append(line); JOB["log"] = JOB["log"][-60:]
            progress(line, JOB)
    p.wait()
    with LOCK:
        JOB["running"], JOB["code"], JOB["ended"] = False, p.returncode, time.time()
        if p.returncode != 0 and not JOB.get("stopped"):
            JOB["error"] = next((l for l in reversed(JOB["log"]) if l), "the script stopped with an error")

def other_run():
    """Is make_manga.py already running, for example started from the command line?"""
    if CMD:
        return False
    try:
        if os.name == "nt":
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\").CommandLine"],
                                 capture_output=True, text=True, timeout=15,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        else:
            out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True, timeout=5).stdout
        return "make_manga.py" in out
    except Exception:
        return False

def start(opts):
    if not JOB.get("running") and other_run():
        return False, "A manga is already being drawn from the command line. Wait until it is finished, then press the stamp again."
    with LOCK:
        if JOB.get("running"):
            return False, "A manga is already being drawn."
        pages = max(2, min(5, int(opts.get("pages", 3))))
        args = ["--pages", str(pages)]
        genre = (opts.get("genre") or "").strip()[:60]
        if genre: args += ["--genre", genre]
        mode = opts.get("mode", "eyes")
        if mode == "blind": args.append("--blind")
        elif mode == "builtin": args.append("--offline")
        pics = int(opts.get("pics", 1024))
        if pics in (512, 1024, 1536): args += ["--pics", str(pics)]
        JOB.clear()
        JOB.update(running=True, started=time.time(), log=[], step=0, share=0.0, pages=pages, pics=pics)
    threading.Thread(target=run, args=(args,), daemon=True).start()
    return True, "started"

def job_view():
    with LOCK:
        return {k: v for k, v in JOB.items() if k != "proc"}

# ------------------------------------------------------------------ http
TYPES = {".html": "text/html; charset=utf-8", ".png": "image/png", ".pdf": "application/pdf",
         ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml"}

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(data)

    def file(self, path):
        ext = os.path.splitext(path)[1].lower()
        if ext not in TYPES or not os.path.isfile(path):
            return self.send(404, {"error": "not found"})
        self.send(200, open(path, "rb").read(), TYPES[ext])

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        if path in ("/", "/index.html"):
            return self.file(os.path.join(HERE, "index.html"))
        if path == "/api/library":
            return self.send(200, {"books": library(), "status": status(), "job": job_view()})
        if path == "/api/job":
            return self.send(200, job_view())
        if path.startswith("/files/"):
            rel = os.path.normpath(path[len("/files/"):])
            if rel.split(os.sep)[0] not in ("book", "books") or ".." in rel.split(os.sep):
                return self.send(403, {"error": "not allowed"})
            return self.file(os.path.join(MANGA, rel))
        self.send(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}") if n else {}
        if path == "/api/generate":
            ok, msg = start(body)
            return self.send(200 if ok else 409, {"ok": ok, "message": msg})
        if path == "/api/stop":
            with LOCK:
                p = JOB.get("proc")
                if JOB.get("running") and p:
                    JOB["stopped"] = True; p.terminate()
            return self.send(200, {"ok": True})
        self.send(404, {"error": "not found"})

if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Kuroko library: http://127.0.0.1:{PORT}  (Ctrl+C to stop)")
    try: srv.serve_forever()
    except KeyboardInterrupt: pass
