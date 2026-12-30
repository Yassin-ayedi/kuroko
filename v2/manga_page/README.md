# Manga made with Kuroko

## The example: *The New Kid*

**The New Kid** ([PDF](../../assets/the_new_kid/the_new_kid.pdf)) is the showcase: a cover and 5 pages.
The 35 clearest of 832 pictures were picked by hand and put in order, and the story and lettering
were written by hand. Use it whenever you show what Kuroko can do.

- **Rebuild it:** `python manga.py` writes the pages and PDF to `book/`. It uses the 35 pictures saved in `new_kid_pics.npz`, so no GPU is needed; story and picture choices are in `story.py`.
- **Change it:** edit a line of dialogue or swap a picture in `story.py`, then run `python manga.py` again.

## The library app

A small app on this laptop to read every manga and make new ones with a button.

- **Open it:** double-click `library/Open Kuroko library.bat`, or run `python library/server.py` and open
  http://127.0.0.1:8770. It only listens on this computer.
- **Read:** click a book. Use the arrow keys or click the right or left half of the page; Esc closes.
- **Make a new manga:** press the red stamp, choose the pages, the kind of story and how many pictures,
  and press the stamp again. You can close the slip and keep reading; the shelf updates when it's ready.
- **One at a time:** it won't start while another manga is being drawn, even one started from the command line.
- **Already on the shelf:** *The New Kid* (`book/`) and three automatic mangas (`books/seed0`, `seed1`, `seed2353`)
  come with the repo: their pages, PDF, `story.json` and `used_pictures.png`. New mangas you make are kept
  out of git (`books/` is in `.gitignore`), so nothing you draw is published unless you add it yourself.

![The Kuroko library](../../assets/library/library_shelf.png)

## Automatic manga maker

The automatic maker below gives rougher results than *The New Kid*: pictures and lines are chosen by
small local models, not by hand.

One command makes a short manga (a cover plus 2–5 pages, as PNGs and one PDF). Everything runs on this laptop for free.

```
python make_manga.py
```

It works **pictures first, story second**:

1. **Draws pictures:** Kuroko draws 1024 pictures on the GPU (about 15 minutes on the RTX 3050).
2. **Keeps the clear ones:** an anime-face detector (`models/lbpcascade_animeface.xml`, MIT licence) keeps pictures with a readable face, and very busy or nearly blank pictures are dropped. About half of the kept pictures are clean, against roughly 1 in 10 overall.
3. **Lays out the pages:** the best pictures go into the panels, and the cover gets the biggest, clearest face.
4. **Describes every panel:** a local vision model (`qwen2.5vl:3b` in Ollama) looks at each panel's main face and says who it is and the expression, for example "surprised boy" or "happy girl". The face detector says whether there's a second person.
5. **Chooses the speakers:** the code picks who speaks in each panel from that description: a boy's face → a boy character.
6. **Writes the lines:** a local story model (`qwen3:4b-instruct` in Ollama) writes a plot, then one line for each panel that fits its face (a surprised face gets a surprised line).
7. **Letters the pages:** the bubble goes where the picture is emptiest, away from the face, with its tail pointing at the face. The pages and a PDF are saved in `books/seed<N>/`.

Steps 4–6 take about 1–2 minutes. If the vision model is missing, the story is written without looking at the pictures. If Ollama isn't running at all, a built-in story is used.

### Options

| Command | What it does |
|---|---|
| `python make_manga.py --pages 4` | 4 story pages (2–5) |
| `python make_manga.py --genre "cooking contest"` | Choose the genre (random by default) |
| `python make_manga.py --seed 7` | Same seed, same pictures. Cached pictures and story are reused. |
| `python make_manga.py --seed 7 --skip 12,40` | Replace pictures 12 and 40 and keep everything else. Skips are remembered in `skipped.txt`. |
| `python make_manga.py --seed 7 --new-story` | Pick the pictures again and write a new story |
| `python make_manga.py --blind` | Story written without looking at the pictures (faster, but lines won't fit the faces) |
| `python make_manga.py --offline` | Built-in story, no language model |

**Replaced pictures:** a replacement keeps the old picture's line, which was written for the old face. If it doesn't fit, edit that line in `story.json`, or run `--new-story`.

**Editing by hand:** change `books/seed<N>/story.json`, then run the same command again; the saved story is reused. Each panel there also shows what the vision model saw (`"seen"`).

### Before you share a manga

- **Check `used_pictures.png`:** the model was trained on real manga and can sometimes draw something unsuitable, and nothing in this script can detect that. Replace any bad picture with `--skip`.
- **Expect the vision model to misread pictures:** at 128 px it's right maybe half the time; it may call a boy a girl or miss the expression. Lines fit the pictures better than when written blind, but not perfectly.
- **Expect characters to change looks:** the same character looks different from panel to panel, because the model can't draw the same person twice.
- **Expect a simple story:** a 4B model writes simple, sometimes odd stories. For a better one, edit `story.json` or write it yourself, as for "The New Kid" (`story.py` + `manga.py`).
