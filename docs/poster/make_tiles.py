"""Split the 22 x 28 in poster into 9 letter-size sheets (3 across, 3 down) to print and join.

    python docs/poster/make_tiles.py        # writes docs/poster/poster_tiles.pdf

It renders poster.html at 300 dpi with Chrome, then gives each sheet one ninth of the
poster (7.33 x 9.33 in) plus a 0.3 in strip of the next sheet's picture on its right and
bottom sides wherever another sheet joins. The next sheet is laid over that strip, so a
slightly uneven cut never leaves a gap. Each sheet has:

* the picture itself as the cut line (cut off the white border; the picture starts and
  ends exactly where the piece does, except for the overlap strips),
* a dashed line where its piece ends and the overlap strip starts (the next sheet's edge
  goes on this line),
* a label with its row and column, a map of the 3 x 3 layout with this sheet filled in,
  and a 1 inch bar to check it printed at actual size.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DPI = 300
POSTER_W, POSTER_H = 22, 28  # inches
COLS, ROWS = 3, 3
OVERLAP = 0.3  # inches of the neighbouring piece printed on the right and bottom
PAGE_W, PAGE_H = 8.5, 11
LEFT, TOP = 0.45, 0.85  # where each sheet's own piece starts on the paper
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


def px(inches: float) -> int:
    return round(inches * DPI)


def render_poster(out: Path) -> Image.Image:
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                    f"--window-size={POSTER_W * 96},{POSTER_H * 96}", f"--force-device-scale-factor={DPI / 96}",
                    f"--screenshot={out}", (HERE / "poster.html").as_uri()], check=True, capture_output=True)
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(out).convert("RGB")
    assert im.size == (px(POSTER_W), px(POSTER_H)), im.size
    return im


def dashed(d: ImageDraw.ImageDraw, a, b, colour, width=3, dash=24, gap=16):
    (x0, y0), (x1, y1) = a, b
    length = max(abs(x1 - x0), abs(y1 - y0))
    t = 0
    while t < length:
        e = min(t + dash, length)
        f0, f1 = t / length, e / length
        d.line([(x0 + (x1 - x0) * f0, y0 + (y1 - y0) * f0), (x0 + (x1 - x0) * f1, y0 + (y1 - y0) * f1)],
               fill=colour, width=width)
        t = e + gap


def sheet(poster: Image.Image, r: int, c: int) -> Image.Image:
    tw, th = POSTER_W / COLS, POSTER_H / ROWS
    right = OVERLAP if c < COLS - 1 else 0
    below = OVERLAP if r < ROWS - 1 else 0
    box = (px(c * tw), px(r * th), px((c + 1) * tw + right), px((r + 1) * th + below))
    page = Image.new("RGB", (px(PAGE_W), px(PAGE_H)), "white")
    page.paste(poster.crop(box), (px(LEFT), px(TOP)))
    d = ImageDraw.Draw(page)
    ink = (0, 0, 0)
    x0, y0 = px(LEFT), px(TOP)
    x1, y1 = px(LEFT + tw), px(TOP + th)  # this sheet's own piece

    # where its own piece ends and the overlap strip starts
    if right:
        dashed(d, (x1, y0), (x1, y1 + px(below)), (255, 255, 255))
    if below:
        dashed(d, (x0, y1), (x1 + px(right), y1), (255, 255, 255))

    # label, map and 1 inch bar in the top margin
    n = r * COLS + c + 1
    big, small = ImageFont.truetype(BOLD, 44), ImageFont.truetype(FONT, 38)
    d.text((x0, px(0.22)), f"SplixRL poster   sheet {n} of {COLS * ROWS}   row {r + 1}, column {c + 1}", font=big, fill=ink)
    strip = [side for side, keep in (("right", right), ("bottom", below)) if keep]
    lines = ["Cut off the white border right at the edge of the picture."]
    if strip:
        lines = [f"Cut off the white border, but keep the strip past the dashed line on the {' and '.join(strip)}.",
                 "The next sheet goes over that strip, with its edge on the dashed line."]
    for i, line in enumerate(lines):
        d.text((x0, px(0.42) + i * 46), line, font=small, fill=(60, 60, 60))
    # map of the layout
    cell, gx, gy = 34, px(PAGE_W - 0.45) - COLS * 34, px(0.2)
    for rr in range(ROWS):
        for cc in range(COLS):
            box = (gx + cc * cell, gy + rr * cell, gx + (cc + 1) * cell - 4, gy + (rr + 1) * cell - 4)
            d.rectangle(box, fill=(200, 48, 46) if (rr, cc) == (r, c) else (220, 220, 220))
    # 1 inch bar under the piece
    by = y1 + px(below) + px(0.3)
    if by + 40 < px(PAGE_H - 0.25):
        d.line([(x0, by), (x0 + px(1), by)], fill=ink, width=6)
        d.text((x0 + px(1) + 20, by - 18), "This bar should measure 1 inch. If not, print at 100% (actual size).", font=small, fill=(60, 60, 60))
    return page


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        poster = render_poster(Path(tmp) / "poster300.png")
    pages = [sheet(poster, r, c) for r in range(ROWS) for c in range(COLS)]
    out = HERE / "poster_tiles.pdf"
    pages[0].save(out, save_all=True, append_images=pages[1:], resolution=DPI, quality=92)
    print("wrote", out, f"({len(pages)} letter pages)")


if __name__ == "__main__":
    main()
