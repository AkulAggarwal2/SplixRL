"""Split the 22 x 28 in poster into 9 letter-size sheets (3 across, 3 down) to print and join.

    python docs/poster/make_tiles.py        # writes docs/poster/poster_tiles.pdf

It renders poster.html at 300 dpi with Chrome, then gives each sheet one ninth of the
poster (7.33 x 9.33 in) plus a 0.3 in strip of the next sheet's picture on its right and
bottom wherever another sheet joins.

The sheets are laid down in number order, each on top of the ones before, so only the
edges that lie on top of another sheet are cut: a sheet's top edge if there is a sheet
above it, and its left edge if there is a sheet to its left. That is 12 straight cuts in
all, and sheet 1 needs none. Every other edge is left as printed. Its white margin is
either covered by the next sheet or, on the outside of the poster, forms an even white
frame (FRAME inches wide on every side).

So nothing printed shows on the finished poster, each sheet's label (its number, what to
cut, where it goes, a map of the layout and a 1 inch bar to check the print scale) is in a
margin that is covered (the bottom margin, for the first two rows) or cut off (the top
margin, for the last row). A dashed line on each strip shows where the next sheet's cut
edge goes.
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
FRAME = 0.35  # white margin left on the outside edges of the poster, the same on every side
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
    # outside edges of the poster sit FRAME from the paper's edge; the last column and row are pushed to the far side
    left = FRAME if c < COLS - 1 else PAGE_W - FRAME - tw
    top = FRAME if r < ROWS - 1 else PAGE_H - FRAME - th
    page = Image.new("RGB", (px(PAGE_W), px(PAGE_H)), "white")
    page.paste(poster.crop(box), (px(left), px(top)))
    d = ImageDraw.Draw(page)
    ink, grey = (0, 0, 0), (60, 60, 60)
    x0, y0 = px(left), px(top)
    x1, y1 = px(left + tw), px(top + th)  # this sheet's own piece

    # where its own piece ends and the overlap strip starts: the next sheet's cut edge goes here
    if right:
        dashed(d, (x1, y0), (x1, y1 + px(below)), (255, 255, 255))
    if below:
        dashed(d, (x0, y1), (x1 + px(right), y1), (255, 255, 255))

    # the label goes where it never shows: the bottom margin is covered by the next row,
    # and the last row's top margin is cut off
    n = r * COLS + c + 1
    ly = y1 + px(below) + px(0.1) if r < ROWS - 1 else px(0.3)
    big, small = ImageFont.truetype(BOLD, 44), ImageFont.truetype(FONT, 36)
    lx = px(0.45)
    d.text((lx, ly), f"SplixRL poster   sheet {n} of {COLS * ROWS}   row {r + 1}, column {c + 1}", font=big, fill=ink)
    cuts = [side for side, keep in (("top", r > 0), ("left", c > 0)) if keep]
    if cuts:
        lines = [f"Cut along the {' and '.join(cuts)} edge{'s' if len(cuts) > 1 else ''} of the picture only. Leave the other edges as printed."]
        under = ([f"sheet {n - 1}'s right strip"] if c else []) + ([f"sheet {n - COLS}'s bottom strip"] if r else [])
        lines.append(f"Lay it over {' and '.join(under)}, with the cut edge{'s' if len(cuts) > 1 else ''} on the dashed line{'s' if len(cuts) > 1 else ''}.")
    else:
        lines = ["No cutting. Lay this sheet down first.", "The other sheets go on top of it in number order."]
    for i, line in enumerate(lines):
        d.text((lx, ly + 54 + i * 40), line, font=small, fill=grey)
    by = ly + 54 + len(lines) * 40 + 28
    d.line([(lx, by), (lx + px(1), by)], fill=ink, width=6)
    d.text((lx + px(1) + 20, by - 20), "This bar should measure 1 inch. If not, print at 100% (actual size).", font=small, fill=grey)
    # map of the layout, this sheet in red
    cell = 34
    gx, gy = px(PAGE_W - 0.45) - COLS * cell, ly + 4
    for rr in range(ROWS):
        for cc in range(COLS):
            cbox = (gx + cc * cell, gy + rr * cell, gx + (cc + 1) * cell - 4, gy + (rr + 1) * cell - 4)
            d.rectangle(cbox, fill=(200, 48, 46) if (rr, cc) == (r, c) else (220, 220, 220))
    assert by + 30 < (px(PAGE_H - 0.2) if r < ROWS - 1 else y0), (r, c)  # label fits in its margin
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
