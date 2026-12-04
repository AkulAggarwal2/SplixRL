"""Split the 22 x 28 in poster into 9 letter-size sheets (3 across, 3 down) to print and join.

    python docs/poster/make_tiles.py        # writes docs/poster/poster_tiles.pdf

It renders poster.html at 300 dpi with Chrome and gives every sheet a full 8.5 x 11 in
window onto the poster, picture right to the paper's edge, with nothing else printed on it:
no labels, no lines. Only the last column and the last row run past the poster's edge,
and that part is left blank to cut off.

Sheet 1 starts exactly at the poster's top left corner, the rest of the left column starts
at the poster's left edge, and the rest of the top row at its top edge, so the only blank
space is past the poster's right and bottom edges, on the last column and row.

Most printers leave a blank strip of up to about 0.3 in around the page. Neighbouring
windows therefore overlap: each sheet starts 2 * MARGIN + OVERLAP before the previous one's
paper ends, so even with MARGIN of every edge unprinted, the printed parts still overlap by
OVERLAP and the same picture shows on both sides of each join to line them up by. On the
poster's outer edges such a printer drops that strip of the dark background.

Sheets are in reading order (page 1 is the top left, page 3 the top right, page 9 the
bottom right). Lay them down in that order, each on top of the ones before. Cut only the
blank strip off a sheet's top edge (if a sheet is above it) and left edge (if a sheet is to
its left), match the picture to the sheets below, and stick it down. The blank strips on
the other edges end up underneath. Finally cut off the blank part on the right and bottom.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DPI = 300
POSTER_W, POSTER_H = 22, 28  # inches
PAGE_W, PAGE_H = 8.5, 11
COLS, ROWS = 3, 3
MARGIN = 0.3  # blank strip a printer may leave on each edge of the page
OVERLAP = 0.2  # how much the printed parts of neighbouring sheets overlap, even with MARGIN unprinted
STEP_X = PAGE_W - 2 * MARGIN - OVERLAP  # 7.7 in between neighbouring sheets
STEP_Y = PAGE_H - 2 * MARGIN - OVERLAP  # 10.2 in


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


def sheet(poster: Image.Image, r: int, c: int) -> Image.Image:
    """The page-sized window onto the poster for row r, column c. Sheet 1's top left corner is
    the poster's top left corner."""
    x, y = c * STEP_X, r * STEP_Y
    page = Image.new("RGB", (px(PAGE_W), px(PAGE_H)), "white")
    page.paste(poster, (-px(x), -px(y)))  # PIL clips whatever falls outside the page
    return page


def main() -> None:
    # the last sheets' printed parts must reach the poster's far edges
    assert (COLS - 1) * STEP_X + PAGE_W - MARGIN >= POSTER_W
    assert (ROWS - 1) * STEP_Y + PAGE_H - MARGIN >= POSTER_H
    with tempfile.TemporaryDirectory() as tmp:
        poster = render_poster(Path(tmp) / "poster300.png")
    pages = [sheet(poster, r, c) for r in range(ROWS) for c in range(COLS)]
    out = HERE / "poster_tiles.pdf"
    pages[0].save(out, save_all=True, append_images=pages[1:], resolution=DPI, quality=92)
    print("wrote", out, f"({len(pages)} letter pages)")


if __name__ == "__main__":
    main()
