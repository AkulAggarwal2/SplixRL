import subprocess
import tempfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DPI = 300
POSTER_W, POSTER_H = 22, 28
PAGE_W, PAGE_H = 8.5, 11
COLS, ROWS = 3, 3
MARGIN = 0.3
OVERLAP = 0.2
STEP_X = PAGE_W - 2 * MARGIN - OVERLAP
STEP_Y = PAGE_H - 2 * MARGIN - OVERLAP


def px(inches):
    return round(inches * DPI)


def render_poster(out):
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                    f"--window-size={POSTER_W * 96},{POSTER_H * 96}", f"--force-device-scale-factor={DPI / 96}",
                    f"--screenshot={out}", (HERE / "poster.html").as_uri()], check=True, capture_output=True)
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(out).convert("RGB")
    assert im.size == (px(POSTER_W), px(POSTER_H)), im.size
    return im


def sheet(poster, r, c):
    x, y = c * STEP_X, r * STEP_Y
    page = Image.new("RGB", (px(PAGE_W), px(PAGE_H)), "white")
    page.paste(poster, (-px(x), -px(y)))
    return page


def main():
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
