"""Build ar_wordsearch/t3/font_templates.npz: A-Z drawn in common printed fonts.

OpenCV can only draw its own Hershey fonts, which are thin and have no serifs,
so letters printed in fonts such as Georgia or Courier were matched poorly.
This one-off tool draws each letter with real TrueType fonts and stores the
images. The application itself only loads the .npz file with NumPy; the
drawing library (Pillow) is needed here, never at run time.

    pip install pillow
    python tools/make_font_templates.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIRS = [Path("C:/Windows/Fonts"), Path("/usr/share/fonts"), Path("/Library/Fonts"),
             Path("/System/Library/Fonts")]
# sans, serif and monospace families, regular and bold, as puzzle sheets use them
FONTS = [
    "arial", "arialbd", "verdana", "verdanab", "tahoma", "tahomabd", "calibri", "calibrib",
    "segoeui", "segoeuib", "trebuc", "trebucbd",
    "times", "timesbd", "georgia", "georgiab", "cambriab",
    "cour", "courbd", "consola", "consolab",
]
CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CANVAS = 128
OUT = Path(__file__).resolve().parent.parent / "ar_wordsearch" / "t3" / "font_templates.npz"


def find_font(name: str) -> Path | None:
    for d in FONT_DIRS:
        if not d.exists():
            continue
        for ext in (".ttf", ".TTF"):
            if (d / f"{name}{ext}").exists():
                return d / f"{name}{ext}"
            found = next(d.rglob(f"{name}{ext}"), None)
            if found is not None:
                return found
    return None


def draw(font: ImageFont.FreeTypeFont, ch: str) -> np.ndarray:
    """White letter on black, cropped to its ink and centred on a CANVAS square."""
    big = Image.new("L", (CANVAS * 2, CANVAS * 2), 0)
    ImageDraw.Draw(big).text((CANVAS // 2, CANVAS // 4), ch, fill=255, font=font)
    ink = np.array(big)
    ys, xs = np.nonzero(ink > 0)
    crop = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    out = np.zeros((CANVAS, CANVAS), np.uint8)
    h, w = crop.shape
    y0, x0 = (CANVAS - h) // 2, (CANVAS - w) // 2
    out[y0:y0 + h, x0:x0 + w] = crop
    return out


def main() -> int:
    images, chars, fonts = [], [], []
    for name in FONTS:
        path = find_font(name)
        if path is None:
            print(f"[skip] {name}: not installed")
            continue
        font = ImageFont.truetype(str(path), 96)
        for ch in CHARS:
            images.append(draw(font, ch))
            chars.append(ch)
        fonts.append(name)
        print(f"[ok] {name}")
    if not images:
        print("no fonts found")
        return 1
    np.savez_compressed(OUT, images=np.stack(images), chars=np.array(chars),
                        fonts=np.array(fonts))
    print(f"{len(fonts)} fonts, {len(images)} templates -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
