"""Generate assets/jarvis.png (tray) and assets/jarvis.ico (exe) — an arc-reactor glyph. Run: python scripts/make_icon.py"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

S = 256
ASSETS = Path(__file__).resolve().parent.parent / "assets"


def draw() -> Image.Image:
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    g = ImageDraw.Draw(glow)
    g.ellipse((40, 40, 216, 216), fill=(0, 229, 255, 150))
    img.alpha_composite(glow.filter(ImageFilter.GaussianBlur(26)))
    d = ImageDraw.Draw(img)
    d.ellipse((8, 8, 248, 248), fill=(2, 10, 20, 255), outline=(0, 229, 255, 255), width=6)
    for start in (20, 140, 260):
        d.arc((30, 30, 226, 226), start, start + 80, fill=(0, 229, 255, 255), width=14)
    for i in range(12):
        d.arc((62, 62, 194, 194), i * 30 + 4, i * 30 + 22, fill=(0, 200, 230, 255), width=12)
    d.ellipse((92, 92, 164, 164), fill=(210, 252, 255, 255), outline=(0, 229, 255, 255), width=5)
    return img


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    icon = draw()
    icon.save(ASSETS / "jarvis.png")
    icon.save(ASSETS / "jarvis.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("Wrote", ASSETS / "jarvis.png", "and", ASSETS / "jarvis.ico")
