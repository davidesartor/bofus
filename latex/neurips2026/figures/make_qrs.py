# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy>=2.5.5",
#     "pymupdf>=2.2",
#     "reportlab>=5.1.3",
#     "segno>=1.6.6",
# ]
# ///
"""Dot-style QR codes for the poster, with a hole for a centred logo."""

import numpy as np
import pymupdf
import segno
from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas

MAROON = HexColor("#840028")
PITCH = 10.0
VERSION = 6
MODULES = 17 + 4 * VERSION
DOT = 0.44  # dot radius in modules
# GitHub hole radius in modules: the logo spans 0.28 of the code, its halo 0.95 of the logo
HOLE = 0.5 * 0.28 * 0.95 * MODULES + 0.45
# arXiv mark height as a fraction of the code; keep in step with the arXiv \qrlogo in poster.tex
ARXIV_MARK = "figures/arxiv-mark.pdf"
ARXIV_HEIGHT = 1.1 * 0.28
SAMPLES = 20  # mark pixels per module

def in_disc(i: int, j: int, centre: float) -> bool:
    return (i - centre) ** 2 + (j - centre) ** 2 < HOLE**2


def mark_hole(path: str, height: float):
    """Hole test that clears every dot touching the mark's opaque pixels (its white border included)."""
    page = pymupdf.open(path)[0]
    zoom = height * MODULES * SAMPLES / page.rect.height
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=True)
    alpha = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[..., -1] > 0
    rows, cols = np.nonzero(alpha)

    def in_hole(i: int, j: int, centre: float) -> bool:
        # module centre in mark pixels, the mark centred on the code
        y = (i - centre) * SAMPLES + pix.height / 2
        x = (j - centre) * SAMPLES + pix.width / 2
        return bool(np.any((rows - y) ** 2 + (cols - x) ** 2 < (DOT * SAMPLES) ** 2))

    return in_hole


CODES = {
    "figures/qr-code.pdf": ("https://github.com/davidesartor/bofus/tree/neurips2026", in_disc),
    "figures/qr-arxiv.pdf": ("https://arxiv.org/abs/2610.07417", mark_hole(ARXIV_MARK, ARXIV_HEIGHT)),
}


def is_pattern(i: int, j: int, n: int, align: list[int]) -> bool:
    """Whether module (i, j) belongs to a finder or alignment pattern."""
    for fi, fj in [(0, 0), (0, n - 7), (n - 7, 0)]:
        if fi - 1 <= i <= fi + 7 and fj - 1 <= j <= fj + 7:
            return True
    return any(abs(i - a) <= 2 and abs(j - b) <= 2 for a, b in zip(align, align))


def draw(url: str, path: str, in_hole) -> None:
    qr = segno.make(url, error="h", version=VERSION, boost_error=False)
    grid = [[bool(v) for v in row] for row in qr.matrix]
    n = len(grid)
    align = [n - 7]
    c = canvas.Canvas(path, pagesize=(n * PITCH, n * PITCH))
    c.setFillColor(MAROON)
    c.setStrokeColor(MAROON)

    def y(i: float) -> float:
        return n * PITCH - i

    # data modules as dots, skipping patterns and the logo hole
    centre = (n - 1) / 2
    for i, row in enumerate(grid):
        for j, dark in enumerate(row):
            if not dark or is_pattern(i, j, n, align):
                continue
            if in_hole(i, j, centre):
                continue
            c.circle(
                (j + 0.5) * PITCH, y((i + 0.5) * PITCH), DOT * PITCH, stroke=0, fill=1
            )

    # finders as rounded squares
    c.setLineWidth(PITCH)
    for fi, fj in [(0, 0), (0, n - 7), (n - 7, 0)]:
        x0, y0 = (fj + 0.5) * PITCH, y((fi + 6.5) * PITCH)
        c.roundRect(x0, y0, 6 * PITCH, 6 * PITCH, 1.8 * PITCH, stroke=1, fill=0)
        c.roundRect(
            x0 + 1.5 * PITCH,
            y0 + 1.5 * PITCH,
            3 * PITCH,
            3 * PITCH,
            0.9 * PITCH,
            stroke=0,
            fill=1,
        )

    # alignment pattern as ring and dot
    c.setLineWidth(0.9 * PITCH)
    for a in align:
        cx, cy = (a + 0.5) * PITCH, y((a + 0.5) * PITCH)
        c.circle(cx, cy, 2 * PITCH, stroke=1, fill=0)
        c.circle(cx, cy, 0.6 * PITCH, stroke=0, fill=1)
    c.save()


if __name__ == "__main__":
    for path, (url, in_hole) in CODES.items():
        draw(url, path, in_hole)
