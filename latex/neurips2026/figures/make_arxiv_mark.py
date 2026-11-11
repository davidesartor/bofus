# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "cairosvg>=2.9.1",
# ]
# ///
"""Convert the haloed arXiv logomark to the PDF the poster's QR code uses."""

import cairosvg

SRC = "figures/arxiv-mark-halo.svg"
OUT = "figures/arxiv-mark.pdf"

if __name__ == "__main__":
    cairosvg.svg2pdf(url=SRC, write_to=OUT)
