"""Erase the grey (non-benchmark) titles from the VLSE mosaic, keeping the maroon ones; drop the emptied second title line."""

import sys

import numpy as np
from PIL import Image

TITLE_BAND = (0, 40)  # pixel rows of the first title line (maroon + grey titles)
SECOND_TITLES = (258, 306)  # pixel rows of the second title line (all grey)

src, dst = sys.argv[1:3]
rgba = np.asarray(Image.open(src).convert("RGBA")).astype(float)
rgb, alpha = rgba[..., :3], rgba[..., 3]

# title bands hold only text: erase what isn't maroon (saturated) there
saturation = rgb.max(-1) - rgb.min(-1)
band = np.zeros(alpha.shape, bool)
band[slice(*TITLE_BAND)] = True
rgba[band & (saturation < 60), 3] = 0
rgba = np.delete(rgba, np.arange(*SECOND_TITLES), axis=0)
Image.fromarray(rgba.astype(np.uint8)).save(dst)
