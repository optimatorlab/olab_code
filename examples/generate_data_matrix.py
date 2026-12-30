"""
Minimal example: generate a printable square Data Matrix tag with
olab_camera.generateDataMatrix(), for use with camera.addDataMatrix() (see the
Data Matrix section of packages/olab_camera/docs/usage_guide.md).

Needs Python 3.11+ and the datamatrix extra (zxing-cpp has no Python 3.10 wheel).

Setup (run once, from the repo root):
    python3 -m venv venv
    source venv/bin/activate
    pip install -e packages/olab_utils -e "packages/olab_camera[datamatrix]"

Run:
cd ~/Projects/olab_code
source venv/bin/activate

cd examples
python3 generate_data_matrix.py
"""

import numpy as np

import olab_camera

PAYLOAD = 'BIN-A03-SHELF-07'
SIZE = 0.05                  # 50 mm: the whole saved file, white quiet zone included
QUIET_ZONE_MODULES = 2
DPI = 300

(img, dpiEffective) = olab_camera.generateDataMatrix(
    PAYLOAD, SIZE, dpi=DPI, quiet_zone_modules=QUIET_ZONE_MODULES, outputFile='data_matrix_tag.png')

# The black symbol alone (what findTagPoses() needs as its tag size) is the bounding box of the dark pixels.
(ys, xs) = np.where(img < 128)
symbolMetres = (xs.max() - xs.min() + 1) / dpiEffective * 0.0254

print(f"Wrote data_matrix_tag.png: {img.shape[1]}x{img.shape[0]} px, file DPI {dpiEffective:.2f} "
      f"(requested {DPI}) = {img.shape[1] / dpiEffective * 25.4:.1f} mm square")
print(f"Printed black symbol: {symbolMetres * 1000:.1f} mm -- use {symbolMetres:.4f} as the tag size for pose")

print(
    "\n"
    "IMPORTANT when printing:\n"
    "  - Print at ACTUAL SIZE / 100% scale -- turn off any 'fit to page' or\n"
    "    'scale to fit' option. The file's DPI is real metadata, but a print\n"
    "    dialog's fit-to-page ignores it and resamples anyway.\n"
    "  - Measure the black symbol (not the white margin) with a ruler; if it differs\n"
    "    from the value above, use your measured value as the tag size for pose.\n"
    "  - Keep the white margin clear and the tag flat, matte and high contrast.\n"
    "\n"
    "Then detect (camera is a started olab_camera Camera):\n"
    "  camera.addDataMatrix(idName='bins', postFunction=cb)")
