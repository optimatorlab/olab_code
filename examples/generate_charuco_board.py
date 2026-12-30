"""
Minimal example: generate a printable ChArUco board with
olab_camera.generateCharucoBoard(), for use with
camera.addCalibrate(board='charuco', ...) (see the Calibration section of
packages/olab_camera/docs/usage_guide.md).

Setup (run once, from the repo root):
    python3 -m venv venv
    source venv/bin/activate
    pip install -e packages/olab_utils -e packages/olab_camera

Run:
cd ~/Projects/olab_code
source venv/bin/activate

cd examples
python3 generate_charuco_board.py
"""

import olab_camera

# The board. Lengths are metres and describe the PRINTED board; the same
# numbers (and legacy_pattern) go into addCalibrate().
SQUARES = (7, 9)             # (columns, rows) of squares
SQUARE_LENGTH = 0.025        # 25 mm squares
MARKER_LENGTH = 0.018        # 18 mm markers; must be smaller than the square
DICTIONARY = 'DICT_5X5_100'
LEGACY_PATTERN = False       # True only to match a board printed with OpenCV < 4.6.0
DPI = 300
MARGIN = 0.01                # white border on every side, metres

(img, dpiEffective) = olab_camera.generateCharucoBoard(
    SQUARES, SQUARE_LENGTH, MARKER_LENGTH, dictionary=DICTIONARY,
    legacy_pattern=LEGACY_PATTERN, dpi=DPI, margin=MARGIN,
    outputFile='charuco_board.png')

(heightPx, widthPx) = img.shape
print(f"Wrote charuco_board.png: {widthPx}x{heightPx} px, file DPI {dpiEffective:.2f} "
      f"(requested {DPI}) = {widthPx / dpiEffective * 25.4:.1f} x {heightPx / dpiEffective * 25.4:.1f} mm")

print(
    "\n"
    "IMPORTANT when printing:\n"
    "  - Print at ACTUAL SIZE / 100% scale -- turn off any 'fit to page' or\n"
    "    'scale to fit' option. The file's DPI is real metadata, but a print\n"
    "    dialog's fit-to-page ignores it and resamples anyway.\n"
    "  - Measure a printed square (or several in a row) with a ruler: it must\n"
    f"    be {SQUARE_LENGTH * 1000:g} mm. If it is not, use the measured value as square_length\n"
    "    (and scale marker_length by the same factor) in addCalibrate().\n"
    "  - Mount the board flat and rigid; a warped board biases the calibration.\n"
    "\n"
    "Then calibrate (camera is a started olab_camera Camera):\n"
    f"  camera.addCalibrate(board='charuco', squares={SQUARES}, square_length={SQUARE_LENGTH},\n"
    f"                      marker_length={MARKER_LENGTH}, dictionary='{DICTIONARY}',\n"
    f"                      legacy_pattern={LEGACY_PATTERN}, numImages=25, postFunction=cb)")
