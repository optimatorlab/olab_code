"""ChArUco board definition (shared by calibration and printing) and a printable-board generator.

Lengths are in metres, as in `Camera.addCalibrate()`. Used by `Camera.addCalibrate(board='charuco')`
and by `generateCharucoBoard()`; see the Calibration section of docs/usage_guide.md.
"""

import math
import numbers
import os

import cv2
import numpy as np

DEFAULT_DICTIONARY = 'DICT_5X5_100'
DEFAULT_LEGACY_PATTERN = False
_INCH_M = 0.0254
_TEXT_BAND_M = 0.012			# strip directly under the board holding the config text; the bottom margin lies below it
_SAVE_EXTENSIONS = ('.png', '.tif', '.tiff', '.bmp')		# lossless only


def _charucoBoard(squares, square_length, marker_length, dictionary='DICT_5X5_100', legacy_pattern=False):
	"""Validated `cv2.aruco.CharucoBoard`; raises ValueError with a clear message on bad input.

	squares -- (cols, rows) of chessboard squares, each at least 2.
	square_length / marker_length -- metres, 0 < marker_length < square_length.
	dictionary -- name of a predefined ArUco dictionary, e.g. 'DICT_5X5_100'.
	legacy_pattern -- must match how the board was printed: True for boards made by OpenCV
		before 4.6.0 (or by tools that copied it), False for current OpenCV. It only
		changes boards with an even number of rows.
	"""
	try:
		(cols, rows) = squares
		(cols, rows) = (int(cols), int(rows))
	except (TypeError, ValueError):
		raise ValueError(f'squares must be (cols, rows) integers, got {squares!r}')
	if (cols < 2) or (rows < 2) or ((cols, rows) != tuple(squares)):
		raise ValueError(f'squares must be (cols, rows) integers of at least 2, got {squares!r}')
	for (name, val) in (('square_length', square_length), ('marker_length', marker_length)):
		if (not isinstance(val, numbers.Real)) or isinstance(val, (bool, np.bool_)) or (not math.isfinite(val)) or (val <= 0):
			raise ValueError(f'{name} must be a positive number of metres, got {val!r}')
	if (marker_length >= square_length):
		raise ValueError(f'marker_length ({marker_length}) must be smaller than square_length ({square_length})')
	if (not isinstance(dictionary, str)) or (not dictionary.startswith('DICT_')) or (not isinstance(getattr(cv2.aruco, dictionary, None), int)):
		raise ValueError(f'dictionary must be a cv2.aruco DICT_* name such as DICT_5X5_100, got {dictionary!r}')
	if (not isinstance(legacy_pattern, (bool, np.bool_))):
		raise ValueError(f'legacy_pattern must be True or False, got {legacy_pattern!r}')

	arucoDict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
	markersNeeded = (cols * rows) // 2
	if (markersNeeded > arucoDict.bytesList.shape[0]):
		raise ValueError(f'a {cols}x{rows} board needs {markersNeeded} markers; {dictionary} has only {arucoDict.bytesList.shape[0]}')
	board = cv2.aruco.CharucoBoard((cols, rows), float(square_length), float(marker_length), arucoDict)
	board.setLegacyPattern(bool(legacy_pattern))
	return board


def generateCharucoBoard(squares, square_length, marker_length, dictionary='DICT_5X5_100',
						 legacy_pattern=False, dpi=300, margin=0.01, outputFile=None):
	"""Render a printable ChArUco board; returns `(img, dpi_effective)`.

	`img` is a grayscale uint8 array: the board with a white `margin` (metres) on every side;
	the board configuration is written in a 12 mm strip directly under the board, above the
	bottom margin. `square_length` and `marker_length`
	are the physical sizes on the printed page, as the same numbers you pass to
	`addCalibrate(board='charuco', ...)`; `legacy_pattern` must match too.

	Sizes describe the WHOLE saved file as a print tool scales it, so `dpi` never changes the
	stated square size: each square is round(square_length / 0.0254 * dpi) pixels, and the
	file's DPI is then set to `dpi_effective` (up to about 1% from `dpi`; most for small squares at low dpi) so that
	pixels / dpi_effective is exactly square_length per square. The whole file is
	cols*square_length + 2*margin wide and rows*square_length + 2*margin + 0.012 m tall (the text strip).
	Print at actual size / 100% (no "fit to page") and check a square with a ruler.

	outputFile -- optional path ending in .png/.tif/.tiff/.bmp (lossless), saved with
		dpi_effective as the file's DPI metadata.
	"""
	board = _charucoBoard(squares, square_length, marker_length, dictionary, legacy_pattern)
	(cols, rows) = (int(squares[0]), int(squares[1]))
	if (not isinstance(dpi, numbers.Real)) or isinstance(dpi, (bool, np.bool_)) or (not math.isfinite(dpi)) or (dpi <= 0):
		raise ValueError(f'dpi must be a positive number, got {dpi!r}')
	if (not isinstance(margin, numbers.Real)) or isinstance(margin, (bool, np.bool_)) or (not math.isfinite(margin)) or (margin < 0):
		raise ValueError(f'margin must be a non-negative number of metres, got {margin!r}')
	if (outputFile is not None) and (os.path.splitext(str(outputFile))[1].lower() not in _SAVE_EXTENSIONS):
		raise ValueError(f'outputFile must end in one of {_SAVE_EXTENSIONS} (lossless), got {outputFile!r}')

	# Plain Python floats: NumPy scalars would reach Pillow's DPI metadata (TIFF rejects np.float32).
	(square_length, marker_length, dpi, margin) = (float(square_length), float(marker_length), float(dpi), float(margin))
	squareIn = square_length / _INCH_M
	squarePx = round(squareIn * dpi)
	dpiEff = squarePx / squareIn
	# The marker's bits plus its one-bit border must each get at least one pixel.
	markerBits = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)).markerSize + 2
	if (squarePx * marker_length / square_length < markerBits):
		raise ValueError(f'dpi {dpi} is too low to print {marker_length} m markers of {markerBits} bits; raise dpi or the marker size')

	boardImg = board.generateImage((cols * squarePx, rows * squarePx), marginSize=0, borderBits=1)
	assert boardImg.shape == (rows * squarePx, cols * squarePx), boardImg.shape

	marginPx = round(margin / _INCH_M * dpiEff)
	bandPx = round(_TEXT_BAND_M / _INCH_M * dpiEff)
	canvas = np.full((rows * squarePx + 2 * marginPx + bandPx, cols * squarePx + 2 * marginPx), 255, np.uint8)
	canvas[marginPx:marginPx + rows * squarePx, marginPx:marginPx + cols * squarePx] = boardImg

	text = (f'ChArUco {cols}x{rows} sq={square_length:g}m mk={marker_length:g}m '
			f'{dictionary} legacy={bool(legacy_pattern)}')
	font = cv2.FONT_HERSHEY_SIMPLEX
	(w1, h1) = cv2.getTextSize(text, font, 1.0, 1)[0]
	scale = 0.6 * bandPx / h1
	# Shrink until the text, at its own stroke thickness, fits between the side margins.
	availPx = max(1, canvas.shape[1] - 2 * marginPx)
	while True:
		thickness = max(1, round(scale * 2))
		if (cv2.getTextSize(text, font, scale, thickness)[0][0] <= availPx) or (scale < 0.05):
			break
		scale *= 0.95
	y = rows * squarePx + marginPx + bandPx // 2 + round(h1 * scale / 2)
	cv2.putText(canvas, text, (marginPx, y), font, scale, 0, thickness, cv2.LINE_AA)

	if (outputFile is not None):
		from PIL import Image		# lazy: Pillow arrives via olab-utils, not olab-camera's own dependencies
		Image.fromarray(canvas).save(str(outputFile), dpi=(dpiEff, dpiEff))
	return (canvas, dpiEff)
