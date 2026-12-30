"""Printable Data Matrix tag generator, for `Camera.addDataMatrix()` (needs the `datamatrix` extra).

Lengths are in metres, as elsewhere in olab_camera. See the Data Matrix section of docs/usage_guide.md.
"""

import math
import numbers
import os

import numpy as np

_INCH_M = 0.0254
_SAVE_EXTENSIONS = ('.png', '.tif', '.tiff', '.bmp')		# lossless only


def generateDataMatrix(payload, size, dpi=300, quiet_zone_modules=2, outputFile=None):
	"""Render a printable SQUARE Data Matrix tag; returns `(img, dpi_effective)`.

	`img` is a grayscale uint8 array (0 = dark module): the symbol surrounded by a white
	quiet zone of `quiet_zone_modules` modules on every side. `size` (metres) is the side
	of the WHOLE saved file, quiet zone included, as a print tool scales it. `dpi` never
	changes that size: each module is a whole number of pixels, round(size / 0.0254 * dpi
	/ total_modules) of them, and the file's DPI is then set to `dpi_effective` (a little
	different from `dpi`, most for coarse symbols or low dpi) so that pixels / dpi_effective
	is exactly `size`. Print at actual size / 100% (no "fit to page").

	The printed black symbol is smaller than `size` by the quiet zone: its side is
	size * n / (n + 2 * quiet_zone_modules) for an n x n symbol. That symbol side (measure it
	with a ruler after printing) is the tag length for pose, not `size`.

	Only square symbols are produced: zxing-cpp is asked for a square symbol, and a payload
	it still encodes as a rectangle (or cannot encode) raises ValueError. The symbol's solid
	L-shaped finder is at its bottom-left in the image.

	payload -- non-empty str. outputFile -- optional path ending in .png/.tif/.tiff/.bmp
	(lossless), saved with dpi_effective as the file's DPI metadata.
	"""
	if (not isinstance(payload, str)) or (not payload):
		raise ValueError(f'payload must be a non-empty string, got {payload!r}')
	if (not isinstance(size, numbers.Real)) or isinstance(size, (bool, np.bool_)) or (not math.isfinite(size)) or (size <= 0):
		raise ValueError(f'size must be a positive number of metres, got {size!r}')
	if (not isinstance(dpi, numbers.Real)) or isinstance(dpi, (bool, np.bool_)) or (not math.isfinite(dpi)) or (dpi <= 0):
		raise ValueError(f'dpi must be a positive number, got {dpi!r}')
	if (not isinstance(quiet_zone_modules, numbers.Integral)) or isinstance(quiet_zone_modules, (bool, np.bool_)) or (quiet_zone_modules < 1):
		raise ValueError(f'quiet_zone_modules must be an integer of at least 1, got {quiet_zone_modules!r}')
	if (outputFile is not None) and (os.path.splitext(str(outputFile))[1].lower() not in _SAVE_EXTENSIONS):
		raise ValueError(f'outputFile must end in one of {_SAVE_EXTENSIONS} (lossless), got {outputFile!r}')

	try:
		import zxingcpp		# lazy: optional `datamatrix` extra
	except ImportError as e:
		raise ImportError(f'generateDataMatrix needs zxing-cpp ({e}): Python 3.11+ and the olab-camera[datamatrix] extra') from e

	# Plain Python numbers: NumPy scalars would reach Pillow's DPI metadata (TIFF rejects np.float32).
	(size, dpi, quiet) = (float(size), float(dpi), int(quiet_zone_modules))

	try:
		barcode = zxingcpp.create_barcode(payload, zxingcpp.BarcodeFormat.DataMatrix, force_square=True)
	except Exception as e:
		raise ValueError(f'payload cannot be encoded as a square Data Matrix: {e}') from e
	# The quiet zone is drawn below, in whole modules; scale=1 gives one pixel per module.
	modules = np.array(barcode.to_image(scale=1, add_quiet_zones=False), dtype=np.uint8)
	(rows, cols) = modules.shape
	# create_barcode() ignores unknown options silently, so confirm the symbol really is square.
	if (rows != cols):
		raise ValueError(f'payload encodes as a rectangular {rows}x{cols} Data Matrix; only square symbols are supported. Shorten the payload')

	totalModules = rows + 2 * quiet
	sizeIn = size / _INCH_M
	modulePx = round(sizeIn * dpi / totalModules)
	if (modulePx < 1):
		raise ValueError(f'dpi {dpi} is too low to render a {rows}x{rows} symbol with its quiet zone at {size} m; raise dpi or size')
	dpiEff = modulePx * totalModules / sizeIn

	canvas = np.full((totalModules * modulePx, totalModules * modulePx), 255, np.uint8)
	canvas[quiet * modulePx:(quiet + rows) * modulePx, quiet * modulePx:(quiet + rows) * modulePx] = np.kron(modules, np.ones((modulePx, modulePx), np.uint8))

	if (outputFile is not None):
		from PIL import Image		# lazy: Pillow arrives via olab-utils, not olab-camera's own dependencies
		Image.fromarray(canvas).save(str(outputFile), dpi=(dpiEff, dpiEff))
	return (canvas, dpiEff)
