# Changelog

All notable changes to `olab-camera` are documented here. Format loosely
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- ChArUco calibration: `addCalibrate(board='charuco', squares=, square_length=,
  marker_length=, dictionary='DICT_5X5_100', legacy_pattern=False)`. Same
  callbacks and result as the checkerboard, which stays the default; partial
  board views count (6+ corners per accepted frame). Invalid board arguments
  make `addCalibrate()` return `False`. Needs the `olab-utils` release that
  adds `decorateCharucoCalibrate()` (overlay of markers and corners).
- `generateCharucoBoard()` renders a printable board PNG with its configuration in
  the margin; sizes describe the whole file (see `docs/usage_guide.md`).
- Data Matrix: `Camera.addDataMatrix()` (like `addQR()`; results in
  `camera.datamatrix[idName]`, corners in the symbol's own frame so pose from
  `findTagPoses()` tracks orientation) and `generateDataMatrix()` (printable square
  symbol PNG; `size` is the whole file). New optional `datamatrix` extra
  (`zxing-cpp>=3.2.3`, Python 3.11+ only; there is no 3.10 wheel). Square symbols only;
  tested on synthetic renders, not yet on hardware.

## [0.2.0] - 2026-12-20

Details in `docs/usage_guide.md`.

### Added

- `getFrameAndMeta()` on every camera class (moved from `CameraOpenMV`, keys
  unchanged) with new `sensor_time`/`time_source` keys; `getFrameCopyAndMeta()`.
- `CameraPi2` reads frames with `capture_request()`: image and libcamera
  `SensorTimestamp` from the same request, released immediately.
- ArUco results carry `frame_meta`.
- `CameraPi2` `sensorMode` (constructor, `start()`, `changeResolutionFramerate()`)
  and `getSensorInfo()` (`None` on other classes).
- Calibration callback kwargs `rms`, `images_used`, `images_collected`,
  `coverage`, `sensor_model`, `sensor_mode`, `reason`, passed only to callbacks
  that accept them. Outlier views are dropped and the camera recalibrated once.
- `addCalibrate(progressFunction=...)`: called at start and after each capture
  attempt with `count`, `num_images`, `board_found`, `seconds_until_timeout`,
  `state` (only the kwargs the callback accepts).
- `Camera.stopCalibrate(idName='default')`; returns `True` if the stop was
  accepted (the run then ends `'stopped'`), `False` if none was running.
- `addCalibrate()` returns `True` when the run starts, `False` when refused
  (one already running) or it fails to start (previously always `None`).

### Fixed

- Stopping only the calibration was reported as `'timeout'`; now `'stopped'`
  (plus new `'camera_off'`/`'error'`). Callback exceptions are logged.
- Stopping a calibration waited out the rest of `secBetweenImages` (default
  3 s); the wait between images now ends as soon as the run is stopped.
- `colorOption='gray'` used `COLOR_RGB2GRAY` on BGR frames; now `COLOR_BGR2GRAY`
  (affects ArUco, calibration, and `takePhotoLocal`/`recordVideoLocal` gray output).
- `addAruco()`/`addCalibrate()` docstrings (no undistortion; timeout counts from
  the last accepted image).

## [0.1.1] - 2026-10-27

### Fixed

- `Camera.addFaceDetect()`, `addBarcode()`, `addCalibrate()`, `addROI()`,
  `addTimelapse()` and `addUltralytics()` now refuse a second call for the
  same `idName` while that feature's thread is still active (logging an
  error, like `addAruco()`/`addQR()`), instead of silently replacing the
  entry. Previously the first thread (and its overlay, where the feature
  has one) kept running with nothing pointing to them, so `stop()` could
  never remove them -- e.g. pressing a "set face detection" button twice
  left an undeletable box on the stream, and a second `addTimelapse()`
  during its start delay left the first one taking photos forever.
  Calling `add*()` again after `stop()`, after the feature finished by
  itself (calibration done/timeout, timelapse time limit), or after a
  failed construction (e.g. `addROI()` with a bad `roiBB`) is accepted and
  replaces the old entry; a failed construction's stray overlay is removed.
- A feature's `isThreadActive` is now `True` as soon as `start()` launches
  its thread (previously only once the thread had run its first line, and
  for `addTimelapse()` only after `delayStartSec`). This applies to
  `addAruco()`/`addQR()` too. As a result a `stop()` issued right after
  `add*()`, during a timelapse's start delay, or during a calibration's
  wait between images now takes effect instead of being overwritten.

## [0.1.0] - 2026-10-06

First PyPI release. Camera capture, local recording, and network
streaming (MJPEG/WebSocket/WebRTC) for lab robotics projects, plus ArUco,
barcode/QR, face-detection, and YOLO computer-vision helpers.

Depends on `opencv-python` (not `opencv-contrib-python`) and
`olab-utils>=0.2.0`, closing #70: the `[yolo]`/`[tracking]`/`[rfdetr]`/`[all]`
extras no longer pull in a second, conflicting `cv2` distribution.
`Camera.addROI()`'s classic object trackers other than `'MIL'` (any case)
still require `opencv-contrib-python` to be installed separately -- a
request for an unavailable tracker now logs one clear error naming the
missing dependency instead of crashing or silently breaking later frame
decorations.

`pyzbar` is an opt-in `barcode` extra, not a base dependency: it also needs
the ZBar system library (`libzbar0` on Linux/Raspberry Pi, `brew install
zbar` on macOS), which pip can't install. `addBarcode()` and
`addQR(decoder='pyzbar')` need `pip install "olab-camera[barcode]"` plus that
library; without them they log one clear error and start nothing (#72).
`addQR()`'s default `decoder='cv2'` needs neither.
