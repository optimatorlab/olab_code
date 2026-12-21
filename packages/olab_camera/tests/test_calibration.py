"""Calibration (`Camera.addCalibrate()` / `_Calibrate`) tests.

Checkerboard images are rendered synthetically through a known pinhole camera
(no hardware): each board pose gives the plane-to-image homography
K [r1 r2 t], and the board texture is warped through it. The real
`_Calibrate` thread is driven by a Camera whose getFrameCopy() hands out
those renders in order.
"""

import collections
import inspect
import math
import threading
import time

import cv2
import numpy as np
import pytest

import olab_utils
from olab_camera.camera import Camera
from olab_camera.cv_features import _Calibrate, _calibrateFromViews, _calibrationCoverage


# ---- synthetic camera and board ------------------------------------------------

W, H = 640, 480
FX, FY, CX, CY = 800.0, 790.0, 325.0, 236.0
K = np.array([[FX, 0.0, CX], [0.0, FY, CY], [0.0, 0.0, 1.0]])
PATTERN = (6, 8)          # inner corners (cols, rows), as addCalibrate() takes it
SQUARE_M = 0.0254
SQ_PX = 30                # texture pixels per square
MARGIN_PX = SQ_PX         # white border around the board

# (rotation vector [rad], board-centre position in camera frame [m])
POSES = [
    ((0.00, 0.00, 0.00), (0.00, 0.00, 0.60)),
    ((0.45, 0.00, 0.00), (0.00, 0.00, 0.65)),
    ((-0.45, 0.00, 0.00), (0.00, 0.00, 0.65)),
    ((0.00, 0.45, 0.00), (0.00, 0.00, 0.65)),
    ((0.00, -0.45, 0.00), (0.00, 0.00, 0.65)),
    ((0.20, 0.25, 0.10), (-0.12, -0.08, 0.70)),
    ((-0.20, 0.25, -0.10), (0.12, -0.08, 0.70)),
    ((0.20, -0.25, 0.05), (-0.12, 0.08, 0.70)),
    ((-0.20, -0.25, -0.05), (0.12, 0.08, 0.70)),
    ((0.30, 0.10, 0.30), (0.00, -0.09, 0.75)),
    ((-0.30, -0.10, -0.30), (0.00, 0.09, 0.75)),
    ((0.10, 0.35, 0.00), (-0.14, 0.00, 0.72)),
    ((0.10, -0.35, 0.00), (0.14, 0.00, 0.72)),
    ((0.35, 0.35, 0.15), (0.05, 0.03, 0.80)),
    ((-0.35, 0.35, -0.15), (-0.05, -0.03, 0.80)),
]


def _board_texture():
    cols, rows = PATTERN[0] + 1, PATTERN[1] + 1     # squares
    tex = np.full((rows * SQ_PX + 2 * MARGIN_PX, cols * SQ_PX + 2 * MARGIN_PX), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                y, x = MARGIN_PX + r * SQ_PX, MARGIN_PX + c * SQ_PX
                tex[y:y + SQ_PX, x:x + SQ_PX] = 0
    return tex


def _render(rvec, centre, tex=None):
    """BGR image of the board at the given pose through K (no distortion)."""
    tex = _board_texture() if tex is None else tex
    (R, _) = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
    # Board metric frame: origin at the first inner corner, x along the pattern's
    # columns, y along its rows (matches _Calibrate's objp).
    boardCentre = np.array([(PATTERN[0] - 1) / 2 * SQUARE_M, (PATTERN[1] - 1) / 2 * SQUARE_M, 0.0])
    t = np.asarray(centre, dtype=np.float64) - R @ boardCentre
    # Texture pixel centres are at integer coordinates, so a square edge sits
    # half a pixel before the first pixel of the next square.
    ox = oy = MARGIN_PX + SQ_PX - 0.5
    s = SQUARE_M / SQ_PX
    texToBoard = np.array([[s, 0.0, -ox * s], [0.0, s, -oy * s], [0.0, 0.0, 1.0]])
    Hmat = K @ np.column_stack((R[:, 0], R[:, 1], t)) @ texToBoard
    gray = cv2.warpPerspective(tex, Hmat, (W, H), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=150)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


@pytest.fixture(scope='module')
def board_frames():
    tex = _board_texture()
    return [_render(rvec, centre, tex) for (rvec, centre) in POSES]


def _detect(frames):
    """Detected (objpoints, imgpoints) exactly as _Calibrate builds them."""
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    objp = np.zeros((1, PATTERN[0] * PATTERN[1], 3), np.float32)
    objp[0, :, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2)
    objp *= SQUARE_M
    objpoints, imgpoints = [], []
    for f in frames:
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        ok, corners = cv2.findChessboardCorners(gray, PATTERN, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            objpoints.append(objp)
            imgpoints.append(cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria))
    return objpoints, imgpoints


@pytest.fixture(scope='module')
def views(board_frames):
    objpoints, imgpoints = _detect(board_frames)
    assert len(objpoints) >= 12, 'synthetic renders should almost all be detected'
    return objpoints, imgpoints


def _assert_intrinsics(mtx):
    assert mtx[0, 0] == pytest.approx(FX, rel=0.01)
    assert mtx[1, 1] == pytest.approx(FY, rel=0.01)
    assert mtx[0, 2] == pytest.approx(CX, abs=3.0)
    assert mtx[1, 2] == pytest.approx(CY, abs=3.0)


# ---- calibration math ----------------------------------------------------------

def test_calibrate_from_views_recovers_known_intrinsics(views):
    objpoints, imgpoints = views
    result = _calibrateFromViews(objpoints, imgpoints, (W, H))
    _assert_intrinsics(result['mtx'])
    assert result['rms'] < 0.3
    assert result['images_used'] == result['images_collected'] == len(objpoints)
    assert result['mean_error'] == pytest.approx(result['total_error'] / len(objpoints))


def test_outlier_view_is_dropped_and_calibration_repeated(views):
    objpoints, imgpoints = (list(v) for v in views)
    bad = 4
    rng = np.random.default_rng(0)
    imgpoints[bad] = (np.asarray(imgpoints[bad]) + rng.normal(0, 6.0, np.shape(imgpoints[bad]))).astype(np.float32)

    result = _calibrateFromViews(objpoints, imgpoints, (W, H))

    assert result['images_used'] == len(objpoints) - 1
    assert result['images_collected'] == len(objpoints)
    # Only the corrupted view can have gone: the final calibration fits well.
    assert result['rms'] < 0.3
    _assert_intrinsics(result['mtx'])


def test_view_over_twice_median_but_under_1px_is_kept(views):
    # Synthetic views reproject to a few hundredths of a pixel, so a view at
    # ~0.5 px is far over 2x the median but under the 1 px floor.
    objpoints, imgpoints = (list(v) for v in views)
    rng = np.random.default_rng(1)
    imgpoints[2] = (np.asarray(imgpoints[2]) + rng.normal(0, 0.4, np.shape(imgpoints[2]))).astype(np.float32)
    result = _calibrateFromViews(objpoints, imgpoints, (W, H))
    assert result['images_used'] == len(objpoints)


def test_outliers_not_dropped_when_too_few_views_would_remain(views):
    objpoints, imgpoints = (list(v[:4]) for v in views)
    rng = np.random.default_rng(2)
    for i in (0, 1):
        imgpoints[i] = (np.asarray(imgpoints[i]) + rng.normal(0, 6.0, np.shape(imgpoints[i]))).astype(np.float32)
    result = _calibrateFromViews(objpoints, imgpoints, (W, H))
    # Dropping both would leave 2 (< 3) views, so nothing is dropped.
    assert result['images_used'] == 4


def test_coverage_cells_and_tilted_views():
    topLeft = [np.array([[[10.0, 10.0]], [[200.0, 150.0]]], np.float32)]
    flat = [np.zeros(3)]
    assert _calibrationCoverage(topLeft, flat, (W, H)) == {'cells': pytest.approx(1 / 9), 'tilted_views': 0}

    # Points in the centre and bottom-right cells (and one exactly on the far edge).
    spread = [np.array([[[320.0, 240.0]], [[639.9, 479.9]], [[640.0, 480.0]]], np.float32)]
    assert _calibrationCoverage(spread, flat, (W, H))['cells'] == pytest.approx(2 / 9)

    everywhere = [np.array([[[x, y]] for x in (50.0, 320.0, 600.0) for y in (50.0, 240.0, 450.0)], np.float32)]
    rvecs = [np.array([math.radians(10), 0, 0]),        # not tilted
             np.array([math.radians(30), 0, 0]),        # tilted about x
             np.array([0, math.radians(-25), 0]),       # tilted about y
             np.array([0, 0, math.radians(80)])]        # in-plane spin only: not tilted
    cov = _calibrationCoverage(everywhere, rvecs, (W, H))
    assert cov == {'cells': 1.0, 'tilted_views': 2}


# ---- the real _Calibrate thread ----------------------------------------------

class _Logger:
    def __init__(self):
        self.calls = []

    def log(self, msgtext, severity=None, **kwargs):
        self.calls.append((msgtext, severity))


class _FrameFeedCamera(Camera):
    """Camera whose getFrameCopy() returns scripted frames in order (last repeats)."""

    def __init__(self, frames, sensorInfo=None, raiseOnFrame=None):
        super().__init__({'res_rows': H, 'res_cols': W, 'fps_target': 30}, logger=_Logger())
        self._frames = list(frames)
        self._i = 0
        self._sensorInfo = sensorInfo
        self._raiseOnFrame = raiseOnFrame
        self.frameDeque.append(self._frames[0])
        self.camOn = True

    def getFrameCopy(self, colorOption=None, resOption=None):
        if (self._raiseOnFrame is not None) and (self._i >= self._raiseOnFrame):
            raise RuntimeError('synthetic capture failure')
        frame = self._frames[min(self._i, len(self._frames) - 1)]
        self._i += 1
        return self._transformFrameCopy(frame, colorOption, resOption)

    def getSensorInfo(self):
        return self._sensorInfo


def _blank():
    return np.full((H, W, 3), 150, np.uint8)


def _run(cam, callback, timeout=30.0, **kwargs):
    """addCalibrate() and wait for the callback; returns the kwargs it got."""
    got, done = {}, threading.Event()

    def cb_proxy(*args, **kw):
        callback(*args, **kw)
        got.update(kw)
        done.set()

    # Present the callback's own signature, so kwarg filtering sees it.
    cb_proxy.__signature__ = inspect.signature(callback)
    params = dict(secBetweenImages=0.01, numImages=len(POSES), timeoutSec=5, pattern_size=PATTERN, square_size=SQUARE_M)
    params.update(kwargs)
    cam.addCalibrate(postFunction=cb_proxy, **params)
    assert done.wait(timeout), 'calibration callback never ran'
    return got


def _wait_until(predicate, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


NEW_KWARGS = {'rms', 'images_used', 'images_collected', 'coverage', 'sensor_model', 'sensor_mode', 'reason'}
OLD_KWARGS = {'success', 'res', 'mtx', 'dist', 'total_error', 'mean_error'}


def test_completed_run_recovers_intrinsics_and_reports_new_kwargs(board_frames):
    sensorInfo = {'model': 'imx219', 'mode': {'size': [1640, 1232], 'bit_depth': 10}}
    cam = _FrameFeedCamera(board_frames, sensorInfo=sensorInfo)
    got = _run(cam, lambda **kw: None, numImages=12)

    assert set(got) == OLD_KWARGS | NEW_KWARGS
    assert got['reason'] == 'completed'
    assert got['success'] is True
    assert got['res'] == f'{W}x{H}'
    _assert_intrinsics(got['mtx'])
    assert got['rms'] < 0.3
    assert got['images_collected'] == 12
    assert got['images_used'] == 12
    assert set(got['coverage']) == {'cells', 'tilted_views'}
    assert got['sensor_model'] == 'imx219'
    assert got['sensor_mode'] == {'size': [1640, 1232], 'bit_depth': 10}
    assert got['mean_error'] > 0

    feature = cam.calibrate['default']
    assert _wait_until(lambda: not feature.isThreadActive)
    result = feature.deque[-1]
    assert result['state'] == 'success' and result['reason'] == 'completed'
    assert result['rms'] == got['rms']
    assert result['images_used'] == 12
    # The run never touches the camera's own intrinsics.
    assert cam.intrinsics == {}


def test_old_fixed_signature_callback_still_works(board_frames):
    calls = []

    def old_callback(success, res, mtx, dist, total_error, mean_error):
        calls.append((success, res, total_error, mean_error))

    cam = _FrameFeedCamera(board_frames)
    got = _run(cam, old_callback, numImages=10)
    assert set(got) == OLD_KWARGS
    assert calls and calls[0][0] is True and calls[0][1] == f'{W}x{H}'
    errors = [m for (m, sev) in cam.logger.calls if sev == olab_utils.SEVERITY_ERROR]
    assert errors == []


def test_callback_naming_some_new_kwargs_gets_only_those(board_frames):
    def cb(success, res, mtx, dist, total_error, mean_error, rms, *, reason):
        pass

    cam = _FrameFeedCamera(board_frames)
    got = _run(cam, cb, numImages=8)
    assert set(got) == OLD_KWARGS | {'rms', 'reason'}
    assert got['reason'] == 'completed'


def test_timeout_when_no_board_for_timeoutSec():
    cam = _FrameFeedCamera([_blank()])
    t0 = time.monotonic()
    got = _run(cam, lambda **kw: None, timeoutSec=0.3)
    assert got['reason'] == 'timeout'
    assert time.monotonic() - t0 >= 0.3
    assert got['success'] is False
    assert (got['mtx'], got['dist'], got['total_error'], got['mean_error']) == ([], [], -1, -1)
    assert got['rms'] is None and got['coverage'] is None
    assert got['images_used'] == 0 and got['images_collected'] == 0
    assert got['sensor_model'] is None and got['sensor_mode'] is None   # non-Pi camera
    assert _wait_until(lambda: cam.calibrate['default'].deque[-1].get('state') == 'timeout')


def test_timeout_counts_from_last_accepted_image(board_frames):
    # A board every 5th frame at 0.05 s per frame: never 0.4 s without a board,
    # though the whole run (~1 s) is much longer than timeoutSec.
    frames = []
    for f in board_frames[:5]:
        frames += [f, _blank(), _blank(), _blank(), _blank()]
    cam = _FrameFeedCamera(frames)
    t0 = time.monotonic()
    got = _run(cam, lambda **kw: None, secBetweenImages=0.05, timeoutSec=0.4, numImages=5)
    assert got['reason'] == 'completed'
    assert got['images_collected'] == 5
    assert time.monotonic() - t0 > 0.4


def test_stopping_the_calibration_is_stopped_not_timeout():
    cam = _FrameFeedCamera([_blank()])
    got = {}
    done = threading.Event()

    def cb(**kw):
        got.update(kw)
        done.set()

    cam.addCalibrate(postFunction=cb, secBetweenImages=0.01, numImages=5, timeoutSec=60, pattern_size=PATTERN)
    time.sleep(0.1)
    assert cam.camOn
    cam.calibrate['default'].stop()
    assert done.wait(5)
    assert got['reason'] == 'stopped'
    assert got['success'] is False
    assert cam.calibrate['default'].deque[-1]['state'] == 'stopped'


def test_camera_off_reason():
    cam = _FrameFeedCamera([_blank()])
    got = {}
    done = threading.Event()

    def cb(**kw):
        got.update(kw)
        done.set()

    cam.addCalibrate(postFunction=cb, secBetweenImages=0.01, numImages=5, timeoutSec=60, pattern_size=PATTERN)
    time.sleep(0.1)
    cam.camOn = False
    assert done.wait(5)
    assert got['reason'] == 'camera_off'
    assert got['success'] is False
    assert cam.calibrate['default'].deque[-1]['state'] == 'camera_off'


def test_error_reason_and_callback_still_called():
    cam = _FrameFeedCamera([_blank()], raiseOnFrame=2)
    got = _run(cam, lambda **kw: None, timeoutSec=60)
    assert got['reason'] == 'error'
    assert got['success'] is False
    assert got['rms'] is None
    assert cam.calibrate['default'].deque[-1]['state'] == 'error'
    assert any('synthetic capture failure' in m for (m, _sev) in cam.logger.calls)


# ---- progressFunction, stopCalibrate(), addCalibrate() return value ---------

PROGRESS_KWARGS = {'count', 'num_images', 'board_found', 'seconds_until_timeout', 'state'}


def _progress_all(calls):
    def cb(**kw):
        calls.append(kw)
    return cb


def _progress_some(calls):
    def cb(count, board_found):
        calls.append({'count': count, 'board_found': board_found})
    return cb


def _progress_none(calls):
    def cb():
        calls.append({})
    return cb


@pytest.mark.parametrize('make_cb,expected_keys', [
    (_progress_all, PROGRESS_KWARGS),
    (_progress_some, {'count', 'board_found'}),
    (_progress_none, set()),
], ids=['kwargs', 'named', 'no_args'])
def test_progress_fires_at_start_and_after_each_attempt(board_frames, make_cb, expected_keys):
    calls = []
    cam = _FrameFeedCamera([board_frames[0], _blank(), board_frames[1]])
    got = _run(cam, lambda **kw: None, numImages=2, timeoutSec=5, progressFunction=make_cb(calls))

    assert got['reason'] == 'completed'
    # Start, then board / no board / board (the completing attempt is reported too).
    assert len(calls) == 4
    assert all(set(c) == expected_keys for c in calls)
    if 'count' in expected_keys:
        assert [(c['count'], c['board_found']) for c in calls] == [(0, False), (1, True), (1, False), (2, True)]
    if expected_keys == PROGRESS_KWARGS:
        assert all(c['num_images'] == 2 and c['state'] == 'running' for c in calls)
        assert calls[0]['seconds_until_timeout'] == pytest.approx(5, abs=0.5)
        assert all(0 <= c['seconds_until_timeout'] <= 5 for c in calls)
    assert not [m for (m, sev) in cam.logger.calls if sev == olab_utils.SEVERITY_ERROR]


def test_raising_progress_callback_does_not_stop_the_run(board_frames):
    def cb(**kw):
        raise ValueError('ui gone')

    cam = _FrameFeedCamera(board_frames)
    got = _run(cam, lambda **kw: None, numImages=3, progressFunction=cb)
    assert got['reason'] == 'completed' and got['success'] is True
    assert any('progressFunction' in m and 'ui gone' in m
               for (m, sev) in cam.logger.calls if sev == olab_utils.SEVERITY_ERROR)


def test_stopCalibrate_and_addCalibrate_return_values():
    cam = _FrameFeedCamera([_blank()])
    assert cam.stopCalibrate() is False                 # nothing ever started

    got, done, progress = {}, threading.Event(), []
    def cb(**kw):
        got.update(kw)
        done.set()

    started = cam.addCalibrate(postFunction=cb, progressFunction=lambda **kw: progress.append(kw),
                               secBetweenImages=30, numImages=5, timeoutSec=60, pattern_size=PATTERN)
    assert started is True
    assert cam.addCalibrate(secBetweenImages=30, pattern_size=PATTERN) is False   # refused while running
    assert any('already running' in m for (m, sev) in cam.logger.calls if sev == olab_utils.SEVERITY_ERROR)
    # One attempt evaluated: the thread is now in (or entering) its 30 s wait.
    assert _wait_until(lambda: len(progress) >= 2)

    t0 = time.monotonic()
    assert cam.stopCalibrate() is True
    assert done.wait(5)
    assert time.monotonic() - t0 < 1.0                  # not the 30 s between images
    assert got['reason'] == 'stopped' and got['success'] is False
    assert got['images_collected'] == 0 and got['mtx'] == []
    assert cam.stopCalibrate() is False                 # already ended

    assert cam.addCalibrate(secBetweenImages=30, timeoutSec=60, pattern_size=PATTERN) is True
    assert cam.stopCalibrate() is True


def test_stop_accepted_from_the_final_progress_call_ends_stopped(board_frames):
    cam = _FrameFeedCamera(board_frames)
    accepted = []

    def progress(count, num_images):
        if count == num_images:
            accepted.append(cam.stopCalibrate())

    got = _run(cam, lambda **kw: None, numImages=2, progressFunction=progress)
    assert accepted == [True]
    assert got['reason'] == 'stopped' and got['success'] is False
    assert got['mtx'] == [] and got['rms'] is None
    assert cam.calibrate['default'].deque[-1]['state'] == 'stopped'


def test_concurrent_addCalibrate_starts_exactly_one_run(monkeypatch):
    import olab_camera.camera as camera_module

    class _SlowStart(_Calibrate):
        def start(self):
            time.sleep(0.05)        # widen the gap between the active check and the start
            return super().start()

    monkeypatch.setattr(camera_module, '_Calibrate', _SlowStart)
    cam = _FrameFeedCamera([_blank()])
    barrier = threading.Barrier(4)
    results = []

    def add():
        barrier.wait()
        results.append(cam.addCalibrate(secBetweenImages=30, timeoutSec=60, pattern_size=PATTERN))

    threads = [threading.Thread(target=add) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert sorted(results) == [False, False, False, True]
    errors = [m for (m, sev) in cam.logger.calls if sev == olab_utils.SEVERITY_ERROR]
    assert sum('already running' in m for m in errors) == 3
    assert cam.stopCalibrate() is True


# ---- stop() keeps a finished run's result -----------------------------------

@pytest.mark.parametrize('state', ['success', 'timeout', 'stopped', 'camera_off', 'error'])
def test_calibration_stop_preserves_terminal_result(state):
    feature = object.__new__(_Calibrate)
    feature.deque = collections.deque([{'state': state, 'resolution': '640x480'}], maxlen=1)
    feature.idName = 'default'
    feature.isThreadActive = True
    feature._stopEvent = threading.Event()

    camera = type('Camera', (), {'calibrate': {'default': feature}, 'dec': {'dequeRemove': []}, 'logger': _Logger()})()
    feature.camObject = camera
    feature.decorationID = None
    feature.stop()
    assert feature.deque[-1]['state'] == state
