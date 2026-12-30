"""ChArUco calibration (`addCalibrate(board='charuco')`) and `generateCharucoBoard()` tests.

Frames are rendered synthetically: a board texture is mapped through a known pinhole
camera with lens distortion (no hardware), then the real `_Calibrate` thread is run on them.
"""

import threading

import cv2
import numpy as np
import pytest

import olab_utils
from olab_camera import generateCharucoBoard
from olab_camera.charuco import _charucoBoard
from test_calibration import H, W, _FrameFeedCamera

FX, FY, CX, CY = 800.0, 790.0, 325.0, 236.0
K = np.array([[FX, 0.0, CX], [0.0, FY, CY], [0.0, 0.0, 1.0]])
DIST = np.array([-0.12, 0.04, 0.001, -0.001, 0.0])
BOARD = dict(squares=(6, 8), square_length=0.03, marker_length=0.022, dictionary='DICT_5X5_100',
             legacy_pattern=True)     # even row count: the legacy flag changes the pattern
TEX_SQ_PX = 60
TEX_MARGIN_PX = 20

# (rotation vector [rad], board-centre position in camera frame [m]); the last three leave
# part of the board outside the frame.
POSES = [
    ((0.00, 0.00, 0.00), (0.00, 0.00, 0.55)),
    ((0.40, 0.00, 0.00), (0.00, 0.00, 0.60)),
    ((-0.40, 0.00, 0.00), (0.00, 0.00, 0.60)),
    ((0.00, 0.40, 0.00), (0.00, 0.00, 0.60)),
    ((0.00, -0.40, 0.00), (0.00, 0.00, 0.60)),
    ((0.20, 0.25, 0.10), (-0.05, -0.04, 0.60)),
    ((-0.20, 0.25, -0.10), (0.05, -0.04, 0.60)),
    ((0.20, -0.25, 0.05), (-0.05, 0.04, 0.60)),
    ((-0.20, -0.25, -0.05), (0.05, 0.04, 0.60)),
    ((0.30, 0.10, 0.30), (0.00, -0.04, 0.65)),
    ((-0.30, -0.10, -0.30), (0.00, 0.04, 0.65)),
    ((0.10, 0.30, 0.00), (-0.06, 0.00, 0.62)),
    ((0.10, -0.30, 0.00), (0.06, 0.00, 0.62)),
    ((0.05, 0.10, 0.00), (-0.20, 0.00, 0.60)),
    ((0.05, -0.10, 0.10), (0.20, 0.02, 0.60)),
    ((-0.10, 0.05, 0.00), (0.00, 0.17, 0.60)),
]


def _render(rvec, centre):
    """Gray image of the board at the pose through K and DIST."""
    board = _charucoBoard(**BOARD)
    (cols, rows) = BOARD['squares']
    tex = board.generateImage((cols * TEX_SQ_PX, rows * TEX_SQ_PX), marginSize=0, borderBits=1)
    tex = cv2.copyMakeBorder(tex, TEX_MARGIN_PX, TEX_MARGIN_PX, TEX_MARGIN_PX, TEX_MARGIN_PX,
                             cv2.BORDER_CONSTANT, value=255)
    (R, _) = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
    # Board frame: origin at the board's top-left corner, z = 0 plane (as matchImagePoints()).
    boardCentre = np.array([cols * BOARD['square_length'] / 2, rows * BOARD['square_length'] / 2, 0.0])
    t = np.asarray(centre, dtype=np.float64) - R @ boardCentre
    # Distorted output pixel -> undistorted normalised ray -> board-plane point -> texture pixel.
    (v, u) = np.mgrid[0:H, 0:W]
    pix = np.stack([u.ravel(), v.ravel()], axis=1).astype(np.float64).reshape(-1, 1, 2)
    norm = cv2.undistortPoints(pix, K, DIST).reshape(-1, 2)
    planeToNorm = np.column_stack((R[:, 0], R[:, 1], t))
    xyw = np.linalg.solve(planeToNorm, np.column_stack((norm, np.ones(len(norm)))).T)
    xy = (xyw[:2] / xyw[2]).T
    s = BOARD['square_length'] / TEX_SQ_PX
    # Texture pixel centres sit at integer coordinates; the board starts half a pixel before pixel TEX_MARGIN_PX.
    mapx = (xy[:, 0] / s + TEX_MARGIN_PX - 0.5).reshape(H, W).astype(np.float32)
    mapy = (xy[:, 1] / s + TEX_MARGIN_PX - 0.5).reshape(H, W).astype(np.float32)
    # A point behind the camera maps to a plane point with w < 0; keep only the front.
    front = (xyw[2] > 0).reshape(H, W)
    img = cv2.remap(tex, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=150)
    img[~front] = 150
    return cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_GRAY2BGR)


@pytest.fixture(scope='module')
def charuco_frames():
    return [_render(rvec, centre) for (rvec, centre) in POSES]


def _run_charuco(cam, **kwargs):
    got, done = {}, threading.Event()

    def cb(**kw):
        got.update(kw)
        done.set()

    params = dict(secBetweenImages=0.01, numImages=len(POSES), timeoutSec=10, board='charuco', **BOARD)
    params.update(kwargs)
    assert cam.addCalibrate(postFunction=cb, **params) is True
    assert done.wait(60), 'calibration callback never ran'
    return got


def test_charuco_run_recovers_intrinsics_from_partial_distorted_views(charuco_frames):
    cam = _FrameFeedCamera(charuco_frames)
    got = _run_charuco(cam)

    assert got['reason'] == 'completed' and got['success'] is True
    # numImages counts accepted frames: every frame was accepted, the partial ones included.
    assert got['images_collected'] == len(POSES)
    assert got['images_used'] <= got['images_collected']
    mtx = got['mtx']
    assert mtx[0, 0] == pytest.approx(FX, rel=0.02)
    assert mtx[1, 1] == pytest.approx(FY, rel=0.02)
    assert mtx[0, 2] == pytest.approx(CX, abs=4.0)
    assert mtx[1, 2] == pytest.approx(CY, abs=4.0)
    # k2 trades off against k1 over these views, so only k1 is checked.
    assert got['dist'].ravel()[0] == pytest.approx(DIST[0], abs=0.03)
    assert got['rms'] < 0.5
    # Same result keys as the checkerboard path.
    assert {'success', 'res', 'mtx', 'dist', 'total_error', 'mean_error', 'rms', 'images_used',
            'images_collected', 'coverage', 'reason'} <= set(got)
    assert got['coverage']['cells'] > 0.8


def test_charuco_frame_with_fewer_than_six_corners_is_not_accepted(charuco_frames):
    # Crop of the first frame that still yields a few corners (4), but fewer than 6.
    img = np.full((H, W, 3), 150, np.uint8)
    img[:195, :325] = charuco_frames[0][:195, :325]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    (_, ids, _, _) = cv2.aruco.CharucoDetector(_charucoBoard(**BOARD)).detectBoard(gray)
    assert ids is not None and 0 < len(ids) < 6
    cam = _FrameFeedCamera([img])
    got = _run_charuco(cam, numImages=1, timeoutSec=0.3)
    assert got['reason'] == 'timeout' and got['images_collected'] == 0


def test_collinear_strip_frame_is_not_accepted_and_does_not_break_the_run(charuco_frames):
    # A vertical strip of the first frame: 7 corners, all in one board column, so collinear.
    strip = np.full((H, W, 3), 150, np.uint8)
    strip[:, 370:540] = charuco_frames[0][:, 370:540]
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    (_, ids, _, _) = cv2.aruco.CharucoDetector(_charucoBoard(**BOARD)).detectBoard(gray)
    inner = BOARD['squares'][0] - 1
    assert len(ids) >= 6 and len(set((ids.ravel() % inner).tolist())) == 1

    # Fed after the good frames, the strip is skipped: the run times out waiting for one more.
    got = _run_charuco(_FrameFeedCamera(charuco_frames + [strip]), numImages=len(POSES) + 1, timeoutSec=1.0)
    assert got['reason'] == 'timeout' and got['images_collected'] == len(POSES)

    # Fed first, it is skipped and the run still completes with the good frames.
    got = _run_charuco(_FrameFeedCamera([strip] + charuco_frames))
    assert got['reason'] == 'completed' and got['success'] is True
    assert got['images_collected'] == len(POSES)


def test_decorate_draws_markers_and_corners_scaled_to_the_display_image(charuco_frames, capsys):
    gray = cv2.cvtColor(charuco_frames[0], cv2.COLOR_BGR2GRAY)
    (cc, ci, mc, mi) = cv2.aruco.CharucoDetector(_charucoBoard(**BOARD)).detectBoard(gray)
    shown = cv2.resize(charuco_frames[0], (2 * W, 2 * H))
    drawn = shown.copy()
    # Detected at W x H, displayed at 2W x 2H.
    olab_utils.decorateCharucoCalibrate(drawn, mc, mi, cc, ci, 3, (W, H), (2 * W, 2 * H))
    assert 'Error in' not in capsys.readouterr().out
    (x, y) = (2 * cc.reshape(-1, 2)[0]).astype(int)
    assert (drawn[y - 8:y + 8, x - 8:x + 8] != shown[y - 8:y + 8, x - 8:x + 8]).any()


def test_invalid_board_arguments_are_refused():
    cam = _FrameFeedCamera([np.full((H, W, 3), 150, np.uint8)])
    bad = [
        dict(marker_length=0.03),                       # not smaller than square_length
        dict(dictionary='DICT_NOPE_1'),
        dict(dictionary='DICT_4X4_50', squares=(12, 12)),   # needs 72 markers, dictionary has 50
        dict(squares=(1, 8)),
        dict(square_length=None),
        dict(legacy_pattern='yes'),
    ]
    for override in bad:
        args = dict(board='charuco', **BOARD)
        args.update(override)
        assert cam.addCalibrate(**args) is False, override
    assert cam.addCalibrate(board='checkerboard', squares=(6, 8)) is False
    assert cam.addCalibrate(board='checkerboard', dictionary='DICT_4X4_50') is False
    assert cam.addCalibrate(board='checkerboard', legacy_pattern=True) is False
    assert cam.addCalibrate(board='aruco') is False
    assert 'default' not in cam.calibrate
    with pytest.raises(ValueError):
        _charucoBoard((6, 8), np.float32(0.03), np.float32('nan'))


def test_checkerboard_with_default_charuco_arguments_is_accepted():
    cam = _FrameFeedCamera([np.full((H, W, 3), 150, np.uint8)])
    assert cam.addCalibrate(board='checkerboard', dictionary='DICT_5X5_100', legacy_pattern=False,
                            timeoutSec=0.2, secBetweenImages=0.01) is True
    cam.stopCalibrate()


@pytest.mark.parametrize('dpi', [300, 203])
@pytest.mark.parametrize('legacy', [False, True])
def test_generated_board_size_arithmetic_and_detectability(dpi, legacy, tmp_path):
    (cols, rows) = (6, 8)
    (sq, mk, margin) = (0.025, 0.018, 0.01)
    out = tmp_path / 'board.png'
    (img, dpiEff) = generateCharucoBoard((cols, rows), sq, mk, legacy_pattern=legacy, dpi=dpi,
                                         margin=margin, outputFile=out)

    # The stated square size holds for the whole file at the returned DPI, whatever dpi was asked.
    squarePx = round(sq / 0.0254 * dpi)
    assert dpiEff == pytest.approx(squarePx / (sq / 0.0254))
    assert abs(dpiEff - dpi) / dpi < 0.01
    (heightPx, widthPx) = img.shape
    # Sizes in metres: pixels / dpi * 0.0254. Only the margin rounds (to a pixel); the squares do not.
    pxToM = 0.0254 / dpiEff
    assert widthPx * pxToM == pytest.approx(cols * sq + 2 * margin, abs=pxToM)
    assert (heightPx - rows * squarePx) * pxToM > 2 * margin
    # The file carries that DPI as metadata.
    from PIL import Image
    with Image.open(out) as saved:
        assert saved.info['dpi'][0] == pytest.approx(dpiEff, rel=1e-3)
        assert saved.size == (widthPx, heightPx)

    # With the margin and text band around it, the board is still found, with the same
    # legacy flag and not with the other one.
    board = _charucoBoard((cols, rows), sq, mk, legacy_pattern=legacy)
    (_, ids, _, _) = cv2.aruco.CharucoDetector(board).detectBoard(img)
    assert len(ids) == (cols - 1) * (rows - 1)
    other = _charucoBoard((cols, rows), sq, mk, legacy_pattern=not legacy)
    (_, otherIds, _, _) = cv2.aruco.CharucoDetector(other).detectBoard(img)
    assert (otherIds is None) or (len(otherIds) < len(ids))


def test_generator_rejects_bad_arguments(tmp_path):
    with pytest.raises(ValueError):
        generateCharucoBoard((6, 8), 0.025, 0.025)
    with pytest.raises(ValueError):
        generateCharucoBoard((6, 8), 0.025, 0.018, outputFile=tmp_path / 'board.jpg')
    with pytest.raises(ValueError):
        generateCharucoBoard((6, 8), 0.025, 0.018, dpi=5)


@pytest.mark.parametrize('ext', ['.png', '.tif', '.tiff', '.bmp'])
def test_numpy_scalar_lengths_are_accepted_and_save_in_every_format(ext, tmp_path):
    out = tmp_path / f'board{ext}'
    (img, dpiEff) = generateCharucoBoard((5, 7), np.float32(0.025), np.float32(0.018),
                                         margin=np.float32(0.01), outputFile=out)
    assert type(dpiEff) is float and dpiEff == pytest.approx(299.72, abs=0.01)
    from PIL import Image
    with Image.open(out) as saved:
        assert saved.size == img.shape[::-1]
        if ext != '.bmp':
            assert saved.info['dpi'][0] == pytest.approx(dpiEff, rel=1e-3)
