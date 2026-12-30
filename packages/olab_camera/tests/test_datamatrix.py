"""Data Matrix: generateDataMatrix() and Camera.addDataMatrix() (zxing-cpp, the optional `datamatrix` extra).

Tests that need zxing-cpp skip when it is absent; the refusal tests must not.
"""

import sys
import time

import cv2
import numpy as np
import pytest

import olab_utils
from olab_camera import generateDataMatrix
from olab_camera.camera import Camera

PAYLOAD = 'BIN-A03-SHELF-07'		# rectangular (12x26) in zxing-cpp unless a square is forced


@pytest.fixture
def zx():
    return pytest.importorskip('zxingcpp')


def _symbolBox(img):
    """(start, end) pixel of the dark symbol along each axis: the bounding box of its dark modules."""
    (ys, xs) = np.where(img < 128)
    assert (xs.min(), xs.max()) == (ys.min(), ys.max())
    return (int(xs.min()), int(xs.max()) + 1)


def _symbolCorners(img):
    """Symbol corners in `img` as [TL, TR, BR, BL]; the solid L finder is at BL."""
    (s, e) = _symbolBox(img)
    return np.float64([[s, s], [e, s], [e, e], [s, e]])


def _decodeCorners(zx, img):
    results = zx.read_barcodes(img, formats=zx.BarcodeFormat.DataMatrix)
    assert len(results) == 1
    p = results[0].position
    return (results[0].text, np.float64([[q.x, q.y] for q in (p.top_left, p.top_right, p.bottom_right, p.bottom_left)]))


# --- generateDataMatrix ----------------------------------------------------

def test_generate_decodes_and_size_describes_whole_file(zx, tmp_path):
    out = tmp_path / 'tag.png'
    (img, dpiEff) = generateDataMatrix(PAYLOAD, 0.05, dpi=300, outputFile=out)

    assert img.dtype == np.uint8 and img.shape[0] == img.shape[1]
    assert img.shape[0] / dpiEff * 0.0254 == pytest.approx(0.05, rel=1e-9)
    assert dpiEff == pytest.approx(300, rel=0.05)
    (s, e) = _symbolBox(img)
    modulePx = img.shape[0] // (18 + 2 * 2)		# 18x18 symbol, 2-module quiet zone
    assert img.shape[0] == modulePx * 22 and (s, e) == (2 * modulePx, 20 * modulePx)
    assert np.isin(img, (0, 255)).all()
    (text, _) = _decodeCorners(zx, img)
    assert text == PAYLOAD

    from PIL import Image
    saved = Image.open(out)
    assert saved.size == (img.shape[1], img.shape[0])
    assert saved.info['dpi'][0] == pytest.approx(dpiEff, abs=0.05)		# PNG stores whole pixels/metre


def test_generate_accepts_numpy_scalars_and_tiff(zx, tmp_path):
    (img, dpiEff) = generateDataMatrix('A', np.float32(0.04), dpi=np.float64(200), quiet_zone_modules=np.int64(1),
                                       outputFile=tmp_path / 'tag.tif')
    assert isinstance(dpiEff, float)
    assert _decodeCorners(zx, img)[0] == 'A'


def test_generate_refuses_a_rectangular_symbol(zx, monkeypatch):
    # create_barcode() silently ignores unknown options, so the generator re-checks the shape.
    real = zx.create_barcode
    monkeypatch.setattr(zx, 'create_barcode', lambda payload, fmt, **kw: real(payload, fmt))
    with pytest.raises(ValueError, match='rectangular 12x26'):
        generateDataMatrix(PAYLOAD, 0.05)


def test_generate_refuses_dpi_too_low_and_oversize_payload(zx):
    with pytest.raises(ValueError, match='too low'):
        generateDataMatrix(PAYLOAD, 0.05, dpi=5)
    with pytest.raises(ValueError, match='cannot be encoded'):
        generateDataMatrix('x' * 3000, 0.2)


@pytest.mark.parametrize('kwargs', [
    {'payload': ''}, {'payload': 5}, {'payload': b'A'},
    {'size': 0}, {'size': -1}, {'size': float('nan')}, {'size': True}, {'size': '0.05'},
    {'dpi': 0}, {'dpi': float('inf')}, {'dpi': True},
    {'quiet_zone_modules': 0}, {'quiet_zone_modules': True}, {'quiet_zone_modules': 1.5},
    {'outputFile': 'tag.jpg'},
])
def test_generate_rejects_bad_arguments(kwargs):
    # Validation runs before zxing-cpp is touched, so this holds without the extra.
    args = {'payload': 'A', 'size': 0.05}
    args.update(kwargs)
    with pytest.raises(ValueError):
        generateDataMatrix(**args)


# --- corner order / pose ---------------------------------------------------

@pytest.mark.parametrize('angle', [0, 37, 90, 180, 225, 270])
def test_corner_order_is_anchored_to_the_L_finder(zx, angle):
    # GUARD: the reported bottom-left must stay the L finder's corner as the tag rotates. If a
    # zxing-cpp update re-anchors corners to the image, orientation from solvePnP breaks silently.
    (img, _) = generateDataMatrix(PAYLOAD, 0.05)
    canvas = np.full((2 * img.shape[0], 2 * img.shape[1]), 255, np.uint8)
    (o, c) = (img.shape[0] // 2, (img.shape[1], img.shape[0]))
    canvas[o:o + img.shape[0], o:o + img.shape[1]] = img
    M = cv2.getRotationMatrix2D(c, angle, 1.0)
    rotated = cv2.warpAffine(canvas, M, canvas.shape[::-1], borderValue=255)
    expected = cv2.transform((_symbolCorners(img) + o)[None], M)[0]

    (text, got) = _decodeCorners(zx, rotated)

    assert text == PAYLOAD
    assert np.abs(got - expected).max() < 2.5		# px, all four corners: includes BL = the L corner


def _render(img, rvec, tvec, K, length, shape=(480, 640)):
    """Perspective render of the generated tag with the given pose (tag frame: x right, y up, z out of the face)."""
    h = length / 2
    obj = np.float64([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
    dst = cv2.projectPoints(obj, rvec, tvec, K, None)[0].reshape(4, 2)
    H = cv2.getPerspectiveTransform(_symbolCorners(img).astype(np.float32), dst.astype(np.float32))
    gray = cv2.warpPerspective(img, H, shape[::-1], flags=cv2.INTER_LINEAR, borderValue=255)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _cycle(cam, store, idName, timeout=8.0):
    initial = store[idName].deque[0]
    deadline = time.monotonic() + timeout
    while store[idName].deque[0] is initial and time.monotonic() < deadline:
        time.sleep(0.01)
    return store[idName].deque[0]


@pytest.mark.parametrize('inPlane', [0, 140, 270])
def test_addDataMatrix_pose_recovers_tilt_and_in_plane_rotation(zx, inPlane):
    (img, _) = generateDataMatrix(PAYLOAD, 0.25)
    # Pose needs the printed symbol's side, which is smaller than the file by the quiet zone.
    length = 0.25 * (_symbolBox(img)[1] - _symbolBox(img)[0]) / img.shape[0]
    K = np.array([[800.0, 0, 320], [0, 800.0, 240], [0, 0, 1]])
    # Camera-from-tag rotation: a tag facing the camera is rotated 180 degrees about x (tag y up and
    # z out of its face vs camera y down and z forward), then spun in its own plane, then tilted.
    faceCamera = np.diag([1.0, -1.0, -1.0])
    R = cv2.Rodrigues(np.float64([0.4, -0.3, 0]))[0] @ faceCamera @ cv2.Rodrigues(np.float64([0, 0, np.radians(inPlane)]))[0]
    rvecTrue = cv2.Rodrigues(R)[0]
    tvecTrue = np.float64([[0.05], [-0.03], [1.2]])
    frame = _render(img, rvecTrue, tvecTrue, K, length)

    cam = Camera({'res_rows': 480, 'res_cols': 640, 'fps_target': 5})
    cam.frameDeque.append(frame)
    cam.camOn = True
    cam.setIntrinsics('640x480', fx=800, fy=800, cx=320, cy=240, dist=[0, 0, 0, 0, 0])
    cam.addDataMatrix(idName='dm')
    d = _cycle(cam, cam.datamatrix, 'dm')
    cam.datamatrix['dm'].isThreadActive = False
    cam.camOn = False

    assert d['data'] == [PAYLOAD]
    half = length / 2
    objPoints = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])
    (ok, rvec, tvec) = olab_utils.findTagPose(objPoints, d['corners'][0], cam.intrinsics['640x480']['matrix'], cam.intrinsics['640x480']['dist'])
    assert ok
    assert np.abs(tvec - tvecTrue).max() < 0.03 * 1.2
    angleErr = np.degrees(np.linalg.norm(cv2.Rodrigues(cv2.Rodrigues(rvec)[0].T @ R)[0]))
    assert angleErr < 3		# degrees; a wrong corner anchor would be off by a multiple of 90


def test_addDataMatrix_ids_of_interest_filters_payloads(zx):
    (img, _) = generateDataMatrix(PAYLOAD, 0.05)
    frame = cv2.cvtColor(np.pad(img, 60, constant_values=255), cv2.COLOR_GRAY2BGR)
    cam = Camera({'res_rows': frame.shape[0], 'res_cols': frame.shape[1], 'fps_target': 5})
    cam.frameDeque.append(frame)
    cam.camOn = True
    cam.addDataMatrix(idName='dm', ids_of_interest=['OTHER'], decorate=False)
    d = _cycle(cam, cam.datamatrix, 'dm')
    cam.datamatrix['dm'].isThreadActive = False
    cam.camOn = False
    assert d['data'] == [] and d['corners'] == []


# --- extra missing ---------------------------------------------------------

def test_refuses_clearly_when_zxingcpp_is_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, 'zxingcpp', None)		# makes `import zxingcpp` raise ImportError
    cam = Camera({'res_rows': 480, 'res_cols': 640, 'fps_target': 5})
    messages = []
    cam.logger.log = lambda msg, severity=None: messages.append(msg)

    cam.addDataMatrix(idName='dm')		# must not raise

    assert 'dm' not in cam.datamatrix
    assert any('Python 3.11' in m and 'olab-camera[datamatrix]' in m for m in messages)
    with pytest.raises(ImportError, match='datamatrix'):
        generateDataMatrix('A', 0.05)
