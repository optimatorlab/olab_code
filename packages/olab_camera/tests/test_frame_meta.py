"""Base-class frame metadata (getFrameAndMeta) and ArUco `frame_meta`."""

import time

import cv2
import numpy as np
import pytest

from olab_camera.camera import Camera


META_KEYS = {'sequence', 'host_receipt_time', 'host_receipt_wall_time', 'sensor_time', 'time_source'}


def _camera():
    return Camera({'res_rows': 240, 'res_cols': 320, 'fps_target': 30})


def test_host_time_default_meta():
    cam = _camera()
    before = time.monotonic()
    cam._appendFrameWithMeta(np.zeros((240, 320, 3), np.uint8))
    frame, meta = cam.getFrameAndMeta()
    assert set(meta) == META_KEYS
    assert meta['sequence'] == 1
    assert meta['sensor_time'] is None
    assert meta['time_source'] == 'host'
    assert before <= meta['host_receipt_time'] <= time.monotonic()
    assert abs(meta['host_receipt_wall_time'] - time.time()) < 5
    assert frame.shape == (240, 320, 3)


def test_sensor_time_meta():
    cam = _camera()
    for _ in range(3):
        cam._appendFrameWithMeta(np.zeros((2, 2, 3), np.uint8), sensor_time=12.5,
                                 host_receipt_time=13.0, host_receipt_wall_time=1e9)
    meta = cam.getFrameAndMeta()[1]
    assert meta == {'sequence': 3, 'host_receipt_time': 13.0, 'host_receipt_wall_time': 1e9,
                    'sensor_time': 12.5, 'time_source': 'sensor'}


def test_meta_is_a_copy():
    cam = _camera()
    cam._appendFrameWithMeta(np.zeros((2, 2, 3), np.uint8))
    cam.getFrameAndMeta()[1]['sequence'] = 99
    assert cam.getFrameAndMeta()[1]['sequence'] == 1


def test_get_frame_and_meta_before_first_frame_raises_like_get_frame():
    cam = _camera()
    with pytest.raises(IndexError):
        cam.getFrameAndMeta()


def test_append_notifies_waiters():
    import threading
    cam = _camera()
    got = []

    def waiter():
        got.append(cam.getFrameNext(timeout=2))

    t = threading.Thread(target=waiter)
    t.start()
    time.sleep(0.1)
    cam._appendFrameWithMeta(np.ones((2, 2, 3), np.uint8))
    t.join(3)
    assert got and got[0][0, 0, 0] == 1


def test_get_frame_copy_and_meta():
    cam = _camera()
    cam._appendFrameWithMeta(np.full((240, 320, 3), 200, np.uint8))
    img, meta = cam.getFrameCopyAndMeta(colorOption='gray', resOption=(160, 120))
    assert img.shape == (120, 160)
    assert meta['sequence'] == 1


def test_base_camera_has_no_sensor_info():
    assert _camera().getSensorInfo() is None


def test_gray_conversion_treats_frames_as_bgr():
    cam = _camera()
    blue = np.zeros((4, 4, 3), np.uint8)
    blue[..., 0] = 255                       # BGR: pure blue
    cam._appendFrameWithMeta(blue)
    gray = cam.getFrameCopy(colorOption='gray')
    # BGR2GRAY weights blue by 0.114 (-> 29); RGB2GRAY would give 0.299 (-> 76).
    assert int(gray[0, 0]) == 29


def test_aruco_results_carry_frame_meta():
    cam = Camera({'res_rows': 480, 'res_cols': 640, 'fps_target': 30})
    marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 7, 200)
    img = np.full((480, 640), 255, np.uint8)
    img[140:340, 220:420] = marker
    frame = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cam._appendFrameWithMeta(frame, sensor_time=41.0)
    cam._appendFrameWithMeta(frame, sensor_time=42.0)
    cam.camOn = True
    try:
        cam.addAruco('DICT_4X4_50', fps_target=50, decorate=False)
        feature = cam.aruco['DICT_4X4_50']
        deadline = time.time() + 5
        while time.time() < deadline and (feature.deque[0].get('frame_meta') is None):
            time.sleep(0.01)
        result = feature.deque[0]
        assert result['ids'] is not None and 7 in np.asarray(result['ids']).ravel()
        assert result['frame_meta']['sequence'] == 2
        assert result['frame_meta']['sensor_time'] == 42.0
        assert result['frame_meta']['time_source'] == 'sensor'
    finally:
        cam.camOn = False
        cam.aruco['DICT_4X4_50'].stop()


def test_running_feature_survives_a_restart():
    # Subclass changeResolutionFramerate() restarts the camera while features keep running.
    import threading
    cam = Camera({'res_rows': 480, 'res_cols': 640, 'fps_target': 30})
    frame = np.full((480, 640, 3), 255, np.uint8)     # no tag needed: frame_meta is always attached
    feeding = threading.Event()

    def feeder():
        while feeding.is_set():
            cam._appendFrameWithMeta(frame)
            cam.calcFramerate(cam.fps['capture'], 'capture')
            time.sleep(1 / 30)

    cam._appendFrameWithMeta(frame)
    cam.camOn = True
    feeding.set()
    threading.Thread(target=feeder, daemon=True).start()
    try:
        cam.addAruco('DICT_4X4_50', fps_target=20, decorate=False)
        feature = cam.aruco['DICT_4X4_50']
        time.sleep(0.5)
        feeding.clear()
        time.sleep(0.1)
        before = cam.getFrameAndMeta()[1]['sequence']
        cam._resetFrameSequence()          # what start() does
        time.sleep(1.3)                    # gap > the feature thread's 1 s frame wait
        assert feature.isThreadActive
        feeding.set()
        threading.Thread(target=feeder, daemon=True).start()
        deadline = time.time() + 5
        while time.time() < deadline and not (feature.deque and feature.deque[0]['frame_meta']
                                              and feature.deque[0]['frame_meta']['sequence'] < before):
            time.sleep(0.02)
        assert feature.isThreadActive
        assert feature.deque[0]['frame_meta']['sequence'] < before     # results from the new run
    finally:
        feeding.clear()
        cam.camOn = False
        cam.aruco['DICT_4X4_50'].stop()
