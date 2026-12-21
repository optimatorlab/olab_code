"""CameraPi2 tests against a fake picamera2 (no Raspberry Pi needed).

The fake's capture_request() hands out numbered requests: request n's image
is filled with n % 256 and its SensorTimestamp is n seconds (in ns) after a
base time just before "now" on the time.monotonic() clock, so a frame can
always be matched to the metadata it came with.
"""

import sys
import time
import types

import numpy as np
import pytest

import olab_utils
from olab_camera.camera_pi import CameraPi2


class _Logger:
    def __init__(self):
        self.calls = []

    def log(self, msgtext, severity=None, **kwargs):
        self.calls.append((msgtext, severity))


class FakeRequest:
    def __init__(self, cam, n, fail):
        self.cam = cam
        self.n = n
        self.fail = fail
        self.released = False

    def make_array(self, name):
        assert name == 'main'
        assert not self.released, 'make_array after release'
        if self.fail:
            raise RuntimeError(f'synthetic make_array failure on request {self.n}')
        (w, h) = self.cam.config['main']['size']
        return np.full((h, w, 3), self.n % 256, np.uint8)

    def get_metadata(self):
        assert not self.released, 'get_metadata after release'
        return {'SensorTimestamp': int((self.cam.baseTime + self.n * 1e-3) * 1e9), 'ExposureTime': 10000}

    def release(self):
        assert not self.released, 'released twice'
        self.released = True


class FakePicamera2:
    instances = []
    failOn = set()          # request numbers whose make_array raises

    def __init__(self, camID=0):
        self.config = None
        self.requests = []
        self.n = 0
        self.configCalls = []
        # SensorTimestamp of request n = baseTime + n ms; a little in the past.
        self.baseTime = time.monotonic() - 0.05
        self.camera_properties = {'Model': 'imx219', 'PixelArraySize': (3280, 2464)}
        FakePicamera2.instances.append(self)

    def create_video_configuration(self, main=None, sensor=None, **kwargs):
        self.configCalls.append({'main': main, 'sensor': sensor, **kwargs})
        cfg = {'main': dict(main)}
        if sensor is not None:
            cfg['sensor'] = dict(sensor)
        return cfg

    def configure(self, config):
        self.config = dict(config)
        # Like picamera2, fill in the sensor mode actually chosen.
        if 'sensor' not in self.config:
            self.config['sensor'] = {'output_size': (1920, 1080), 'bit_depth': 10}

    def camera_configuration(self):
        return self.config

    def start(self): pass
    def stop(self): pass
    def close(self): pass
    def set_controls(self, controls): pass

    def capture_request(self):
        time.sleep(0.002)
        self.n += 1
        req = FakeRequest(self, self.n, self.n in FakePicamera2.failOn)
        self.requests.append(req)
        return req


@pytest.fixture
def fake_picamera2(monkeypatch):
    FakePicamera2.instances = []
    FakePicamera2.failOn = set()
    module = types.ModuleType('picamera2')
    module.Picamera2 = FakePicamera2
    monkeypatch.setitem(sys.modules, 'picamera2', module)
    return FakePicamera2


def _make(**kwargs):
    return CameraPi2({'res_rows': 480, 'res_cols': 640, 'fps_target': 30, 'outputPort': None}, logger=_Logger(), **kwargs)


def _wait_until(predicate, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


def _stop(cam):
    cam._stopCaptureThread()
    cam.camOn = False


def test_frame_and_meta_come_from_the_same_request(fake_picamera2):
    cam = _make()
    cam.start()
    try:
        fake = fake_picamera2.instances[0]
        assert _wait_until(lambda: fake.n >= 20)
        for _ in range(200):
            frame, meta = cam.getFrameAndMeta()
            n = round((meta['sensor_time'] - fake.baseTime) * 1e3)
            assert frame[0, 0, 0] == n % 256
            assert meta['time_source'] == 'sensor'
            # Exposure start precedes host receipt.
            assert meta['sensor_time'] <= meta['host_receipt_time']
            assert abs(meta['host_receipt_wall_time'] - time.time()) < 5
    finally:
        _stop(cam)


def test_every_request_is_released_including_on_error(fake_picamera2):
    fake_picamera2.failOn = {3, 4, 10}
    cam = _make()
    cam.start()
    try:
        fake = fake_picamera2.instances[0]
        assert _wait_until(lambda: fake.n >= 15)
    finally:
        _stop(cam)
    # The loop has stopped: every request it took has been released.
    assert fake.requests and all(r.released for r in fake.requests)
    errors = [m for (m, sev) in cam.logger.calls if sev == olab_utils.SEVERITY_ERROR]
    assert any('synthetic make_array failure on request 3' in m for m in errors)
    # Failed requests publish nothing, and capture carries on after them.
    assert cam.getFrameAndMeta()[1]['sequence'] >= 10


def test_sequence_is_monotonic_and_resets_on_start(fake_picamera2):
    cam = _make()
    cam.start()
    seen = []
    try:
        deadline = time.time() + 2
        while time.time() < deadline and len(seen) < 50:
            if cam.frameDeque:
                seen.append(cam.getFrameAndMeta()[1]['sequence'])
            time.sleep(0.001)
    finally:
        _stop(cam)
    assert seen[0] >= 1
    assert all(b >= a for a, b in zip(seen, seen[1:]))
    assert seen[-1] > seen[0]

    lastBeforeRestart = cam.getFrameAndMeta()[1]['sequence']

    # Restart: the sequence starts again at 1, so it equals the new fake's
    # request number (nothing is dropped).
    cam.start()
    try:
        fake = fake_picamera2.instances[-1]
        assert _wait_until(lambda: cam.getFrameAndMeta()[1]['sequence'] < lastBeforeRestart)
        meta = cam.getFrameAndMeta()[1]
        assert meta['sequence'] == round((meta['sensor_time'] - fake.baseTime) * 1e3)
    finally:
        _stop(cam)


def test_missing_sensor_timestamp_falls_back_to_host_time(fake_picamera2, monkeypatch):
    monkeypatch.setattr(FakeRequest, 'get_metadata', lambda self: {})
    cam = _make()
    cam.start()
    try:
        assert _wait_until(lambda: len(cam.frameDeque) > 0)
        meta = cam.getFrameAndMeta()[1]
        assert meta['sensor_time'] is None
        assert meta['time_source'] == 'host'
    finally:
        _stop(cam)


def test_sensor_clock_mismatch_warns_once(fake_picamera2, monkeypatch):
    monkeypatch.setattr(FakeRequest, 'get_metadata', lambda self: {'SensorTimestamp': int(5e9)})
    cam = _make()
    cam.start()
    try:
        assert _wait_until(lambda: fake_picamera2.instances[0].n >= 10)
    finally:
        _stop(cam)
    warnings = [m for (m, sev) in cam.logger.calls if 'SensorTimestamp' in m]
    assert len(warnings) == 1


# ---- sensor mode -----------------------------------------------------------

def test_no_sensor_mode_leaves_configuration_unchanged(fake_picamera2):
    cam = _make()
    cam.start()
    _stop(cam)
    call = fake_picamera2.instances[0].configCalls[0]
    assert call == {'main': {'format': 'RGB888', 'size': (640, 480)}, 'sensor': None}
    # libcamera's choice is still reported.
    assert cam.getSensorInfo() == {'model': 'imx219', 'mode': {'size': [1920, 1080], 'bit_depth': 10}}


def test_constructor_sensor_mode_is_requested(fake_picamera2):
    cam = _make(sensorMode={'size': (1640, 1232), 'bit_depth': 10})
    cam.start()
    _stop(cam)
    call = fake_picamera2.instances[0].configCalls[0]
    assert call['sensor'] == {'output_size': (1640, 1232), 'bit_depth': 10}
    assert cam.getSensorInfo() == {'model': 'imx219', 'mode': {'size': [1640, 1232], 'bit_depth': 10}}


def test_sensor_mode_carries_over_until_cleared(fake_picamera2):
    cam = _make()
    cam.start()
    fake = fake_picamera2.instances[0]
    mode = {'size': (1640, 1232), 'bit_depth': 10}
    try:
        cam.changeResolutionFramerate(res_rows=720, res_cols=1280, sensorMode=mode)
        assert fake.configCalls[-1]['sensor'] == {'output_size': (1640, 1232), 'bit_depth': 10}
        assert fake.configCalls[-1]['main']['size'] == (1280, 720)
        assert cam.getSensorInfo()['mode'] == {'size': [1640, 1232], 'bit_depth': 10}

        # A new resolution without a mode keeps the requested one.
        cam.changeResolutionFramerate(res_rows=480, res_cols=640)
        assert fake.configCalls[-1]['sensor'] == {'output_size': (1640, 1232), 'bit_depth': 10}
        assert cam.sensorMode == mode

        # False clears it (reconfiguring even at the same resolution).
        cam.changeResolutionFramerate(res_rows=480, res_cols=640, sensorMode=False)
        assert fake.configCalls[-1]['sensor'] is None
        assert cam.sensorMode is None
    finally:
        _stop(cam)


def test_sensor_mode_is_stored_only_after_configure_succeeds(fake_picamera2, monkeypatch):
    cam = _make()
    cam.start()
    try:
        def failing_configure(self, config):
            raise RuntimeError('bad mode')

        monkeypatch.setattr(FakePicamera2, 'configure', failing_configure)
        cam.changeResolutionFramerate(res_rows=720, res_cols=1280, sensorMode={'size': (9999, 9999), 'bit_depth': 10})
        assert cam.sensorMode is None
    finally:
        _stop(cam)


def test_malformed_sensor_mode_is_rejected(fake_picamera2):
    with pytest.raises(ValueError):
        _make(sensorMode={'size': (1640, 1232)})


def test_get_sensor_info_before_start_is_none(fake_picamera2):
    assert _make().getSensorInfo() is None
