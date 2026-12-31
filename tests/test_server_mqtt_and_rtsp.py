"""Regression tests for MQTT BatchPublisher wiring, RTSP handling, and SoC model resolution."""
from __future__ import annotations

from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import stat
import sys
import threading
import types
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from backends.sources import iter_frames, redact_source_url, validate_rtsp_url
from fire_smoke_core import BatchPublisher, DetectionBox, TemporalDebouncer, build_payload
import ui.server as ui_server
from sensecraft_showcase.server import OverlayBox, ShowcaseEngine, make_handler


class _FakeMqttClient:
    def __init__(self, version, client_id: str) -> None:
        self.version = version
        self.client_id = client_id
        self.connected_to: tuple[str, int, int] | None = None
        self.loop_started = False
        self.published: list[tuple[str, str, int]] = []

    def connect(self, host: str, port: int, keepalive: int = 60) -> None:
        self.connected_to = (host, port, keepalive)

    def loop_start(self) -> None:
        self.loop_started = True

    def publish(self, topic: str, payload: str, qos: int = 0) -> None:
        self.published.append((topic, payload, qos))

    def loop_stop(self) -> None:
        self.loop_started = False

    def disconnect(self) -> None:
        pass


def _install_fake_paho(monkeypatch):
    created: list[_FakeMqttClient] = []

    def _factory(version, client_id: str = ""):
        client = _FakeMqttClient(version, client_id)
        created.append(client)
        return client

    fake_client_mod = types.SimpleNamespace(
        CallbackAPIVersion=types.SimpleNamespace(VERSION2="v2"),
        Client=_factory,
    )
    fake_mqtt_mod = types.SimpleNamespace(client=fake_client_mod)
    fake_paho_mod = types.SimpleNamespace(mqtt=fake_mqtt_mod)
    monkeypatch.setitem(sys.modules, "paho", fake_paho_mod)
    monkeypatch.setitem(sys.modules, "paho.mqtt", fake_mqtt_mod)
    monkeypatch.setitem(sys.modules, "paho.mqtt.client", fake_client_mod)
    return created


def test_batch_publisher_rejects_legacy_broker_host_kwarg():
    """Confirm the exact 0.1.0-rc1 bug fails fast when old broker_host kwarg is passed."""
    with pytest.raises(TypeError, match="broker_host"):
        BatchPublisher(broker_host="127.0.0.1")  # type: ignore[call-arg]


def test_ui_server_build_mqtt_publisher_connects_and_publishes(monkeypatch):
    created = _install_fake_paho(monkeypatch)
    monkeypatch.delenv("MQTT_HOST", raising=False)
    monkeypatch.delenv("MQTT_PORT", raising=False)
    monkeypatch.delenv("MQTT_TOPIC_PREFIX", raising=False)

    cfg = {
        "device_id": "rk3576-fire-smoke",
        "stream_id": "cam-01",
        "publish_hz": 1.0,
        "mqtt": {"host": "127.0.0.1", "port": 1883, "topic_prefix": "vision/fire-smoke"},
    }
    pub = ui_server.build_mqtt_publisher(cfg, cli_mqtt="127.0.0.1")
    assert pub is not None
    assert len(created) == 1
    assert created[0].connected_to == ("127.0.0.1", 1883, 60)
    assert created[0].loop_started is True
    assert created[0].client_id == "fire-smoke-rk3576-fire-smoke"

    deb = TemporalDebouncer(window_size=3, min_hits=1)
    dets = [DetectionBox(1, "fire", 0.91, 10, 10, 80, 80)]
    payload = build_payload("rk3576-fire-smoke", "cam-01", 1280, 720, dets, deb.update(dets, 1.0), 1000)
    assert pub.maybe_publish(payload, 10.0) is True
    assert len(created[0].published) == 1
    topic, body, qos = created[0].published[0]
    assert topic == "vision/fire-smoke/rk3576-fire-smoke/cam-01"
    assert qos == 1
    assert json.loads(body)["schema"] == "fire_smoke.alert/1"


def test_batch_publisher_recovers_after_timestamp_rewind():
    pub = BatchPublisher(publish_hz=1.0)
    payload = {"device_id": "d", "stream_id": "s"}
    assert pub.maybe_publish(payload, 10.0) is True
    assert pub.maybe_publish(payload, 10.4) is False
    # Video loop or RTSP reconnect rewinds stream timestamp back to 0.0
    assert pub.maybe_publish(payload, 0.0) is True


def test_rtsp_redaction_and_validation(monkeypatch):
    secret_url = "rtsp://admin:SuperSecretPass99@192.0.2.50:554/media/video1?token=abc123"
    redacted = redact_source_url(secret_url)
    assert "SuperSecretPass99" not in redacted
    assert "admin" not in redacted
    assert "abc123" not in redacted
    assert redacted == "rtsp://***@192.0.2.50:554/media/video1?token=%2A%2A%2A"

    assert validate_rtsp_url(secret_url) == secret_url
    assert validate_rtsp_url("  ") == ""
    with pytest.raises(ValueError):
        validate_rtsp_url("/etc/passwd")
    with pytest.raises(ValueError):
        validate_rtsp_url("http://192.0.2.50/stream")
    with pytest.raises(ValueError):
        validate_rtsp_url("rtsp://bad host/stream")

    # Failed cv2 open must never leak credentials in RuntimeError
    class _ClosedCap:
        def isOpened(self) -> bool:
            return False

    monkeypatch.setitem(sys.modules, "cv2", types.SimpleNamespace(VideoCapture=lambda _s: _ClosedCap()))
    with pytest.raises(RuntimeError) as exc_info:
        next(iter_frames(secret_url))
    assert "SuperSecretPass99" not in str(exc_info.value)
    assert "admin" not in str(exc_info.value)
    assert "***@192.0.2.50:554" in str(exc_info.value)


def test_rtsp_env_override_and_persistence(tmp_path, monkeypatch):
    state_file = tmp_path / "rtsp_source.json"
    saved_url = "rtsp://ops:SavedPass1@192.0.2.10:554/unicast/c1/s0/live"  # synthetic test credentials
    env_url = "rtsp://ops:EnvPass2@192.0.2.20:554/media/video1"  # synthetic test credentials

    ui_server._save_persisted_rtsp(saved_url, state_path=state_file)
    assert state_file.is_file()
    assert stat.S_IMODE(state_file.stat().st_mode) == 0o600

    # Without RTSP_URL env, persisted URL is restored first
    monkeypatch.delenv("RTSP_URL", raising=False)
    sources = ui_server._resolve_sources(None, state_path=state_file)
    assert next(iter(sources)) == "rtsp"
    assert sources["rtsp"] == saved_url

    # RTSP_URL env overrides persisted URL
    monkeypatch.setenv("RTSP_URL", env_url)
    sources_env = ui_server._resolve_sources(None, state_path=state_file)
    assert next(iter(sources_env)) == "rtsp"
    assert sources_env["rtsp"] == env_url

    # Clearing removes persisted file and falls back to bundled samples
    monkeypatch.delenv("RTSP_URL", raising=False)
    ui_server._save_persisted_rtsp("", state_path=state_file)
    assert not state_file.exists()
    sources_fallback = ui_server._resolve_sources(None, state_path=state_file)
    assert "rtsp" not in sources_fallback


def test_showcase_http_post_rtsp_redacts_and_persists(tmp_path):
    state_file = tmp_path / "rtsp_source.json"
    engine = ShowcaseEngine(
        manifest={"title": {"en": "Test"}},
        sources={"sample": "sample.mp4"},
        frame_iter_fn=lambda _src: iter([]),
        step_fn=lambda _f, _t, _r: ({}, [], {}),
        backend_label="TEST",
        on_rtsp_update=lambda u: ui_server._save_persisted_rtsp(u, state_path=state_file),
    )
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # Reject non-RTSP local path
        bad_req = Request(
            f"http://127.0.0.1:{port}/api/rtsp",
            data=json.dumps({"url": "/etc/passwd"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as exc_info:
            urlopen(bad_req)
        assert exc_info.value.code == 400

        # Accept valid RTSP with credentials, persist to disk, never leak creds in HTTP responses
        secret_url = "rtsp://user1:TopSecret77@192.0.2.5:554/media/video1"
        ok_req = Request(
            f"http://127.0.0.1:{port}/api/rtsp",
            data=json.dumps({"url": secret_url}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(ok_req) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        assert body["ok"] is True
        assert body["active_source"] == "rtsp"
        assert "TopSecret77" not in json.dumps(body)
        assert body["rtsp_url_redacted"] == "rtsp://***@192.0.2.5:554/media/video1"
        assert ui_server._load_persisted_rtsp(state_path=state_file) == secret_url

        with urlopen(f"http://127.0.0.1:{port}/api/state") as resp:
            state = json.loads(resp.read().decode("utf-8"))
        assert "TopSecret77" not in json.dumps(state)
        assert state["rtsp_url_redacted"] == "rtsp://***@192.0.2.5:554/media/video1"
    finally:
        srv.shutdown()
        srv.server_close()


def test_resolve_model_path_prefers_detected_rk_soc(tmp_path, monkeypatch):
    m3576 = tmp_path / "fire_smoke_yolo11n.rk3576.rknn"
    m3588 = tmp_path / "fire_smoke_yolo11n.rk3588.rknn"
    m3576.write_bytes(b"a")
    m3588.write_bytes(b"b")
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.setenv("RK_SOC", "rk3588")

    # Even when config hardcodes rk3576.rknn, RK3588 host picks rk3588.rknn
    resolved = ui_server._resolve_model_path(str(m3576), "MODEL_PATH")
    assert resolved == str(m3588)


def test_showcase_run_loop_survives_rtsp_failure_without_leaking_creds():
    secret_url = "rtsp://camuser:LeakCheck99@192.0.2.99:554/stream"
    attempts = {"count": 0}
    failed_once = threading.Event()

    def _flaky_iter(src: str):
        attempts["count"] += 1
        failed_once.set()
        raise RuntimeError(f"Failed to open {src}")
        yield  # pragma: no cover

    engine = ShowcaseEngine(
        manifest={},
        sources={"rtsp": secret_url},
        frame_iter_fn=_flaky_iter,
        step_fn=lambda _f, _t, _r: ({}, [], {}),
        backend_label="TEST",
    )
    engine._interruptible_sleep = lambda _s: (_ for _ in ()).throw(SystemExit())  # stop after 1 retry
    with pytest.raises(SystemExit):
        engine.run_loop()
    assert failed_once.is_set()
    assert attempts["count"] == 1
    err = engine.latest_state.get("source_error") or ""
    assert "LeakCheck99" not in err
    assert "***@192.0.2.99:554" in err


def _make_stub_fire_step():
    debouncer = TemporalDebouncer(window_size=3, min_hits=1, min_confidence=0.35, cooldown_s=5.0)

    def _step(frame_rgb, ts_s: float, reset: bool):
        dets = [DetectionBox(1, "fire", 0.88, 4.0, 4.0, 24.0, 24.0)]
        h, w = frame_rgb.shape[:2]
        alarm = debouncer.update(dets, ts_s)
        payload = build_payload("stub-rk3576", "cam-01", w, h, dets, alarm, 1700000000000)
        boxes = [OverlayBox(d.label, d.confidence, d.x1, d.y1, d.x2, d.y2) for d in dets]
        return payload, boxes, {}

    return _step


def test_http_contract_with_samples_and_frame_503_to_200(tmp_path, monkeypatch):
    """Startup matrix Case 1 (fire-smoke :8082): bundled samples, HTTP endpoints, 503->200 frame."""
    import numpy as np

    samples_dir = tmp_path / "samples"
    samples_dir.mkdir()
    (samples_dir / "demo_fire.mp4").write_bytes(b"stub-mp4")
    state_file = tmp_path / "state" / "rtsp_source.json"
    monkeypatch.setattr(ui_server, "ROOT", tmp_path)
    monkeypatch.delenv("RTSP_URL", raising=False)
    monkeypatch.setenv("RTSP_STATE_PATH", str(state_file))

    sources = ui_server._resolve_sources(None)
    assert list(sources.keys()) == ["demo_fire"]

    release_frame = threading.Event()
    frame_done = threading.Event()
    stop_gen = threading.Event()

    def _stub_frames(_src: str):
        release_frame.wait(timeout=5.0)
        if stop_gen.is_set():
            return
        yield np.full((32, 48, 3), 120, dtype=np.uint8), 1.0
        frame_done.set()
        while not stop_gen.wait(0.05):
            yield np.full((32, 48, 3), 120, dtype=np.uint8), 1.2

    manifest = json.loads((Path(__file__).resolve().parents[1] / "ui" / "manifest.json").read_text(encoding="utf-8"))
    engine = ShowcaseEngine(
        manifest=manifest,
        sources=sources,
        frame_iter_fn=_stub_frames,
        step_fn=_make_stub_fire_step(),
        backend_label="STUB · fire-smoke",
        fps=10.0,
        on_rtsp_update=ui_server._save_persisted_rtsp,
    )
    loop_thread = threading.Thread(target=engine.run_loop, daemon=True)
    loop_thread.start()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
    port = srv.server_address[1]
    http_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    http_thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{port}/") as resp:
            assert resp.status == 200
            assert b"html" in resp.read().lower()
        with urlopen(f"http://127.0.0.1:{port}/tokens.css") as resp:
            assert resp.status == 200
            assert b"--" in resp.read()
        with urlopen(f"http://127.0.0.1:{port}/api/manifest") as resp:
            assert resp.status == 200
            assert json.loads(resp.read().decode("utf-8"))["title"] == manifest["title"]
        with urlopen(f"http://127.0.0.1:{port}/api/state") as resp:
            assert resp.status == 200
            st0 = json.loads(resp.read().decode("utf-8"))
            assert st0["active_source"] == "demo_fire"
        # Before first frame is processed, /api/frame.jpg returns 503
        with pytest.raises(HTTPError) as exc_info:
            urlopen(f"http://127.0.0.1:{port}/api/frame.jpg")
        assert exc_info.value.code == 503

        release_frame.set()
        assert frame_done.wait(timeout=3.0)
        jpg_bytes = b""
        for _ in range(40):
            try:
                with urlopen(f"http://127.0.0.1:{port}/api/frame.jpg") as resp:
                    assert resp.status == 200
                    jpg_bytes = resp.read()
                    break
            except HTTPError as err:
                assert err.code == 503
                threading.Event().wait(0.05)
        assert jpg_bytes.startswith(b"\xff\xd8")

        secret_url = "rtsp://ops:ContractPass1@192.0.2.31:554/stream"  # synthetic test credentials
        req = Request(
            f"http://127.0.0.1:{port}/api/rtsp",
            data=json.dumps({"url": secret_url}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        assert body["ok"] is True
        assert body["active_source"] == "rtsp"
        assert "ContractPass1" not in json.dumps(body)
        assert body["rtsp_url_redacted"] == "rtsp://***@192.0.2.31:554/stream"
    finally:
        stop_gen.set()
        release_frame.set()
        engine.stop()
        srv.shutdown()
        srv.server_close()
        loop_thread.join(timeout=2.0)
        http_thread.join(timeout=2.0)
        assert not loop_thread.is_alive(), "background frame loop thread leaked"
        assert not http_thread.is_alive(), "HTTP server thread leaked"


def test_http_contract_missing_samples_with_rtsp_url(tmp_path, monkeypatch):
    """Startup matrix Case 2 (fire-smoke :8082): empty samples/ + RTSP_URL switches to rtsp."""
    import numpy as np

    (tmp_path / "samples").mkdir()
    state_file = tmp_path / "state" / "rtsp_source.json"
    rtsp_url = "rtsp://ops:RtspCase2@192.0.2.32:554/live"  # synthetic test credentials
    monkeypatch.setattr(ui_server, "ROOT", tmp_path)
    monkeypatch.setenv("RTSP_URL", rtsp_url)
    monkeypatch.setenv("RTSP_STATE_PATH", str(state_file))

    sources = ui_server._resolve_sources(None)
    assert sources == {"rtsp": rtsp_url}

    seen: list[str] = []
    ready = threading.Event()
    stop_gen = threading.Event()

    def _stub_frames(src: str):
        seen.append(src)
        if stop_gen.is_set():
            return
        yield np.zeros((32, 32, 3), dtype=np.uint8), 0.5
        ready.set()
        while not stop_gen.wait(0.05):
            yield np.zeros((32, 32, 3), dtype=np.uint8), 0.7

    engine = ShowcaseEngine(
        manifest={"title": {"en": "Fire Smoke"}},
        sources=sources,
        frame_iter_fn=_stub_frames,
        step_fn=_make_stub_fire_step(),
        backend_label="STUB",
        fps=10.0,
    )
    loop_thread = threading.Thread(target=engine.run_loop, daemon=True)
    loop_thread.start()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
    port = srv.server_address[1]
    http_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    http_thread.start()
    try:
        assert ready.wait(timeout=3.0)
        assert seen == [rtsp_url]
        jpg_bytes = b""
        for _ in range(40):
            try:
                with urlopen(f"http://127.0.0.1:{port}/api/frame.jpg") as resp:
                    assert resp.status == 200
                    jpg_bytes = resp.read()
                    break
            except HTTPError:
                threading.Event().wait(0.05)
        assert jpg_bytes.startswith(b"\xff\xd8")
        with urlopen(f"http://127.0.0.1:{port}/api/state") as resp:
            st = json.loads(resp.read().decode("utf-8"))
        assert st["active_source"] == "rtsp"
        assert "RtspCase2" not in json.dumps(st)
        assert st["rtsp_url_redacted"] == "rtsp://***@192.0.2.32:554/live"
    finally:
        stop_gen.set()
        engine.stop()
        srv.shutdown()
        srv.server_close()
        loop_thread.join(timeout=2.0)
        http_thread.join(timeout=2.0)
        assert not loop_thread.is_alive(), "background frame loop thread leaked"
        assert not http_thread.is_alive(), "HTTP server thread leaked"


def test_http_contract_missing_samples_without_rtsp_raises_runtime_error(tmp_path, monkeypatch):
    """Startup matrix Case 3 (fire-smoke :8082): no samples & no RTSP_URL raises explicit RuntimeError."""
    (tmp_path / "samples").mkdir()
    state_file = tmp_path / "state" / "rtsp_source.json"
    monkeypatch.setattr(ui_server, "ROOT", tmp_path)
    monkeypatch.delenv("RTSP_URL", raising=False)
    monkeypatch.setenv("RTSP_STATE_PATH", str(state_file))

    with pytest.raises(RuntimeError, match=r"No --source, RTSP_URL, or bundled samples/\*\.mp4 found"):
        ui_server._resolve_sources(None)


def test_cli_entrypoint_default_port_8082_and_explicit_override(tmp_path, monkeypatch):
    """Verify real ui_server.main() passes default port 8082 to run_showcase and respects --port."""
    board_cfg = tmp_path / "board.yaml"
    board_cfg.write_text(
        "device_id: test-rk3576\nstream_id: cam-01\nbackend: onnx\nmodel_path: /tmp/fake.onnx\n",
        encoding="utf-8",
    )
    captured: list[dict] = []

    class _StubDetector:
        def detect(self, _frame):
            return []

    monkeypatch.setattr(ui_server, "_make_detector", lambda _b, _c: _StubDetector())
    monkeypatch.setattr(ui_server, "run_showcase", lambda **kwargs: captured.append(kwargs))
    monkeypatch.delenv("MODEL_PATH", raising=False)

    # Default port without --port
    monkeypatch.setattr(
        sys,
        "argv",
        ["server.py", "--board", str(board_cfg), "--source", "demo=demo.mp4", "--mqtt", "none"],
    )
    ui_server.main()
    assert captured[-1]["port"] == 8082

    # Explicit --port override
    monkeypatch.setattr(
        sys,
        "argv",
        ["server.py", "--board", str(board_cfg), "--source", "demo=demo.mp4", "--mqtt", "none", "--port", "9092"],
    )
    ui_server.main()
    assert captured[-1]["port"] == 9092
