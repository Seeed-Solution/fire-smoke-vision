"""Zero-skip tests for headless FireSmokeApp, async AlertPublisher (M03/M04/M05/M10), loopback MQTT TCP stub, and B2 Shard."""
from __future__ import annotations

import json
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
from typing import Any

import jsonschema
import pytest
import yaml

from backends import onnx_yolo, rknn_yolo, trt_yolo
from fire_smoke_app.app import CLASS_LABELS, AlertPublisher, FireSmokeApp
from fire_smoke_app.launcher import FireSmokeLauncher
from fire_smoke_app.threshold import to_f32
from fire_smoke_web.mqtt_client import AlertStateStore
from tests._vb_env import ensure_vision_base
from tools.prepare_data import prepare_dfire

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((ROOT / "contracts" / "alert.v1.schema.json").read_text(encoding="utf-8"))


class _FakeMqtt:
    def __init__(self, *, connected: bool = True, fail_times: int = 0, publish_delay_s: float = 0.0, close_delay_s: float = 0.0) -> None:
        self.connected = connected
        self.fail_times = fail_times
        self.publish_delay_s = publish_delay_s
        self.close_delay_s = close_delay_s
        self.sent: list[tuple[str, dict[str, Any], int]] = []
        self.attempts = 0
        self.closed = False
        self._mu = threading.Lock()

    def publish(self, topic: str, payload: bytes, qos: int = 1, timeout_s: float = 0.5) -> bool:
        if self.publish_delay_s > 0:
            time.sleep(self.publish_delay_s)
        with self._mu:
            self.attempts += 1
            if not self.connected:
                return False
            if self.fail_times > 0:
                self.fail_times -= 1
                return False
            self.sent.append((topic, json.loads(payload.decode("utf-8")), qos))
            return True

    def close(self) -> None:
        if self.close_delay_s > 0:
            time.sleep(self.close_delay_s)
        self.closed = True


class _FakeCtx:
    def __init__(self, index: int, stream_id: str, snapshot_fn: Any = None) -> None:
        self.index = index
        self.stream_id = stream_id
        self.state: dict[str, Any] = {}
        self.snapshot_calls: list[dict[str, Any]] = []
        self._snapshot_fn = snapshot_fn

    def request_snapshot(self, seq: int = 0, track_id: int = 0, crop: bool = True, max_side: int = 640, timeout_s: float = 3.0):
        self.snapshot_calls.append({"seq": seq, "crop": crop, "max_side": max_side})
        if self._snapshot_fn is not None:
            return self._snapshot_fn(self.index, seq)
        return {"stream_index": self.index, "seq": seq}, b"\xff\xd8\xff\xe0FAKEJPEG\xff\xd9"


def _make_frame(seq: int, wall_ms: float, dets: list[Any], src_w: int = 1280, src_h: int = 720, infer_ms: float = 12.5):
    ensure_vision_base()
    from vision_base.letterbox import fit
    from vision_base.types import FrameResult

    geom = fit(src_w, src_h, 640, 640) if src_w > 0 and src_h > 0 else type("G", (), {"src_w": 0, "src_h": 0, "model_w": 640, "model_h": 640, "scale": 1.0, "pad_x": 0.0, "pad_y": 0.0})()
    return FrameResult("cam-01", seq, wall_ms, geom, dets, infer_ms, 1.0)


def _make_det(class_id: int = 0, score: float = 0.85, attrs: tuple[float, ...] = (1.0, 3.0, 3.0)):
    ensure_vision_base()
    from vision_base.types import Detection

    return Detection(0.5, 0.5, 0.2, 0.2, score, class_id, 0, (), attrs)


def _make_ev(ev_type: str, seq: int, wall_ms: float = 1000.0, fields: dict | None = None):
    ensure_vision_base()
    from vision_base.types import Event

    return Event("cam-01", seq, wall_ms, "temporal_debounce", ev_type, 0, fields or {})


def test_isolated_import_no_http_no_pil_and_init_starts_zero_threads() -> None:
    """Slice-safe B01 check: importing fire_smoke_app.app never loads http.server/PIL; __init__ spawns 0 threads."""
    code = (
        "import sys, threading;"
        "import fire_smoke_app.app as a;"
        "assert 'http.server' not in sys.modules, 'http.server leaked';"
        "assert 'PIL' not in sys.modules, 'PIL leaked';"
        "t0 = threading.active_count();"
        "app = a.FireSmokeApp();"
        "assert threading.active_count() == t0, '__init__ started threads';"
        "print('OK')"
    )
    out = subprocess.check_output([sys.executable, "-c", code], cwd=str(ROOT), text=True)
    assert out.strip() == "OK"


def test_class_labels_match_dfire_order_across_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """D-Fire weights emit 0=smoke, 1=fire: app, every backend, and the training data.yaml MUST agree."""
    expected = {0: "smoke", 1: "fire"}
    assert CLASS_LABELS == expected
    for backend in (onnx_yolo, rknn_yolo, trt_yolo):
        assert backend.DEFAULT_CLASSES == CLASS_LABELS, backend.__name__

    def _fake_download(*, local_dir: str, **_: Any) -> None:
        for split in ("train", "val"):
            (Path(local_dir) / split / "images").mkdir(parents=True)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=_fake_download))
    assert yaml.safe_load(prepare_dfire(tmp_path).read_text(encoding="utf-8"))["names"] == expected

    fixture = (ROOT / "tests" / "fixtures" / "valid_alerts.jsonl").read_text(encoding="utf-8")
    fixture_dets = [d for ln in fixture.splitlines() if ln.strip() for d in json.loads(ln)["detections"]]
    assert fixture_dets and all(d["label"] == expected[d["class_id"]] for d in fixture_dets)


@pytest.mark.parametrize(("class_id", "label", "smoke_count", "fire_count"), [(0, "smoke", 1, 0), (1, "fire", 0, 1)])
def test_class_id_counts_in_health_and_published_alert(class_id: int, label: str, smoke_count: int, fire_count: int) -> None:
    fake_mqtt = _FakeMqtt()
    app = FireSmokeApp()
    app.configure(
        {
            "instance_id": "iid-cls", "publish_hz": 100.0, "preview_stream_id": "cam-01",
            "mqtt": {"enabled": True, "host": "127.0.0.1", "port": 1883, "topic_prefix": "vision/fire-smoke"},
            "mqtt_client_factory": lambda **kw: fake_mqtt,
        },
        "rk3588-dev",
    )
    try:
        app.on_frame(_FakeCtx(0, "cam-01"), _make_frame(1, 1000.0, [_make_det(class_id)]))
        health = app.health()
        assert (health["smoke_count"], health["fire_count"]) == (smoke_count, fire_count)
        deadline = time.monotonic() + 2.0
        while not fake_mqtt.sent and time.monotonic() < deadline:
            time.sleep(0.01)
        payload = fake_mqtt.sent[-1][1]
        assert (payload["alarm"]["smoke_count"], payload["alarm"]["fire_count"]) == (smoke_count, fire_count)
        assert [(d["class_id"], d["label"]) for d in payload["detections"]] == [(class_id, label)]
    finally:
        app.close()


def test_analyzers_spec_debounce_m04_counterexamples_and_truncation() -> None:
    """Verify M04 future-flip isolation, stale-frame drop, non-empty clear hits, and <=16/4096B truncation."""
    ensure_vision_base()
    from vision_base.types import StreamSpec

    fake_mqtt = _FakeMqtt()
    app = FireSmokeApp()
    spec = StreamSpec(
        "cam-01", "file:///app/samples/fire_smoke_alert.mp4", score_threshold=0.3499999940395355,
        options={"analyzers": [{"name": "temporal_debounce", "config": {"window_size": 8, "min_hits": 5, "min_confidence": 0.35, "cooldown_s": 5.0}}]},
    )
    assert app.analyzers(spec) == [
        {"name": "temporal_debounce", "config": {"window_size": 8, "min_hits": 5, "min_confidence": to_f32(0.35), "cooldown_s": 5.0}}
    ]
    app.configure(
        {
            "instance_id": "iid-deb-1", "publish_hz": 100.0, "preview_stream_id": "cam-01",
            "mqtt": {"enabled": True, "host": "127.0.0.1", "port": 1883, "topic_prefix": "vision/fire-smoke"},
            "mqtt_client_factory": lambda **kw: fake_mqtt,
        },
        "rk3588-dev",
    )
    try:
        ctx = _FakeCtx(0, "cam-01")
        # 1. Early clear with no geometry skipped (never fabricates dimensions)
        app.on_event(ctx, _make_ev("debounce_clear", seq=0, wall_ms=1000.0))
        time.sleep(0.25)
        assert app.skipped_no_geom_clears == 1 and len(fake_mqtt.sent) == 0

        # 2. M04 counterexample A: inactive frame 0 -> active(10) -> clear(11) -> empty frame 9 => active MUST be False!
        app.on_frame(ctx, _make_frame(0, 1010.0, []))
        app.on_event(ctx, _make_ev("debounce_active", seq=10, wall_ms=2000.0, fields={"consecutive_hits": 5}))
        app.on_event(ctx, _make_ev("debounce_clear", seq=11, wall_ms=2100.0, fields={"consecutive_hits": 0}))
        assert ctx.state["fs"].pending_clear_seq == 11
        app.on_frame(ctx, _make_frame(9, 1900.0, []))
        assert ctx.state["fs"].latest_alarm["active"] is False
        assert ctx.state["fs"].pending_clear_seq == 11  # timer NOT cancelled by seq=9!

        # 3. M04 counterexample B: non-empty frame matching clear(11) with attrs[1]=2 preserves consecutive_hits=2!
        app.on_frame(ctx, _make_frame(11, 2100.0, [_make_det(0, 0.82, (0.0, 2.0, 2.0))]))
        time.sleep(0.08)
        assert app.health()["consecutive_hits"] == 2
        clear_pkts = [p for _, p, _ in fake_mqtt.sent if p["seq"] == 11 and p["alarm"]["active"] is False]
        assert clear_pkts and clear_pkts[-1]["alarm"]["consecutive_hits"] == 2

        # 4. M04 counterexample C: empty frame 12 followed by stale fire frame 8 MUST drop frame 8 untouched!
        app.on_frame(ctx, _make_frame(12, 2200.0, []))
        assert app.health()["last_frame_seq"] == 12 and app.health()["fire_count"] == 0
        app.on_frame(ctx, _make_frame(8, 1800.0, [_make_det(1, 0.95, (1.0, 5.0, 5.0))]))
        h = app.health()
        assert h["last_frame_seq"] == 12 and h["fire_count"] == 0 and app.dropped_stale_frames == 1

        # 5. Full stats before truncation: 25 valid dets + non-finite -> <=16 boxes, <=4096B, valid schema
        dets_25 = [_make_det(i % 2, round(0.50 + i * 0.018, 4), (1.0, 6.0, 6.0)) for i in range(25)]
        dets_25.extend((_make_det(0, float("inf")), _make_det(1, float("nan"))))
        time.sleep(0.02)
        app.on_frame(ctx, _make_frame(20, 3000.0, dets_25))
        time.sleep(0.08)
        last_p = fake_mqtt.sent[-1][1]
        jsonschema.validate(last_p, SCHEMA)
        assert len(json.dumps(last_p, separators=(",", ":")).encode("utf-8")) <= 4096
        assert last_p["alarm"]["smoke_count"] == 13 and last_p["alarm"]["fire_count"] == 12
        assert len(last_p["detections"]) <= 16 and last_p["detections_truncated"] is True and last_p["total_detections"] == 25
    finally:
        app.close()


def test_m03_async_mqtt_connect_shared_close_budget_and_m05_store_semantics() -> None:
    """Verify M03 non-blocking broker connect (refused & no-CONNACK), shared close budget, and M05 LWT + no-refresh."""
    ensure_vision_base()

    # M03: Real TCP server accepting connection and NEVER sending CONNACK -> configure() returns immediately (<0.15s)!
    hang_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    hang_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    hang_srv.bind(("127.0.0.1", 0))
    hang_srv.listen(4)
    hang_port = hang_srv.getsockname()[1]
    accepted: list[socket.socket] = []
    accepted_evt = threading.Event()

    def _accept_loop() -> None:
        hang_srv.settimeout(1.5)
        try:
            c, _ = hang_srv.accept()
            accepted.append(c)
            accepted_evt.set()
        except OSError:
            pass

    threading.Thread(target=_accept_loop, daemon=True).start()
    app_hang = FireSmokeApp()
    t0 = time.monotonic()
    app_hang.configure({"instance_id": "iid-hang", "mqtt": {"enabled": True, "host": "127.0.0.1", "port": hang_port, "topic_prefix": "t"}}, "dev")
    elapsed_hang = time.monotonic() - t0
    assert elapsed_hang < 0.25, f"configure() blocked on no-CONNACK broker: {elapsed_hang}s"
    assert accepted_evt.wait(1.5), "background AlertPublisher never connected to local TCP listener"
    app_hang.close()
    for c in accepted:
        c.close()
    hang_srv.close()

    # M03: Connection-refused port also returns immediately (<0.25s)
    tmp_s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    tmp_s.bind(("127.0.0.1", 0))
    dead_port = tmp_s.getsockname()[1]
    tmp_s.close()
    app_ref = FireSmokeApp()
    t0 = time.monotonic()
    app_ref.configure({"instance_id": "iid-ref", "mqtt": {"enabled": True, "host": "127.0.0.1", "port": dead_port, "topic_prefix": "t"}}, "dev")
    assert (time.monotonic() - t0) < 0.25
    app_ref.close()

    # M10: Shared close() budget bounds BOTH worker join AND slow client.close(), counting in-flight drop
    slow_cli = _FakeMqtt(publish_delay_s=1.0, close_delay_s=1.0)
    pub = AlertPublisher(host="127.0.0.1", port=1883, client_id="cid-budget", topic_prefix="t", mqtt_client_factory=lambda **kw: slow_cli)
    pub.enqueue({"device_id": "d", "stream_id": "cam-01", "seq": 1}, is_transition=True)
    pub.enqueue({"device_id": "d", "stream_id": "cam-01", "seq": 2}, is_transition=True)
    time.sleep(0.03)
    tc0 = time.monotonic()
    st = pub.close(drain_timeout_s=0.2)
    assert (time.monotonic() - tc0) < 0.75 and st["dropped_shutdown"] >= 2

    # M05: Same-session LWT offline(900) after online(1000) accepted; old session rejected; duplicate seq does NOT refresh TTL
    store = AlertStateStore()
    store.sync_instance("iid-m05")
    assert store.ingest_vb_status({"schema": "vb.status/1", "device_id": "d", "session_id": "sess-1", "online": True, "timestamp": 1000, "streams": []}, expected_device_id="d", expected_stream_id="cam-01") is True
    assert store.ingest_vb_status({"schema": "vb.status/1", "device_id": "d", "session_id": "sess-1", "online": False, "timestamp": 900}, expected_device_id="d", expected_stream_id="cam-01") is True
    assert store.snapshot(instance_id="iid-m05", stream_id="cam-01", ttl_s=5.0, now_mono=1.0)[1] == "stale"
    # New session sess-2 comes online; stale sess-1 message is rejected!
    assert store.ingest_vb_status({"schema": "vb.status/1", "device_id": "d", "session_id": "sess-2", "online": True, "timestamp": 1100, "streams": []}, expected_device_id="d", expected_stream_id="cam-01") is True
    assert store.ingest_vb_status({"schema": "vb.status/1", "device_id": "d", "session_id": "sess-1", "online": False, "timestamp": 1200}, expected_device_id="d", expected_stream_id="cam-01") is False

    alert = {
        "schema": "fire_smoke.alert/1", "device_id": "d", "stream_id": "cam-01", "instance_id": "iid-m05",
        "seq": 5, "timestamp": 1000, "frame_width": 640, "frame_height": 480,
        "alarm": {"active": False, "fire_count": 0, "smoke_count": 0, "max_confidence": 0.0, "consecutive_hits": 0}, "detections": [],
    }
    # M05 4-step: t=0 seq=5 live -> transient UDS outage (clear_display) -> sync same iid-m05 -> t=100 replay seq=5 rejected/stale -> seq=6 live!
    assert store.ingest_alert(alert, expected_device_id="d", expected_stream_id="cam-01", expected_instance_id="iid-m05", now_mono=0.0) is True
    assert store.snapshot(instance_id="iid-m05", stream_id="cam-01", ttl_s=5.0, now_mono=1.0)[1] == "live"
    store.clear_display()
    assert store.snapshot(instance_id="", stream_id="cam-01", ttl_s=5.0, now_mono=2.0)[1] == "stale"
    store.sync_instance("iid-m05")
    assert store.ingest_alert(alert, expected_device_id="d", expected_stream_id="cam-01", expected_instance_id="iid-m05", now_mono=100.0) is False
    assert store.snapshot(instance_id="iid-m05", stream_id="cam-01", ttl_s=5.0, now_mono=100.0)[1] == "stale"
    assert store.ingest_alert({**alert, "seq": 6, "timestamp": 2000}, expected_device_id="d", expected_stream_id="cam-01", expected_instance_id="iid-m05", now_mono=100.0) is True
    assert store.snapshot(instance_id="iid-m05", stream_id="cam-01", ttl_s=5.0, now_mono=101.0)[1] == "live"

    # M05 publisher: reconnect after offline_resync_s MUST NOT reset age of an already-expired record!
    reconn_cli = _FakeMqtt(connected=False)
    pub_exp = AlertPublisher(host="127.0.0.1", port=1883, client_id="cid-exp", topic_prefix="t", mqtt_client_factory=lambda **kw: reconn_cli, ttl_s=0.06, offline_resync_s=0.08)
    pub_exp.enqueue({"device_id": "d", "stream_id": "cam-01", "seq": 77})
    dl_disc = time.monotonic() + 2.0
    while time.monotonic() < dl_disc and pub_exp._disconnected_since is None:
        time.sleep(0.01)
    assert pub_exp._disconnected_since is not None
    time.sleep(0.12)
    reconn_cli.connected = True
    dl_reconn = time.monotonic() + 2.0
    while time.monotonic() < dl_reconn and pub_exp.stats["dropped_ttl"] < 1:
        time.sleep(0.01)
    st_exp = pub_exp.close(drain_timeout_s=0.5)
    assert st_exp["resynced"] == 0 and st_exp["dropped_ttl"] >= 1 and len(reconn_cli.sent) == 0


@pytest.mark.parametrize("lwt_first", [True, False])
@pytest.mark.parametrize("interrupt", [lambda s: None, lambda s: s.sync_instance(""), lambda s: s.clear_display()], ids=["none", "empty_id", "clear_display"])
def test_f3_offline_status_survives_same_instance_and_resets_on_new_one(interrupt: Any, lwt_first: bool) -> None:
    """An empty id or a short outage must not lose instance A's LWT; only a different instance B starts clean."""
    ids = {"expected_device_id": "d", "expected_stream_id": "cam-01"}
    store = AlertStateStore()

    def _times() -> tuple[int, float]:
        return store._vb_status_ts, store._vb_status_mono

    def _status(online: bool, ts: int, now_mono: float) -> bool:
        return store.ingest_vb_status({"schema": "vb.status/1", "device_id": "d", "session_id": "sess-a", "online": online, "timestamp": ts}, **ids, now_mono=now_mono)

    def _alert(iid: str, seq: int) -> bool:
        msg = {
            "schema": "fire_smoke.alert/1", "device_id": "d", "stream_id": "cam-01", "instance_id": iid,
            "seq": seq, "timestamp": 1000, "frame_width": 640, "frame_height": 480,
            "alarm": {"active": False, "fire_count": 0, "smoke_count": 0, "max_confidence": 0.0, "consecutive_hits": 0}, "detections": [],
        }
        return store.ingest_alert(msg, **ids, expected_instance_id=iid, now_mono=10.0)

    def _freshness(iid: str) -> str:
        return store.snapshot(instance_id=iid, stream_id="cam-01", ttl_s=5.0, now_mono=10.1)[1]

    def _go_offline(online_times: tuple[int, float], lwt_mono: float) -> None:
        """Deliver the LWT and the interruption in the chosen order, checking both status times at every step."""
        offline_times = (online_times[0], lwt_mono)  # an LWT carries its older connect time, so the latest timestamp is kept
        assert _times() == online_times
        if lwt_first:
            assert _status(False, 900, lwt_mono) and _times() == offline_times
        before = _times()
        interrupt(store)
        assert _times() == before == (offline_times if lwt_first else online_times)
        if not lwt_first:
            assert _status(False, 900, lwt_mono)
        assert _times() == offline_times

    store.sync_instance("A")
    assert _status(True, 1000, 1.0) and _alert("A", 1) and _freshness("A") == "live"
    _go_offline((1000, 1.0), lwt_mono=2.0)
    store.sync_instance("A")
    assert _times() == (1000, 2.0)
    assert _alert("A", 1) is False  # replayed seq is still rejected
    assert _alert("A", 2) and _freshness("A") == "stale"
    assert _status(True, 1000, 3.0) is False and _freshness("A") == "stale"  # replayed pre-offline heartbeat
    assert _times() == (1000, 2.0)  # a rejected status changes neither time
    assert _status(True, 2000, 4.0) and _freshness("A") == "live"

    _go_offline((2000, 4.0), lwt_mono=5.0)
    assert store._vb_status_ts > 0 and store._vb_status_mono > 0.0
    store.sync_instance("B")
    assert _times() == (0, 0.0)
    assert _alert("B", 1) and _freshness("B") == "live"

    assert _status(True, 3000, 6.0) and _times() == (3000, 6.0)
    assert store._vb_status_ts > 0 and store._vb_status_mono > 0.0
    store.clear_all()
    assert _times() == (0, 0.0)


class _LoopbackMqttStub:
    """Minimal loopback TCP MQTT 3.1.1 protocol stub (CONNACK + QoS1 PUBACK + wire PUBLISH decoder)."""

    def __init__(self) -> None:
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(4)
        self.port = self.srv.getsockname()[1]
        self.received: list[tuple[str, int, dict[str, Any], float]] = []
        self.recv_evt = threading.Event()
        self.subscribed: list[str] = []
        self.disconnects = 0
        self._stop = threading.Event()
        self._mu = threading.Lock()
        self._conns: list[socket.socket] = []
        self._thread = threading.Thread(target=self._accept_loop, name="mqtt-stub", daemon=True)
        self._thread.start()

    def _accept_loop(self) -> None:
        self.srv.settimeout(0.2)
        while not self._stop.is_set():
            try:
                conn, _ = self.srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with self._mu:
                self._conns.append(conn)
            threading.Thread(target=self._handle_conn, args=(conn,), daemon=True).start()

    def _handle_conn(self, conn: socket.socket) -> None:
        buf = bytearray()
        conn.settimeout(0.2)
        try:
            while not self._stop.is_set():
                try:
                    chunk = conn.recv(65536)
                except socket.timeout:
                    continue
                if not chunk:
                    break
                buf.extend(chunk)
                while len(buf) >= 2:
                    mult, val, i = 1, 0, 1
                    while True:
                        if i >= len(buf):
                            break
                        d = buf[i]
                        val += (d & 0x7F) * mult
                        mult *= 128
                        i += 1
                        if not (d & 0x80):
                            break
                    else:
                        break
                    if i > len(buf) or (i <= len(buf) and (buf[i - 1] & 0x80)):
                        break
                    total = i + val
                    if len(buf) < total:
                        break
                    b0 = buf[0]
                    ptype, flags = b0 >> 4, b0 & 0x0F
                    body = bytes(buf[i:total])
                    del buf[:total]
                    if ptype == 1:  # CONNECT -> CONNACK(0)
                        conn.sendall(bytes([0x20, 0x02, 0x00, 0x00]))
                    elif ptype == 3:  # PUBLISH
                        qos = (flags >> 1) & 0x03
                        tlen = struct.unpack_from(">H", body, 0)[0]
                        topic = body[2 : 2 + tlen].decode("utf-8")
                        pos = 2 + tlen
                        if qos == 1:
                            pid = struct.unpack_from(">H", body, pos)[0]
                            pos += 2
                            conn.sendall(struct.pack(">BBH", 0x40, 0x02, pid))
                        payload = json.loads(body[pos:].decode("utf-8"))
                        with self._mu:
                            self.received.append((topic, qos, payload, time.monotonic()))
                        self.recv_evt.set()
                    elif ptype == 8:  # SUBSCRIBE (single filter) -> SUBACK with the requested QoS
                        tlen = struct.unpack_from(">H", body, 2)[0]
                        conn.sendall(bytes([0x90, 0x03]) + body[:2] + body[-1:])
                        self.subscribed.append(body[4 : 4 + tlen].decode("utf-8"))
                    elif ptype == 12:  # PINGREQ -> PINGRESP
                        conn.sendall(bytes([0xD0, 0x00]))
                    elif ptype == 14:  # DISCONNECT
                        self.disconnects += 1
                        return
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def close(self) -> None:
        self._stop.set()
        try:
            self.srv.close()
        except OSError:
            pass
        with self._mu:
            for c in self._conns:
                try:
                    c.close()
                except OSError:
                    pass
        self._thread.join(timeout=1.5)


def test_b2_real_shard_interleavings_m2_distinct_client_ids_and_eviction(tmp_path: Path) -> None:
    """Real Shard 5 barrier-pinned interleavings, paused-launcher rebuild, loopback MQTT TCP stub, and split hook/e2e ms."""
    ensure_vision_base()
    from vision_base.hooks import StreamContext
    from vision_base.shard import Shard
    from vision_base.types import StreamSpec

    # Multi-shard distinct 32-hex worker_uid & client_id
    cids: list[str] = []
    a1, a2 = FireSmokeApp(), FireSmokeApp()
    for a in (a1, a2):
        a.configure({"instance_id": "same-iid", "mqtt": {"enabled": True, "host": "127.0.0.1", "port": 1883, "topic_prefix": "t"}, "mqtt_client_factory": lambda **kw: (cids.append(kw["client_id"]) or _FakeMqtt())}, "dev")
    time.sleep(0.05)
    assert len(a1.worker_uid) == 32 and a1.worker_uid != a2.worker_uid and len(set(cids)) == 2
    a1.close()
    a2.close()

    # 64-item all-transition capacity eviction preserves final clear
    gate = threading.Event()
    bm = _FakeMqtt()
    orig_pub = bm.publish
    bm.publish = lambda t, p, qos=1, timeout_s=0.5: (gate.wait(2.0), orig_pub(t, p, qos, timeout_s))[1]  # type: ignore[method-assign]
    pub = AlertPublisher(host="127.0.0.1", port=1883, client_id="cid-ev", topic_prefix="t", mqtt_client_factory=lambda **kw: bm)
    for i in range(70):
        pub.enqueue({"device_id": "d", "stream_id": "cam-01", "seq": i, "alarm": {"active": i != 69}}, is_transition=True, is_clear=(i == 69))
    gate.set()
    st_ev = pub.close(drain_timeout_s=1.5)
    assert st_ev["dropped_queue"] > 0 and 69 in [p["seq"] for _, p, _ in bm.sent]

    # Real Shard 5 barrier-pinned interleavings + real loopback TCP MQTT 3.1.1 stub + split hook_ms vs e2e_ms
    mqtt_stub = _LoopbackMqttStub()
    prev_dir = tmp_path / "sh_prev"
    prev_dir.mkdir()
    lease_p = tmp_path / "sh.lease"
    lease_p.write_text(json.dumps({"instance_id": "iid-b2"}))
    app = FireSmokeApp()
    app.configure({
        "instance_id": "iid-b2", "publish_hz": 100.0, "preview_stream_id": "cam-01",
        "preview_dir": str(prev_dir), "lease_path": str(lease_p),
        "mqtt": {"enabled": True, "host": "127.0.0.1", "port": mqtt_stub.port, "topic_prefix": "vision/fire-smoke"},
    }, "rk-b2")

    # Wait until real MqttClient establishes TCP session + CONNACK with loopback stub
    dl_conn = time.monotonic() + 3.0
    while time.monotonic() < dl_conn:
        if app._publisher is not None and app._publisher._client is not None and app._publisher._client.connected:
            break
        time.sleep(0.02)
    assert app._publisher is not None and app._publisher._client is not None and app._publisher._client.connected

    trace: list[tuple[str, Any]] = []
    hook_mu = threading.Lock()
    hook_durations_ms_by_seq: dict[int, float] = {}
    hook_done_events: dict[int, threading.Event] = {}
    hold_seq: dict[Any, tuple[threading.Event, threading.Event]] = {}
    orig_on_frame = app.on_frame
    orig_on_event = app.on_event

    def traced_on_frame(c: Any, r: Any):
        t0 = time.monotonic()
        if r.seq in hold_seq:
            entered, release = hold_seq[r.seq]
            entered.set()
            release.wait(2.0)
        trace.append(("frame", r.seq))
        out = orig_on_frame(c, r)
        dur_ms = (time.monotonic() - t0) * 1000.0
        with hook_mu:
            hook_durations_ms_by_seq[r.seq] = dur_ms
            done_ev = hook_done_events.setdefault(r.seq, threading.Event())
        done_ev.set()
        return out

    def traced_on_event(c: Any, e: Any):
        if ("ev", e.seq) in hold_seq:
            entered, release = hold_seq[("ev", e.seq)]  # type: ignore[index]
            entered.set()
            release.wait(2.0)
        trace.append(("event", e.type, e.seq))
        return orig_on_event(c, e)

    app.on_frame = traced_on_frame  # type: ignore[method-assign]
    app.on_event = traced_on_event  # type: ignore[method-assign]

    snap_seq_override = {"seq": 0}

    class _FakeRt:
        def snapshot(self, stream_index: int, seq: int = 0, **kw: Any):
            return {"stream_index": stream_index, "seq": snap_seq_override["seq"]}, b"\xff\xd8\xff\xd9"

    shard = Shard(0, app, type("P", (), {"submit": lambda self, *a, **k: None})(), runtime_argv=["/bin/false"], runtime_cfg={}, state_dir=str(tmp_path / "sh"), restart_backoff_s=0.05)
    ctx = StreamContext(0, StreamSpec("cam-01", "file:///app/samples/fire_smoke_alert.mp4"), runtime=_FakeRt())  # type: ignore[arg-type]
    shard.contexts[0] = ctx
    shard._active.add(0)
    shard.hello = type("H", (), {"backend": "rknn", "attr_names": ()})()
    shard._hook_thread = threading.Thread(target=shard._hook_loop, daemon=True)
    shard._hook_thread.start()

    try:
        # Interleaving 1: Hold on_frame(0) -> enqueue frame(1) then frame(2) -> slot overwrites 1 (dropped==1), delivers 2!
        e0, r0 = threading.Event(), threading.Event()
        hold_seq[0] = (e0, r0)
        shard._on_frame(0, _make_frame(0, 1000.0, [_make_det(0, 0.85, (0.0, 1.0, 1.0))], infer_ms=14.0))
        assert e0.wait(2.0)
        shard._on_frame(0, _make_frame(1, 1010.0, [_make_det(0, 0.86, (0.0, 1.0, 1.0))]))
        shard._on_frame(0, _make_frame(2, 1020.0, [_make_det(0, 0.88, (0.0, 2.0, 2.0))]))
        r0.set()
        dl = time.monotonic() + 2.0
        while time.monotonic() < dl and app.health()["last_frame_seq"] != 2:
            time.sleep(0.01)
        assert shard.hook_frames_dropped.get(0, 0) == 1
        assert ("frame", 1) not in trace and ("frame", 2) in trace and app.health()["last_frame_seq"] == 2

        # Interleaving 2: Hold on_frame(3) -> enqueue active(4) then clear(5) -> exact FIFO order + pending_clear_seq==5!
        e3, r3 = threading.Event(), threading.Event()
        hold_seq[3] = (e3, r3)
        shard._on_frame(0, _make_frame(3, 1030.0, []))
        assert e3.wait(2.0)
        shard._on_event(0, _make_ev("debounce_active", seq=4, wall_ms=1040.0, fields={"consecutive_hits": 5}))
        shard._on_event(0, _make_ev("debounce_clear", seq=5, wall_ms=1050.0, fields={"consecutive_hits": 0}))
        r3.set()
        dl = time.monotonic() + 2.0
        while time.monotonic() < dl and ("event", "debounce_clear", 5) not in trace:
            time.sleep(0.01)
        idx_act4 = trace.index(("event", "debounce_active", 4))
        idx_clr5 = trace.index(("event", "debounce_clear", 5))
        assert idx_act4 < idx_clr5 and ctx.state["fs"].pending_clear_seq == 5

        # Interleaving 3: Hold on_event(6) -> enqueue frame(7) + active(7) -> FIFO event(7) runs BEFORE frame(7) -> alarm_active=True & TCP MQTT stub receives!
        e6, r6 = threading.Event(), threading.Event()
        hold_seq[("ev", 6)] = (e6, r6)  # type: ignore[index]
        shard._on_event(0, _make_ev("debounce_clear", seq=6, wall_ms=1060.0, fields={"consecutive_hits": 0}))
        assert e6.wait(2.0)
        t_submit = time.monotonic()
        shard._on_frame(0, _make_frame(7, 1070.0, [_make_det(0, 0.93, (1.0, 5.0, 5.0))], infer_ms=14.5))
        shard._on_event(0, _make_ev("debounce_active", seq=7, wall_ms=1070.0, fields={"consecutive_hits": 5}))
        r6.set()
        dl = time.monotonic() + 2.0
        while time.monotonic() < dl:
            with mqtt_stub._mu:
                active_pkts = [(tp, q, pl, rx_t) for tp, q, pl, rx_t in mqtt_stub.received if pl.get("seq") == 7 and pl.get("alarm", {}).get("active") is True]
            if active_pkts and ("frame", 7) in trace:
                break
            time.sleep(0.005)
        assert ("frame", 7) in trace and trace.index(("event", "debounce_active", 7)) < trace.index(("frame", 7))
        assert app.health()["alarm_active"] is True

        # Verify real wire-decoded TCP MQTT PUBLISH payload for seq=7 active transition!
        assert active_pkts, f"expected seq=7 active PUBLISH over TCP, got {mqtt_stub.received}"
        tp_rx, qos_rx, pl_rx, _ = active_pkts[-1]
        assert tp_rx == "vision/fire-smoke/rk-b2/cam-01" and qos_rx == 1
        jsonschema.validate(pl_rx, SCHEMA)
        assert pl_rx["schema"] == "fire_smoke.alert/1" and pl_rx["instance_id"] == "iid-b2" and pl_rx["alarm"]["active"] is True

        # Interleaving 4: Frame(9) measures per-seq hook_ms & TCP e2e_ms against independent budgets (no e2e>=hook assumption), then stale frame(8) dropped!
        time.sleep(0.015)
        with hook_mu:
            done_9 = hook_done_events.setdefault(9, threading.Event())
            done_8 = hook_done_events.setdefault(8, threading.Event())
        t_submit_9 = time.monotonic()
        shard._on_frame(0, _make_frame(9, 1090.0, []))
        assert done_9.wait(2.0), "on_frame(9) did not finish in time"
        pkts_9: list[tuple[str, int, dict[str, Any], float]] = []
        dl = time.monotonic() + 2.0
        while time.monotonic() < dl:
            with mqtt_stub._mu:
                pkts_9 = [(tp, q, pl, rx_t) for tp, q, pl, rx_t in mqtt_stub.received if pl.get("seq") == 9]
            if pkts_9:
                break
            time.sleep(0.005)
        assert pkts_9 and app.health()["last_frame_seq"] == 9
        with hook_mu:
            hook_ms_9 = hook_durations_ms_by_seq[9]
        e2e_ms_9 = (pkts_9[-1][3] - t_submit_9) * 1000.0
        budget = shard.hook_budget_status()
        assert 0.0 <= hook_ms_9 < 500.0 and 0.0 < e2e_ms_9 < 2000.0 and "on_frame" in budget["by_method"]
        shard._on_frame(0, _make_frame(8, 1080.0, [_make_det(1, 0.99, (1.0, 6.0, 6.0))]))
        assert done_8.wait(2.0)
        assert app.health()["last_frame_seq"] == 9 and app.health()["fire_count"] == 0 and app.dropped_stale_frames >= 1

        # Interleaving 5: Strict causal timeline: monitor_paused -> runtime_exit -> restart_triggered -> heartbeat_advanced -> monitor_resumed -> launcher_reaped_old -> launcher_spawned_new -> rebuild_done
        timeline: list[str] = []
        timeline_mu = threading.Lock()

        def _rec(step: str) -> None:
            with timeline_mu:
                timeline.append(step)

        shard_restarted_evt = threading.Event()
        orig_start_rt = shard._start_runtime

        def fake_shard_restart() -> None:
            _rec("restart_triggered")
            snap_seq_override["seq"] = 999  # replay returns mismatched seq
            shard_restarted_evt.set()

        shard._start_runtime = fake_shard_restart  # type: ignore[method-assign]

        samples_dir = tmp_path / "l_samples"
        samples_dir.mkdir()
        (samples_dir / "fire_smoke_alert.mp4").write_bytes(b"a")
        board = {
            "device_id": "rk-b2", "stream_id": "cam-01", "backend": "rknn", "model_path": "/app/m.rknn",
            "input_size": 640, "conf_threshold": 0.35, "nms_threshold": 0.45, "publish_hz": 1.0,
            "debouncer": {"window_size": 8, "min_hits": 5, "cooldown_s": 5.0},
            "mqtt": {"host": "127.0.0.1", "port": mqtt_stub.port, "topic_prefix": "vision/fire-smoke"},
        }
        pause_armed = threading.Event()
        monitor_paused_evt = threading.Event()
        monitor_unpaused = threading.Event()
        gen_state: dict[str, Any] = {"spawns": 0, "iid": "", "pid": 71000, "paused_once": False}

        class _MonChild:
            def __init__(self, pid: int, gen: int) -> None:
                self.pid = pid
                self.gen = gen
                self.returncode: int | None = None
                self._fake_pgid_disabled = True
            def poll(self): return self.returncode
            def terminate(self):
                if self.gen == 1:
                    with timeline_mu:
                        if "launcher_reaped_old" not in timeline:
                            timeline.append("launcher_reaped_old")
                self.returncode = 0
            def kill(self): self.returncode = -9
            def wait(self, timeout=None): return 0

        def mon_spawn(cfg_p: str, _env: dict[str, str]):
            gen_state["spawns"] += 1
            gen_state["pid"] += 1
            gen_state["iid"] = json.loads(Path(cfg_p).read_text())["app"]["options"]["instance_id"]
            if gen_state["spawns"] == 2:
                _rec("launcher_spawned_new")
            return _MonChild(gen_state["pid"], gen_state["spawns"])

        def mon_healthz(_h: str, _p: int, _t: float = 1.0):
            if gen_state["spawns"] == 1 and pause_armed.is_set() and not gen_state["paused_once"]:
                gen_state["paused_once"] = True
                _rec("monitor_paused")
                monitor_paused_evt.set()
                monitor_unpaused.wait(3.0)
                _rec("monitor_resumed")
            now_ms = int(time.time() * 1000) + 20
            ah = app.health()
            return {
                "status": "ok", "supervisor": {"pid": gen_state["pid"]},
                "shards": [{
                    "index": 0, "alive": True, "restarts": 0, "app_error": None,
                    "runtime": {"alive": True, "restarts": shard.runtime_restarts if gen_state["spawns"] == 1 else 0},
                    "app": {
                        "instance_id": gen_state["iid"], "stream_id": "cam-01",
                        "sample_seq": ah["sample_seq"], "first_frame_seen": True,
                        "first_frame_wall_ms": now_ms, "last_frame_seq": ah["last_frame_seq"], "last_frame_wall_ms": now_ms,
                    },
                }],
            }

        l_mon = FireSmokeLauncher(
            board, samples_dir=samples_dir, data_dir=tmp_path / "l_data",
            ipc_dir=Path(tempfile.mkdtemp(prefix="fsm-")), private_dir=tmp_path / "l_priv",
            monitor_interval_s=0.02, spawn_fn=mon_spawn, healthz_fn=mon_healthz,
            port_free_fn=lambda _h, _p: True, use_vb_loader=False,
        )
        l_mon.start()
        hb_stop = threading.Event()
        hb_sampler = _RestartGatedHeartbeatSampler(app.health, shard_restarted_evt, lambda: _rec("heartbeat_advanced"))

        def _hb_sampler_loop() -> None:
            while not hb_stop.is_set():
                hb_sampler.step()
                hb_stop.wait(0.01)

        hb_thread = threading.Thread(target=_hb_sampler_loop, name="sim-hb-sampler", daemon=True)
        try:
            iid_old = l_mon.get_status()["active_instance_id"]
            # Step 1: Pause real launcher monitor FIRST before any exit/backoff!
            pause_armed.set()
            assert monitor_paused_evt.wait(2.0), "launcher monitor did not enter paused healthz tick"
            # Step 2: Start independent heartbeat sampler and confirm sample_seq advances while paused
            hb_thread.start()
            assert hb_sampler.pre_evt.wait(2.0), "simulated heartbeat did not advance before exit"
            # Step 3: Trigger runtime exit & shortened 0.05s backoff restart AFTER monitor is paused
            _rec("runtime_exit")
            shard._on_exit(137)
            assert shard_restarted_evt.wait(2.0), "shard did not restart across shortened backoff"
            assert shard.runtime_restarts == 1
            # Step 4: Confirm a health() call initiated AFTER shard_restarted_evt observes sample_seq advance while monitor still paused
            assert hb_sampler.post_evt.wait(2.0), "simulated heartbeat did not advance after restart"
            assert hb_sampler.post_val > hb_sampler.pre_val > hb_sampler.samples[0]
            # Step 5: Mismatched snapshot seq=999 after replay is rejected by preview writer
            app._last_preview_mono = -1e9
            assert app._write_preview_once() is False
            # Step 6: Unpause real launcher monitor -> reaps old generation and spawns new one!
            monitor_unpaused.set()
            dl = time.monotonic() + 3.0
            while time.monotonic() < dl and l_mon.get_status()["active_instance_id"] in ("", iid_old):
                time.sleep(0.02)
            iid_new = l_mon.get_status()["active_instance_id"]
            assert iid_new and iid_new != iid_old
            _rec("rebuild_done")
            assert timeline == [
                "monitor_paused",
                "runtime_exit",
                "restart_triggered",
                "heartbeat_advanced",
                "monitor_resumed",
                "launcher_reaped_old",
                "launcher_spawned_new",
                "rebuild_done",
            ], f"unexpected causal timeline: {timeline}"

            # Direct AlertStateStore generation filtering on TCP-decoded payload with rewritten instance_id
            sub_store = AlertStateStore()
            sub_store.sync_instance(iid_new)
            assert sub_store.ingest_alert({**pl_rx, "instance_id": iid_old}, expected_device_id="rk-b2", expected_stream_id="cam-01", expected_instance_id=iid_new) is False
            assert sub_store.ingest_alert({**pl_rx, "instance_id": iid_new}, expected_device_id="rk-b2", expected_stream_id="cam-01", expected_instance_id=iid_new) is True
        finally:
            hb_stop.set()
            monitor_unpaused.set()
            if hb_thread.is_alive():
                hb_thread.join(timeout=1.0)
            l_mon.stop()
            shard._start_runtime = orig_start_rt  # type: ignore[method-assign]
    finally:
        with shard._cv:
            shard._hook_stop = True
            shard._cv.notify_all()
        shard._hook_thread.join(timeout=2.0)
        app.close()
        mqtt_stub.close()


class _RestartGatedHeartbeatSampler:
    """Checks restart_evt BEFORE calling health_fn() so pre-restart readings can never satisfy post_evt (M10)."""

    def __init__(self, health_fn: Any, restart_evt: threading.Event, on_post_advance: Any) -> None:
        self._health_fn = health_fn
        self._restart_evt = restart_evt
        self._on_post_advance = on_post_advance
        self.pre_evt = threading.Event()
        self.post_evt = threading.Event()
        self.samples: list[int] = []
        self.pre_val = 0
        self.post_val = 0

    def step(self) -> int:
        restarted_before_sample = self._restart_evt.is_set()
        seq_v = int(self._health_fn()["sample_seq"])
        self.samples.append(seq_v)
        if not self.pre_evt.is_set() and len(self.samples) >= 2 and seq_v > self.samples[0]:
            self.pre_val = seq_v
            self.pre_evt.set()
        elif restarted_before_sample and not self.post_evt.is_set() and seq_v > self.pre_val:
            self.post_val = seq_v
            self._on_post_advance()
            self.post_evt.set()
        return seq_v


def test_m10_heartbeat_sampler_rejects_pre_restart_reading_across_preemption() -> None:
    """Pre-restart health() reading preempted across restart_evt.set() MUST NOT trigger post_evt; only post-restart call does."""
    restart_evt = threading.Event()
    preempt_entered = threading.Event()
    allow_resume = threading.Event()
    post_events: list[str] = []
    seq = {"n": 0}

    def fake_health() -> dict[str, int]:
        seq["n"] += 1
        val = seq["n"]
        if val == 3:
            preempt_entered.set()
            assert allow_resume.wait(2.0)
        return {"sample_seq": val}

    sampler = _RestartGatedHeartbeatSampler(fake_health, restart_evt, lambda: post_events.append("heartbeat_advanced"))
    assert sampler.step() == 1 and not sampler.pre_evt.is_set()
    assert sampler.step() == 2 and sampler.pre_evt.is_set() and sampler.pre_val == 2

    # Sample #3 starts BEFORE restart_evt is set, then gets preempted while restart happens!
    t = threading.Thread(target=sampler.step, daemon=True)
    t.start()
    assert preempt_entered.wait(2.0)
    restart_evt.set()
    allow_resume.set()
    t.join(timeout=2.0)
    assert not sampler.post_evt.is_set() and post_events == [] and sampler.post_val == 0

    # Sample #4 starts AFTER restart_evt is already set -> now post_evt fires!
    assert sampler.step() == 4
    assert sampler.post_evt.is_set() and sampler.post_val == 4 and post_events == ["heartbeat_advanced"]
