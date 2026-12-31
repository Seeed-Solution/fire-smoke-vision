"""Zero-skip tests for fire_smoke_web 7 routes, M02/M06/m01/B03, 7-step preview scaling, 14-key redaction, and Web->UDS E2E."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

from PIL import Image
import pytest

from fire_smoke_app.state_io import SENSITIVE_QUERY_KEYS, redact_url
from fire_smoke_web.mqtt_client import AlertStateStore, validate_alert_message
from fire_smoke_web.server import FireSmokeWebApp, PREVIEW_MAGIC, create_web_server
from tests._vb_env import ensure_vision_base
from tests.test_vb_fire_smoke_app_events import _LoopbackMqttStub
from tests.test_vb_fire_smoke_launcher import BOARD_CFG, _make_harness

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "ui" / "manifest.json").read_text(encoding="utf-8"))


def _make_jpeg_bytes(w: int = 320, h: int = 180) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (10, 20, 40)).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _write_preview_bin(path: Path, meta: dict, img_bytes: bytes, magic: bytes = PREVIEW_MAGIC) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mb = json.dumps(meta).encode("utf-8")
    path.write_bytes(magic + struct.pack(">I", len(mb)) + mb + img_bytes)


def _http_req(port: int, method: str, path: str, body: bytes | None = None) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=body, method=method)
    if body is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()


def test_exact_7_routes_redaction_14_keys_and_web_uds_timeout_e2e(tmp_path: Path) -> None:
    """Verify 7 routes (no /status, no DELETE), 14-key+userinfo redaction, and Web->UDS 504 E2E recovery/degraded."""
    assert len(SENSITIVE_QUERY_KEYS) == 14
    for key in sorted(SENSITIVE_QUERY_KEYS):
        red = redact_url(f"rtsp://admin:supersecret@10.0.0.1:554/s?{key.upper()}=val123&keep=ok")
        assert "supersecret" not in red and "val123" not in red and "keep=ok" in red and "***@10.0.0.1:554" in red
    assert "topsecret" not in redact_url("rtsp://u:p@10.0.0.1/s?%70%61%73%73%77%6f%72%64=topsecret")

    launcher, _ = _make_harness(tmp_path / "r7")
    launcher.start()
    web = FireSmokeWebApp(manifest=MANIFEST, board_cfg=BOARD_CFG, ipc_dir=launcher.ipc_dir)
    srv = create_web_server(web, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        c, h, b = _http_req(port, "GET", "/")
        assert c == 200 and "text/html" in h["content-type"] and b">CONNECTING<" in b
        c, h, b = _http_req(port, "GET", "/tokens.css")
        assert c == 200 and "text/css" in h["content-type"] and len(b) > 100
        assert _http_req(port, "GET", "/api/manifest")[0] == 200
        st = json.loads(_http_req(port, "GET", "/api/state")[2])
        assert st["runtime_phase"] == "running" and st["recovery_origin"] == "normal" and st["active_instance_id"]
        assert _http_req(port, "GET", "/status")[0] == 404
        assert _http_req(port, "DELETE", "/api/rtsp")[0] == 405
        assert _http_req(port, "GET", "/api/frame.jpg")[0] == 503
        assert _http_req(port, "GET", "/api/switch?name=normal_scene")[0] == 200
        assert _http_req(port, "GET", "/api/switch?name=nope")[0] == 404
        assert _http_req(port, "POST", "/api/rtsp", b"x" * 4097)[0] == 413
        assert _http_req(port, "POST", "/api/rtsp", b"{bad")[0] == 400
        r_set = json.loads(_http_req(port, "POST", "/api/rtsp", json.dumps({"url": "rtsp://u:pw@10.0.0.8/live?token=abc"}).encode())[2])
        assert "pw" not in r_set["rtsp_url_redacted"] and "abc" not in r_set["rtsp_url_redacted"]
        assert _http_req(port, "GET", "/api/switch?name=normal_scene")[0] == 200
        r_clr = json.loads(_http_req(port, "POST", "/api/rtsp", json.dumps({"url": ""}).encode())[2])
        assert r_clr["active_source"] == "normal_scene"
    finally:
        srv.shutdown()
        srv.server_close()
        launcher.stop()

    # Web->UDS E2E 504 -> restored_previous, degraded, and status_unavailable
    l_e2e, _ = _make_harness(tmp_path / "e2e_rec", fail_ready_on={2}, slow_ready_on={2: 0.08}, ready_timeout_s=0.30)
    l_e2e.start()
    w_e2e = FireSmokeWebApp(manifest=MANIFEST, board_cfg=BOARD_CFG, ipc_dir=l_e2e.ipc_dir, switch_timeout_s=0.05)
    try:
        assert w_e2e.proxy_switch({"action": "switch", "name": "normal_scene"})[0] == 504
        dl = time.monotonic() + 2.0
        while time.monotonic() < dl:
            st_f = w_e2e.get_api_state()
            if not st_f["switch_in_progress"] and st_f["runtime_phase"] == "running":
                break
            time.sleep(0.04)
        assert st_f["runtime_phase"] == "running" and st_f["recovery_origin"] == "restored_previous"
    finally:
        l_e2e.stop()
    assert w_e2e.get_api_state()["runtime_phase"] == "status_unavailable"

    l_deg, _ = _make_harness(tmp_path / "e2e_deg", fail_ready_on={2, 3, 4}, slow_ready_on={2: 0.08}, ready_timeout_s=0.18)
    l_deg.start()
    w_deg = FireSmokeWebApp(manifest=MANIFEST, board_cfg=BOARD_CFG, ipc_dir=l_deg.ipc_dir, switch_timeout_s=0.05)
    try:
        assert w_deg.proxy_switch({"action": "switch", "name": "normal_scene"})[0] == 504
        dl = time.monotonic() + 2.0
        while time.monotonic() < dl:
            st_d = w_deg.get_api_state()
            if st_d["runtime_phase"] == "degraded" and not st_d["switch_in_progress"]:
                break
            time.sleep(0.04)
        assert st_d["runtime_phase"] == "degraded"
    finally:
        l_deg.stop()


def test_m02_web_concurrent_status_barrier_and_disabled_mqtt_freshness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify M02 late UDS response A (success or failure) never overwrites newer B; disabled MQTT uses last_frame_wall_ms."""
    import fire_smoke_web.server as srv_mod

    web = FireSmokeWebApp(manifest=MANIFEST, board_cfg=BOARD_CFG, ipc_dir=tmp_path / "m02_ipc")
    a_entered, a_release = threading.Event(), threading.Event()
    calls = {"n": 0}
    mode = {"a": "old_iid"}

    def fake_uds(_sock: str, _m: str, _t: str, _b: Any, _to: float):
        calls["n"] += 1
        idx = calls["n"]
        if idx in (1, 3):
            a_entered.set()
            a_release.wait(2.0)
            if mode["a"] == "fail":
                raise OSError("late A fail")
            return 200, {"active_instance_id": "iid-OLD", "stream_id": "cam-01", "runtime_phase": "running"}
        return 200, {"active_instance_id": "iid-NEW", "stream_id": "cam-01", "runtime_phase": "running"}

    monkeypatch.setattr(srv_mod, "_uds_http_request", fake_uds)
    t_a = threading.Thread(target=web.fetch_backend_status, daemon=True)
    t_a.start()
    assert a_entered.wait(2.0)
    res_b = web.fetch_backend_status()
    assert res_b is not None and res_b["active_instance_id"] == "iid-NEW"
    a_release.set()
    t_a.join(timeout=2.0)
    assert web._last_instance_id == "iid-NEW"

    # Now repeat where late A fails -> MUST NOT clear B!
    a_entered.clear()
    a_release.clear()
    mode["a"] = "fail"
    t_a2 = threading.Thread(target=web.fetch_backend_status, daemon=True)
    t_a2.start()
    assert a_entered.wait(2.0)
    web.fetch_backend_status()
    a_release.set()
    t_a2.join(timeout=2.0)
    assert web._last_instance_id == "iid-NEW"

    # Disabled MQTT freshness strictly from last_frame_wall_ms
    monkeypatch.undo()
    l_nm, _ = _make_harness(tmp_path / "nomqtt", env={"MQTT_HOST": "none"})
    l_nm.start()
    w_nm = FireSmokeWebApp(manifest=MANIFEST, board_cfg=BOARD_CFG, ipc_dir=l_nm.ipc_dir)
    try:
        l_nm.app_health = {"sample_seq": 5, "last_frame_wall_ms": 0}
        s0 = w_nm.get_api_state(now_wall_ms=10000)
        assert s0["state_freshness"] == "mqtt_disabled" and s0["payload"] == {} and s0["detections_available"] is False
        l_nm.app_health = {"sample_seq": 6, "last_frame_wall_ms": 9000, "last_frame_seq": 2, "alarm_active": True, "fire_count": 1, "smoke_count": 0, "max_confidence": 0.9, "consecutive_hits": 5, "frame_width": 1280, "frame_height": 720}
        assert w_nm.get_api_state(now_wall_ms=10000)["state_freshness"] == "mqtt_disabled"
        l_nm.app_health["sample_seq"] = 999
        assert w_nm.get_api_state(now_wall_ms=20000)["state_freshness"] == "stale"
    finally:
        l_nm.stop()


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_web_main_exits_zero_on_signal_and_disconnects_mqtt(tmp_path: Path, sig: signal.Signals) -> None:
    """F4: a real server process stops promptly with code 0, even with a client connection still open."""
    ensure_vision_base()
    import vision_base

    board = tmp_path / "config.yaml"
    board.write_text(json.dumps(BOARD_CFG), encoding="utf-8")
    broker = _LoopbackMqttStub()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = {
        **os.environ, "MQTT_HOST": "127.0.0.1", "MQTT_PORT": str(broker.port),
        "PYTHONPATH": os.pathsep.join([str(ROOT), str(Path(vision_base.__file__).parents[1]), os.environ.get("PYTHONPATH", "")]),
    }
    cmd = [sys.executable, "-m", "fire_smoke_web.server", "--board", str(board), "--host", "127.0.0.1", "--port", str(port), "--ipc-dir", str(tmp_path)]
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and proc.poll() is None:
            try:
                if len(broker.subscribed) == 2 and _http_req(port, "GET", "/api/manifest")[0] == 200:
                    break
            except OSError:
                pass
            time.sleep(0.05)
        else:
            raise AssertionError(f"server not ready: subscribed={broker.subscribed}, returncode={proc.poll()}")
        with socket.create_connection(("127.0.0.1", port), timeout=2.0):
            proc.send_signal(sig)
            out, _ = proc.communicate(timeout=6.0)
        assert proc.returncode == 0, out
        assert "Traceback" not in out
        deadline = time.monotonic() + 1.0
        while not broker.disconnects and time.monotonic() < deadline:
            time.sleep(0.01)
        assert broker.disconnects == 1
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        broker.close()


def test_m06_preview_full_metadata_validation_pixel_scaling_and_concurrency(tmp_path: Path) -> None:
    """Verify M06 full meta validation (missing seq/dims/alarm/bad box -> 503), 1920x1080->1280x720 scaling, max_inflight=8."""
    launcher, _ = _make_harness(tmp_path / "prv")
    launcher.start()
    web = FireSmokeWebApp(manifest=MANIFEST, board_cfg=BOARD_CFG, ipc_dir=launcher.ipc_dir, read_deadline_s=0.25)
    try:
        iid = launcher.get_status()["active_instance_id"]
        prv = launcher.ipc_dir / "preview" / "preview.bin"
        jpg = _make_jpeg_bytes(1280, 720)

        def _fresh_good() -> dict:
            return {
                "instance_id": iid, "stream_id": "cam-01", "seq": 1, "ts_ms": int(time.time() * 1000),
                "frame_width": 1920, "frame_height": 1080,
                "alarm": {"active": True, "fire_count": 1, "smoke_count": 0, "max_confidence": 0.9, "consecutive_hits": 5},
                "detections": [{"label": "fire", "confidence": 0.9, "bbox": {"x": 300, "y": 150, "w": 300, "h": 150}}],
            }

        # Minor M06: Fresh wall-clock timestamp -> first assert valid baseline returns HTTP 200 + valid JPEG, then mutate each field -> 503!
        srv = create_web_server(web, host="127.0.0.1", port=0, max_inflight=8)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            _write_preview_bin(prv, _fresh_good(), jpg)
            c_ok, h_ok, b_ok = _http_req(port, "GET", "/api/frame.jpg")
            assert c_ok == 200 and h_ok["content-type"] == "image/jpeg"
            with Image.open(io.BytesIO(b_ok)) as im_ok:
                assert im_ok.format == "JPEG" and im_ok.size == (1280, 720)

            for omit_key in ("seq", "frame_width", "frame_height", "alarm"):
                bad_m = {k: v for k, v in _fresh_good().items() if k != omit_key}
                _write_preview_bin(prv, bad_m, jpg)
                assert _http_req(port, "GET", "/api/frame.jpg")[0] == 503, f"should reject missing {omit_key}"
            for bad_alarm in (
                {"active": False, "fire_count": -1, "smoke_count": 0, "max_confidence": 0.0},
                {"active": False, "fire_count": 0, "smoke_count": True, "max_confidence": 0.0},
                {"active": True, "fire_count": 1, "smoke_count": 0, "max_confidence": float("nan")},
                {"active": True, "fire_count": 1, "smoke_count": 0, "max_confidence": 1.5},
                {"active": True, "fire_count": 1, "smoke_count": 0, "max_confidence": "bad"},
            ):
                _write_preview_bin(prv, {**_fresh_good(), "alarm": bad_alarm}, jpg)
                assert _http_req(port, "GET", "/api/frame.jpg")[0] == 503
            for bad_box in (
                [{"label": [], "confidence": 0.9, "bbox": {"x": 1, "y": 1, "w": 10, "h": 10}}],
                [{"label": 123, "confidence": 0.9, "bbox": {"x": 1, "y": 1, "w": 10, "h": 10}}],
                [{"label": "cat", "confidence": 0.9, "bbox": {"x": 1, "y": 1, "w": 10, "h": 10}}],
                [{"label": "fire", "confidence": 0.9, "bbox": {"x": -5, "y": 1, "w": 10, "h": 10}}],
                [{"label": "fire", "confidence": 1.5, "bbox": {"x": 1, "y": 1, "w": 10, "h": 10}}],
            ):
                _write_preview_bin(prv, {**_fresh_good(), "detections": bad_box}, jpg)
                assert _http_req(port, "GET", "/api/frame.jpg")[0] == 503

            # Independent clock boundary test: future >500ms & stale >5000ms rejected
            fixed_now = 1_700_000_000_000
            good_fixed = {**_fresh_good(), "ts_ms": fixed_now}
            _write_preview_bin(prv, {**good_fixed, "ts_ms": fixed_now + 600}, jpg)
            assert web.read_and_render_preview(now_wall_ms=fixed_now) is None
            _write_preview_bin(prv, {**good_fixed, "ts_ms": fixed_now - 6000}, jpg)
            assert web.read_and_render_preview(now_wall_ms=fixed_now) is None

            # Pixel-level scaling assertion: 1920x1080 box (300,150,w=300,h=150) -> 1280x720 scaled box (200,100)-(400,200)!
            _write_preview_bin(prv, good_fixed, jpg)
            rendered = web.read_and_render_preview(now_wall_ms=fixed_now)
            assert rendered is not None
            with Image.open(io.BytesIO(rendered)) as im:
                assert im.size == (1280, 720)
                r_scaled, _, b_scaled = im.getpixel((300, 100))
                r_unscaled, _, _ = im.getpixel((600, 300))
                assert r_scaled > 180 and r_scaled > b_scaled + 80 and r_unscaled < 50

            # Pre-thread max_inflight=8 -> 9th gets 503
            holders: list[socket.socket] = []
            try:
                for _ in range(8):
                    s = socket.create_connection(("127.0.0.1", port), timeout=1.0)
                    s.sendall(b"GET /api/manifest ")
                    holders.append(s)
                time.sleep(0.03)
                s9 = socket.create_connection(("127.0.0.1", port), timeout=1.0)
                assert b"503 Service Unavailable" in s9.recv(1024) and srv.shed >= 1
                s9.close()
            finally:
                for s in holders:
                    s.close()
        finally:
            srv.shutdown()
            srv.server_close()
    finally:
        launcher.stop()


def test_m01_minor_index_html_js_real_http_uds_e2e_and_b03_multistage_dockerfiles(tmp_path: Path) -> None:
    """Verify m01 index.html reqSeq + REAL Node->HTTP->UDS E2E (504 recovery, degraded, disconnect) + B03 Dockerfiles."""
    html = (ROOT / "sensecraft_showcase" / "index.html").read_text(encoding="utf-8")
    assert 'id="status-badge" class="sc-status-badge sc-status-disabled">CONNECTING</span>' in html
    script = html.split("<script>", 1)[1].split("</script>", 1)[0]

    # Part A: Real Node index.html -> real create_web_server HTTP -> real FireSmokeLauncher UDS (504 recovery + degraded + disconnect)
    l_rec, _ = _make_harness(tmp_path / "b2u_rec", fail_ready_on={2}, slow_ready_on={2: 0.08}, ready_timeout_s=0.30)
    l_rec.start()
    w_rec = FireSmokeWebApp(manifest=MANIFEST, board_cfg=BOARD_CFG, ipc_dir=l_rec.ipc_dir, switch_timeout_s=0.05)
    srv_rec = create_web_server(w_rec, host="127.0.0.1", port=0)
    p_rec = srv_rec.server_address[1]
    threading.Thread(target=srv_rec.serve_forever, daemon=True).start()

    l_deg, _ = _make_harness(tmp_path / "b2u_deg", fail_ready_on={2, 3, 4}, slow_ready_on={2: 0.08}, ready_timeout_s=0.18)
    l_deg.start()
    w_deg = FireSmokeWebApp(manifest=MANIFEST, board_cfg=BOARD_CFG, ipc_dir=l_deg.ipc_dir, switch_timeout_s=0.05)
    srv_deg = create_web_server(w_deg, host="127.0.0.1", port=0)
    p_deg = srv_deg.server_address[1]
    threading.Thread(target=srv_deg.serve_forever, daemon=True).start()

    node_e2e = r"""
const vm = require("vm");
function runPage(baseUrl) {
  function makeEl(id, t = "") { return { id, textContent: t, innerHTML: "", className: "", value: "", disabled: false, dataset: {}, children: [], classList: { _s: new Set(), add(c){this._s.add(c)}, toggle(c,o){o?this._s.add(c):this._s.delete(c)} }, appendChild(c){this.children.push(c)}, addEventListener(){}, querySelectorAll(){return this.children} }; }
  const els = Object.fromEntries(["status-badge","lang-btn","app-title","app-subtitle","meta-line","live-frame","source-bar","rtsp-input","rtsp-hint","source-error","rtsp-error","backend-tag","kpi-grid","det-tbody"].map(k => [k, makeEl(k, k === "status-badge" ? "CONNECTING" : "")]));
  const ctx = {
    location: { search: "?lang=en", href: baseUrl + "/?lang=en" }, navigator: { language: "en" },
    URL, URLSearchParams, history: { replaceState(){} },
    document: { documentElement: { lang: "en" }, title: "", getElementById: (id) => els[id] || makeEl(id), querySelectorAll: () => [], createElement: () => makeEl("btn") },
    setInterval: () => 1,
    fetch: (url, opts) => globalThis.fetch(url.startsWith("http") ? url : baseUrl + url, opts),
  };
  vm.createContext(ctx);
  vm.runInContext(process.env.INDEX_JS, ctx);
  return { ctx, els };
}
(async () => {
  // 1. Live HTTP->UDS 504 -> poll GET /api/state -> restored_previous
  const p1 = runPage(process.env.URL_REC);
  await p1.ctx.switchSource("normal_scene");
  if (!p1.els["rtsp-error"].textContent.includes("/api/state")) throw new Error("expected 504 hint");
  for (let i = 0; i < 40; i++) {
    await p1.ctx.refreshState();
    if (p1.els["source-error"].textContent.includes("restored_previous")) break;
    await new Promise(r => setTimeout(r, 40));
  }
  if (!p1.els["source-error"].textContent.includes("restored_previous")) throw new Error("never saw restored_previous: " + p1.els["source-error"].textContent);

  // 2. Live HTTP->UDS 504 -> double fail -> DEGRADED
  const p2 = runPage(process.env.URL_DEG);
  await p2.ctx.switchSource("normal_scene");
  for (let i = 0; i < 40; i++) {
    await p2.ctx.refreshState();
    if (p2.els["status-badge"].textContent === "DEGRADED") break;
    await new Promise(r => setTimeout(r, 40));
  }
  if (p2.els["status-badge"].textContent !== "DEGRADED") throw new Error("never saw DEGRADED: " + p2.els["status-badge"].textContent);

  // 3. m01: Out-of-order failure (Req 2 fails STALE before Req 1 resolves NORMAL -> stays STALE)
  const p3 = runPage(process.env.URL_REC);
  let resolveOld; let n = 0;
  p3.ctx.fetch = () => {
    n += 1;
    if (n === 1) return new Promise(r => { resolveOld = () => r({ ok: true, status: 200, json: async () => ({ runtime_phase: "running", state_freshness: "live", sources: [], payload: { device_id: "d", timestamp: 1000, alarm: { active: false, consecutive_hits: 0 }, detections: [] } }) }); });
    return Promise.reject(new Error("conn lost"));
  };
  const r1 = p3.ctx.refreshState();
  const r2 = p3.ctx.refreshState();
  await r2;
  if (p3.els["status-badge"].textContent !== "STALE") throw new Error("expected STALE");
  resolveOld();
  await r1;
  if (p3.els["status-badge"].textContent !== "STALE") throw new Error("late NORMAL overwrote STALE");
  console.log("E2E_JS_OK");
})().catch(e => { console.error(e); process.exit(1); });
"""
    try:
        res = subprocess.run(
            ["node", "-e", node_e2e],
            env={**dict(__import__("os").environ), "INDEX_JS": script, "URL_REC": f"http://127.0.0.1:{p_rec}", "URL_DEG": f"http://127.0.0.1:{p_deg}"},
            capture_output=True, text=True, timeout=15.0,
        )
        assert res.returncode == 0 and "E2E_JS_OK" in res.stdout, f"stdout={res.stdout}\nstderr={res.stderr}"
    finally:
        srv_rec.shutdown()
        srv_rec.server_close()
        l_rec.stop()
        srv_deg.shutdown()
        srv_deg.server_close()
        l_deg.stop()

    # M10: Real client TCP disconnect during in-flight HTTP /api/switch -> UDS switch converges -> real GET /api/state reconciles & no lingering 409!
    in_flight_entered = threading.Event()
    in_flight_release = threading.Event()
    l_disc, _ = _make_harness(tmp_path / "b2u_disc", ready_timeout_s=2.0)
    orig_hz_disc = l_disc.healthz_fn
    sw_n = {"n": 0}

    def gated_hz(h: str, p: int, t: float = 1.0):
        if l_disc.switch_in_progress and l_disc.source_epoch >= 2 and sw_n["n"] == 0:
            sw_n["n"] = 1
            in_flight_entered.set()
            in_flight_release.wait(2.0)
        return orig_hz_disc(h, p, t)

    l_disc.healthz_fn = gated_hz
    l_disc.start()
    w_disc = FireSmokeWebApp(manifest=MANIFEST, board_cfg=BOARD_CFG, ipc_dir=l_disc.ipc_dir, switch_timeout_s=2.0)
    srv_disc = create_web_server(w_disc, host="127.0.0.1", port=0)
    p_disc = srv_disc.server_address[1]
    threading.Thread(target=srv_disc.serve_forever, daemon=True).start()
    try:
        iid_before = json.loads(_http_req(p_disc, "GET", "/api/state")[2])["active_instance_id"]
        raw_cli = socket.create_connection(("127.0.0.1", p_disc), timeout=2.0)
        raw_cli.sendall(b"GET /api/switch?name=normal_scene HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        assert in_flight_entered.wait(2.0), "switch never reached in-flight state"
        # Forcibly close client TCP connection mid-flight before any HTTP response!
        raw_cli.close()
        in_flight_release.set()
        st_conv: dict = {}
        dl = time.monotonic() + 3.0
        while time.monotonic() < dl:
            c_st, _, b_st = _http_req(p_disc, "GET", "/api/state")
            assert c_st == 200
            st_conv = json.loads(b_st)
            if not st_conv["switch_in_progress"] and st_conv["runtime_phase"] == "running" and st_conv["active_source"] == "normal_scene":
                break
            time.sleep(0.03)
        assert st_conv["active_source"] == "normal_scene" and st_conv["active_instance_id"] != iid_before
        assert json.loads(l_disc.state_path.read_text())["active_source"]["key"] == "normal_scene"
        assert _http_req(p_disc, "GET", "/api/switch?name=fire_smoke_alert")[0] == 200
    finally:
        in_flight_release.set()
        srv_disc.shutdown()
        srv_disc.server_close()
        l_disc.stop()

    # B03: Multi-stage ABI-matched Dockerfiles have ZERO pip in runtime stage & readable /opt/fs-deps for UID 10001
    for name, base, builder in (
        ("Dockerfile.rk", "vb-base-rk:0.2.0", "debian:bookworm-slim"),
        ("Dockerfile.jetson", "vb-base-jetson:0.2.0", "ubuntu:22.04"),
    ):
        txt = (ROOT / name).read_text(encoding="utf-8")
        assert f"ARG BASE_IMAGE={base}" in txt and f"ARG BUILDER_IMAGE={builder}" in txt
        stages = txt.split("FROM ")
        assert len(stages) == 3, f"{name} must be 2-stage multi-stage build"
        runtime_stage = stages[2]
        assert "pip" not in runtime_stage, f"{name} runtime stage must NOT invoke pip!"
        assert "COPY --from=deps /opt/fs-deps /opt/fs-deps" in runtime_stage
        assert "PYTHONPATH=/opt/vb/py:/opt/fs-deps:/app" in runtime_stage
        assert "10001" in runtime_stage and "VB_ALLOW_FILE_DIR=/app/samples" in runtime_stage
        assert 'ENTRYPOINT ["python3", "-m", "fire_smoke_app.launcher"]' in runtime_stage
        for forbidden in ("opencv", "rknn-toolkit-lite2", "paho-mqtt", "torch"):
            assert forbidden not in txt
