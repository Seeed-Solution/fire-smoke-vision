"""Independent unprivileged :8082 HTTP showcase server (exact 7 routes, UDS proxy, 7-step preview)."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path
import signal
import socket
import stat
import struct
import tempfile
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageDraw, ImageFont
import yaml

from fire_smoke_app.state_io import redact_url
from .mqtt_client import AlertStateStore, WebMqttSubscriber

ROOT = Path(__file__).resolve().parents[1]
PREVIEW_MAGIC = b"FSPRV01\x00"
MAX_POST_BYTES = 4096
MAX_INFLIGHT = 8
REQ_READ_DEADLINE_S = 2.0
SWITCH_CLIENT_TIMEOUT_S = 35.0
PREVIEW_MAX_BYTES = 900 * 1024
PREVIEW_MAX_DETS = 100
PREVIEW_FUTURE_TOLERANCE_MS = 500
PREVIEW_TTL_MS = 5000
PREVIEW_MAX_DIM = 1920
PREVIEW_MAX_PIXELS = 2_073_600
DEFAULT_IPC_DIR = "/run/fire-smoke-ipc"
_MQTT_DISABLED = frozenset({"none", "off", "disabled", "false"})


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    s = hex_color.lstrip("#")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)) if len(s) == 6 else (143, 195, 31)


def _load_font(font_px: int) -> Any:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(path, font_px)
        except OSError:
            continue
    return ImageFont.load_default()


def _uds_http_request(sock_path: str, method: str, target: str, body: dict[str, Any] | None, timeout_s: float) -> tuple[int, dict[str, Any]]:
    """Send one HTTP/1.1 request over UDS with explicit monotonic deadline."""
    deadline = time.monotonic() + timeout_s
    raw_body = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8") if body is not None else b""
    req = (
        f"{method} {target} HTTP/1.1\r\nHost: localhost\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(raw_body)}\r\nConnection: close\r\n\r\n"
    ).encode("ascii") + raw_body

    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            raise TimeoutError("uds deadline exceeded")
        s.settimeout(rem)
        s.connect(sock_path)
        s.sendall(req)

        buf = bytearray()
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError("uds read deadline exceeded")
            s.settimeout(rem)
            chunk = s.recv(4096)
            if deadline - time.monotonic() <= 0.0 and not chunk:
                raise TimeoutError("uds read deadline exceeded")
            if not chunk:
                break
            buf.extend(chunk)
            if len(buf) > 256 * 1024:
                raise ValueError("uds response too large")
    finally:
        s.close()

    idx = buf.find(b"\r\n\r\n")
    if idx < 0:
        raise ValueError("malformed uds HTTP response")
    status_line = buf[:idx].split(b"\r\n", 1)[0].decode("iso-8859-1", "replace")
    code = int(status_line.split(" ", 2)[1])
    payload = json.loads(buf[idx + 4 :].decode("utf-8"))
    return code, payload


def _read_exact_with_deadline(sock: socket.socket, n: int, deadline: float, prebuf: bytes = b"") -> bytes:
    out = bytearray(prebuf)
    while len(out) < n:
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            raise TimeoutError("request body read deadline exceeded")
        sock.settimeout(rem)
        chunk = sock.recv(min(4096, n - len(out)))
        if deadline - time.monotonic() <= 0.0:
            raise TimeoutError("request body read deadline exceeded")
        if not chunk:
            break
        out.extend(chunk)
    return bytes(out[:n])


def _read_headers_with_deadline(sock: socket.socket, deadline: float, max_header_bytes: int = 16384) -> tuple[str, dict[str, str], bytes]:
    buf = bytearray()
    while True:
        idx = buf.find(b"\r\n\r\n")
        if idx >= 0:
            head = bytes(buf[:idx]).decode("iso-8859-1", "replace")
            rest = bytes(buf[idx + 4 :])
            lines = head.split("\r\n")
            req_line = lines[0]
            headers: dict[str, str] = {}
            for ln in lines[1:]:
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            return req_line, headers, rest
        if len(buf) >= max_header_bytes:
            raise ValueError("request headers too large")
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            raise TimeoutError("request header read deadline exceeded")
        sock.settimeout(rem)
        chunk = sock.recv(min(4096, max_header_bytes - len(buf)))
        if deadline - time.monotonic() <= 0.0:
            raise TimeoutError("request header read deadline exceeded")
        if not chunk:
            raise EOFError("client closed connection")
        buf.extend(chunk)


class FireSmokeWebApp:
    """State/preview/switch controller for the unprivileged :8082 web container."""

    def __init__(
        self,
        *,
        manifest: dict[str, Any],
        board_cfg: dict[str, Any],
        ipc_dir: str | Path = DEFAULT_IPC_DIR,
        control_sock: str | Path | None = None,
        ui_dir: str | Path | None = None,
        switch_timeout_s: float = SWITCH_CLIENT_TIMEOUT_S,
        read_deadline_s: float = REQ_READ_DEADLINE_S,
        store: AlertStateStore | None = None,
        start_mqtt: bool = False,
    ) -> None:
        self.manifest = dict(manifest)
        self.board_cfg = dict(board_cfg)
        self.ipc_dir = Path(ipc_dir)
        self.control_sock = str(control_sock or (self.ipc_dir / "ctl" / "control.sock"))
        self.preview_path = self.ipc_dir / "preview" / "preview.bin"
        self.lease_path = self.ipc_dir / "lease" / "preview.lease"
        self.ui_dir = Path(ui_dir) if ui_dir else (ROOT / "sensecraft_showcase")
        self.switch_timeout_s = switch_timeout_s
        self.read_deadline_s = read_deadline_s
        self.store = store or AlertStateStore()
        self._last_instance_id = ""
        self._last_status: dict[str, Any] | None = None
        self._status_req_seq = 0
        self._applied_status_seq = 0
        self._mu = threading.Lock()
        self._mqtt_sub: WebMqttSubscriber | None = None

        # Startup hygiene: clear local caches and remove stale lease
        self.store.clear_all()
        try:
            if os.path.lexists(self.lease_path):
                os.unlink(self.lease_path)
        except OSError:
            pass

        if start_mqtt:
            mqtt_cfg = self.board_cfg.get("mqtt") or {}
            host = os.environ.get("MQTT_HOST", "").strip() or str(mqtt_cfg.get("host") or "").strip()
            if host and host.lower() not in _MQTT_DISABLED:
                port = int(os.environ.get("MQTT_PORT", "").strip() or mqtt_cfg.get("port", 1883))
                prefix = os.environ.get("MQTT_TOPIC_PREFIX", "").strip() or str(mqtt_cfg.get("topic_prefix") or "vision/fire-smoke")
                self._mqtt_sub = WebMqttSubscriber(
                    host=host,
                    port=port,
                    topic_prefix=prefix,
                    device_id=str(self.board_cfg.get("device_id") or "edge"),
                    stream_id=str(self.board_cfg.get("stream_id") or "cam-01"),
                    store=self.store,
                    get_instance_id=lambda: self._last_instance_id,
                )
                self._mqtt_sub.start()

    def close(self) -> None:
        if self._mqtt_sub is not None:
            self._mqtt_sub.close()

    def fetch_backend_status(self, timeout_s: float = 2.0) -> dict[str, Any] | None:
        """Fetch UDS GET /status; sequence-guard cache updates so late A never overwrites newer B (M02)."""
        with self._mu:
            self._status_req_seq += 1
            req_seq = self._status_req_seq
        data: dict[str, Any] | None = None
        try:
            code, resp = _uds_http_request(self.control_sock, "GET", "/status", None, timeout_s)
            if code == 200 and isinstance(resp, dict):
                data = resp
        except Exception:
            data = None

        with self._mu:
            if req_seq <= self._applied_status_seq:
                return dict(self._last_status) if isinstance(self._last_status, dict) else None
            self._applied_status_seq = req_seq
            if data is not None:
                iid = str(data.get("active_instance_id") or "")
                self._last_instance_id = iid
                self._last_status = dict(data)
                self.store.sync_instance(iid)
                return dict(data)
            self._last_instance_id = ""
            self._last_status = None
            self.store.clear_display()
            return None

    def get_api_state(self, *, now_mono: float | None = None, now_wall_ms: int | None = None) -> dict[str, Any]:
        status = self.fetch_backend_status()
        if status is None:
            return {
                "backend_label": "",
                "infer_ms": 0.0,
                "sources": [],
                "active_source": "",
                "active_instance_id": "",
                "rtsp_url_redacted": "",
                "env_rtsp_override": False,
                "source_error": "backend status unavailable",
                "switch_in_progress": False,
                "runtime_phase": "status_unavailable",
                "recovery_origin": "normal",
                "state_freshness": "stale",
                "detections_available": False,
                "payload": {},
            }

        stream_id = str(status.get("stream_id") or self.board_cfg.get("stream_id") or "cam-01")
        device_id = str(status.get("device_id") or self.board_cfg.get("device_id") or "edge")
        iid = str(status.get("active_instance_id") or "")
        pub_hz = float(status.get("publish_hz") or 1.0)
        ttl_s = max(5.0, 3.0 / max(0.1, pub_hz))
        mqtt_enabled = bool(status.get("mqtt_enabled", True))
        phase = str(status.get("runtime_phase") or "running")
        active_src = redact_url(str(status.get("active_source") or ""))
        rtsp_redacted = redact_url(str(status.get("rtsp_url_redacted") or ""))

        if mqtt_enabled:
            payload, freshness, infer_ms = self.store.snapshot(
                instance_id=iid, stream_id=stream_id, ttl_s=ttl_s, now_mono=now_mono
            )
            if phase != "running" or not iid:
                freshness = "stale"
            dets_avail = bool(payload) and freshness == "live"
        else:
            # Business MQTT disabled: freshness judged STRICTLY by last_frame_wall_ms (NOT sample_seq!)
            infer_ms = 0.0
            dets_avail = False
            health = status.get("app_health") if isinstance(status.get("app_health"), dict) else {}
            last_frame_ms = int(health.get("last_frame_wall_ms") or 0)
            now_ms = int(time.time() * 1000) if now_wall_ms is None else int(now_wall_ms)
            if phase != "running" or not iid:
                payload, freshness = {}, "stale"
            elif last_frame_ms <= 0:
                payload, freshness = {}, "mqtt_disabled"
            else:
                age_s = (now_ms - last_frame_ms) / 1000.0
                freshness = "stale" if age_s > ttl_s else "mqtt_disabled"
                payload = {
                    "schema": "fire_smoke.alert/1",
                    "device_id": device_id,
                    "stream_id": stream_id,
                    "instance_id": iid,
                    "seq": max(0, int(health.get("last_frame_seq") or 0)),
                    "timestamp": last_frame_ms,
                    "frame_width": max(1, int(health.get("frame_width") or 1)),
                    "frame_height": max(1, int(health.get("frame_height") or 1)),
                    "alarm": {
                        "active": bool(health.get("alarm_active", False)),
                        "fire_count": max(0, int(health.get("fire_count") or 0)),
                        "smoke_count": max(0, int(health.get("smoke_count") or 0)),
                        "max_confidence": float(health.get("max_confidence") or 0.0),
                        "consecutive_hits": max(0, int(health.get("consecutive_hits") or 0)),
                    },
                    "detections": [],
                }

        return {
            "backend_label": str(status.get("backend_label") or ""),
            "infer_ms": infer_ms,
            "sources": list(status.get("sources") or []),
            "active_source": active_src,
            "active_instance_id": iid,
            "rtsp_url_redacted": rtsp_redacted,
            "env_rtsp_override": bool(status.get("env_rtsp_override", False)),
            "source_error": status.get("source_error"),
            "switch_in_progress": bool(status.get("switch_in_progress", False)),
            "runtime_phase": phase,
            "recovery_origin": str(status.get("recovery_origin") or "normal"),
            "state_freshness": freshness,
            "detections_available": dets_avail,
            "payload": payload,
        }

    def _write_lease(self, instance_id: str) -> None:
        lease_dir = self.lease_path.parent
        if os.path.islink(lease_dir) or os.path.islink(self.lease_path):
            return
        os.makedirs(lease_dir, exist_ok=True)
        tmp: str | None = None
        try:
            fd, tmp = tempfile.mkstemp(prefix="lease.", suffix=".tmp", dir=str(lease_dir))
            try:
                data = json.dumps({"instance_id": instance_id, "ts_ms": int(time.time() * 1000)}).encode("utf-8")
                os.write(fd, data)
                os.fchmod(fd, 0o660)
            finally:
                os.close(fd)
            os.replace(tmp, str(self.lease_path))
            tmp = None
        except OSError:
            if tmp:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass

    def read_and_render_preview(self, *, now_wall_ms: int | None = None) -> bytes | None:
        """Read preview.bin with strict 7-step pre-decode validation; return annotated JPEG or None."""
        status = self.fetch_backend_status()
        if status is None or status.get("switch_in_progress") or status.get("runtime_phase") != "running":
            return None
        iid = str(status.get("active_instance_id") or "")
        expected_stream = str(status.get("stream_id") or "")
        if not iid or not expected_stream:
            return None

        self._write_lease(iid)

        # Step 1: bounded read <= 900 KiB, O_NOFOLLOW + S_ISREG
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(str(self.preview_path), flags)
        except OSError:
            return None
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_size <= 12 or st.st_size > PREVIEW_MAX_BYTES:
                return None
            raw = os.read(fd, PREVIEW_MAX_BYTES + 1)
        except OSError:
            return None
        finally:
            os.close(fd)
        if len(raw) > PREVIEW_MAX_BYTES or len(raw) < 12:
            return None

        # Step 2: magic + meta_len bounds
        if raw[:8] != PREVIEW_MAGIC:
            return None
        (meta_len,) = struct.unpack(">I", raw[8:12])
        if meta_len <= 0 or 12 + meta_len >= len(raw):
            return None

        # Step 3: strict full-field JSON meta schema & box validation before JPEG decode (M06)
        try:
            meta = json.loads(raw[12 : 12 + meta_len].decode("utf-8"))
        except Exception:
            return None
        if not isinstance(meta, dict):
            return None
        seq_v = meta.get("seq")
        fw_v = meta.get("frame_width")
        fh_v = meta.get("frame_height")
        alarm_v = meta.get("alarm")
        if type(seq_v) is not int or seq_v < 0:
            return None
        if type(fw_v) is not int or fw_v < 1 or type(fh_v) is not int or fh_v < 1:
            return None
        if not isinstance(alarm_v, dict) or type(alarm_v.get("active")) is not bool:
            return None
        for cnt_k in ("fire_count", "smoke_count"):
            cv = alarm_v.get(cnt_k)
            if type(cv) is not int or cv < 0:
                return None
        if "consecutive_hits" in alarm_v and (type(alarm_v["consecutive_hits"]) is not int or alarm_v["consecutive_hits"] < 0):
            return None
        mc_v = alarm_v.get("max_confidence")
        if isinstance(mc_v, bool) or not isinstance(mc_v, (int, float)) or not math.isfinite(float(mc_v)) or not (0.0 <= float(mc_v) <= 1.0):
            return None
        dets = meta.get("detections")
        if not isinstance(dets, list) or len(dets) > PREVIEW_MAX_DETS:
            return None
        validated_boxes: list[tuple[str, float, float, float, float, float]] = []
        for d in dets:
            if not isinstance(d, dict):
                return None
            lbl = d.get("label")
            if not isinstance(lbl, str) or lbl not in {"fire", "smoke"}:
                return None
            conf_raw = d.get("confidence")
            if isinstance(conf_raw, bool) or not isinstance(conf_raw, (int, float)):
                return None
            conf = float(conf_raw)
            if not math.isfinite(conf) or not (0.0 <= conf <= 1.0):
                return None
            b = d.get("bbox")
            if not isinstance(b, dict):
                return None
            coords: list[float] = []
            for k in ("x", "y", "w", "h"):
                v = b.get(k)
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    return None
                fv = float(v)
                if not math.isfinite(fv) or fv < 0.0:
                    return None
                coords.append(fv)
            validated_boxes.append((lbl, conf, coords[0], coords[1], coords[2], coords[3]))

        # Step 4: stream_id & instance_id match UDS GET /status
        if meta.get("stream_id") != expected_stream or meta.get("instance_id") != iid:
            return None

        # Step 5: timestamp future tolerance <= 500ms & TTL <= 5000ms
        ts_ms = meta.get("ts_ms")
        if type(ts_ms) is not int or ts_ms < 0:
            return None
        now_ms = int(time.time() * 1000) if now_wall_ms is None else int(now_wall_ms)
        if ts_ms > now_ms + PREVIEW_FUTURE_TOLERANCE_MS:
            return None
        if (now_ms - ts_ms) > PREVIEW_TTL_MS:
            return None

        # Step 6: JPEG header format, real dimensions (1..1920), MAX_IMAGE_PIXELS
        jpeg_bytes = raw[12 + meta_len :]
        prev_max_px = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = PREVIEW_MAX_PIXELS
        try:
            with Image.open(io.BytesIO(jpeg_bytes)) as im:
                if im.format != "JPEG":
                    return None
                w, h = im.size
                if not (1 <= w <= PREVIEW_MAX_DIM and 1 <= h <= PREVIEW_MAX_DIM) or (w * h > PREVIEW_MAX_PIXELS):
                    return None
                rgb = im.convert("RGB")
        except Exception:
            return None
        finally:
            Image.MAX_IMAGE_PIXELS = prev_max_px

        # Step 7: Pillow overlay drawing with source->JPEG scaling & clipping (M06)
        draw = ImageDraw.Draw(rgb)
        colors = self.manifest.get("colors") or {}
        jpeg_w, jpeg_h = rgb.size
        sx = jpeg_w / float(fw_v)
        sy = jpeg_h / float(fh_v)
        font_px = max(12, int(round(jpeg_h * 0.028)))
        font = _load_font(font_px)
        line_w = max(2, int(round(jpeg_h / 240)))
        for lbl, conf, bx, by, bw, bh in validated_boxes:
            x1 = max(0.0, min(float(jpeg_w - 1), bx * sx))
            y1 = max(0.0, min(float(jpeg_h - 1), by * sy))
            x2 = max(x1, min(float(jpeg_w - 1), (bx + bw) * sx))
            y2 = max(y1, min(float(jpeg_h - 1), (by + bh) * sy))
            col = _hex_to_rgb(colors.get(lbl, "#8FC31F"))
            draw.rectangle([x1, y1, x2, y2], outline=col, width=line_w)
            draw.text((x1 + 4, max(2.0, y1 - font_px - 4)), f"{lbl} {conf:.2f}", fill=col, font=font)
        out = io.BytesIO()
        rgb.save(out, format="JPEG", quality=85)
        return out.getvalue()

    def proxy_switch(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            return _uds_http_request(self.control_sock, "POST", "/switch", req, self.switch_timeout_s)
        except TimeoutError:
            return 504, {
                "ok": False,
                "error": "switch_timeout",
                "message": "Switch/recovery still in progress; track status via GET /api/state",
            }
        except Exception as exc:
            return 502, {"ok": False, "error": f"backend_unreachable: {redact_url(str(exc))}"}


class _BoundedWebServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 32

    def __init__(self, addr: tuple[str, int], handler: type[Any], *, max_inflight: int = MAX_INFLIGHT) -> None:
        super().__init__(addr, handler)
        self._slots = threading.BoundedSemaphore(max_inflight)
        self.shed = 0
        self.served = 0

    def process_request(self, request: Any, client_address: Any) -> None:
        # Acquire semaphore BEFORE creating a worker thread!
        if not self._slots.acquire(blocking=False):
            self.shed += 1
            try:
                request.sendall(
                    b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                )
            except OSError:
                pass
            self.shutdown_request(request)
            return
        self.served += 1
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()


def create_web_server(
    app: FireSmokeWebApp,
    host: str = "127.0.0.1",
    port: int = 8082,
    *,
    max_inflight: int = MAX_INFLIGHT,
) -> _BoundedWebServer:
    """Create bounded HTTP server serving EXACTLY the 7 legacy showcase routes."""

    class ShowcaseHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _write_resp(self, code: int, ctype: str, body: bytes) -> None:
            reason = {
                200: "OK", 400: "Bad Request", 404: "Not Found", 405: "Method Not Allowed",
                408: "Request Timeout", 409: "Conflict", 413: "Payload Too Large",
                502: "Bad Gateway", 503: "Service Unavailable", 504: "Gateway Timeout",
            }.get(code, "Error")
            hdr = (
                f"HTTP/1.1 {code} {reason}\r\nContent-Type: {ctype}\r\n"
                f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n"
            ).encode("ascii")
            try:
                self.connection.sendall(hdr + body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _write_json(self, code: int, obj: dict[str, Any]) -> None:
            self._write_resp(code, "application/json; charset=utf-8", json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        def handle(self) -> None:
            deadline = time.monotonic() + app.read_deadline_s
            try:
                req_line, headers, prebuf = _read_headers_with_deadline(self.connection, deadline)
            except TimeoutError:
                try:
                    self._write_json(408, {"ok": False, "error": "request_timeout"})
                except OSError:
                    pass
                return
            except (EOFError, OSError, ValueError):
                return

            parts = req_line.split(" ")
            if len(parts) < 2:
                self._write_json(400, {"ok": False, "error": "bad_request_line"})
                return
            method, raw_path = parts[0].upper(), parts[1]
            parsed = urlparse(raw_path)

            if method == "GET":
                if parsed.path == "/":
                    self._write_resp(200, "text/html; charset=utf-8", (app.ui_dir / "index.html").read_bytes())
                elif parsed.path == "/tokens.css":
                    self._write_resp(200, "text/css; charset=utf-8", (app.ui_dir / "tokens.css").read_bytes())
                elif parsed.path == "/api/manifest":
                    self._write_json(200, app.manifest)
                elif parsed.path == "/api/state":
                    self._write_json(200, app.get_api_state())
                elif parsed.path == "/api/frame.jpg":
                    try:
                        jpg = app.read_and_render_preview()
                    except Exception:
                        jpg = None
                    if jpg:
                        self._write_resp(200, "image/jpeg", jpg)
                    else:
                        self._write_resp(503, "image/jpeg", b"")
                elif parsed.path == "/api/switch":
                    name = parse_qs(parsed.query).get("name", [""])[0]
                    code, resp = app.proxy_switch({"action": "switch", "name": name})
                    self._write_json(code, resp)
                else:
                    self._write_resp(404, "text/plain; charset=utf-8", b"Not Found")
                return

            if method == "POST" and parsed.path == "/api/rtsp":
                try:
                    length = int(headers.get("content-length", "0"))
                except ValueError:
                    self._write_json(400, {"ok": False, "error": "Invalid Content-Length"})
                    return
                if length < 0 or length > MAX_POST_BYTES:
                    self._write_json(413, {"ok": False, "error": "Request body too large"})
                    return
                try:
                    raw_body = _read_exact_with_deadline(self.connection, length, deadline, prebuf) if length else b"{}"
                except TimeoutError:
                    try:
                        self._write_json(408, {"ok": False, "error": "request_timeout"})
                    except OSError:
                        pass
                    return
                try:
                    data = json.loads(raw_body.decode("utf-8"))
                    if not isinstance(data, dict):
                        raise ValueError("JSON body must be an object")
                except Exception:
                    self._write_json(400, {"ok": False, "error": "Invalid JSON body"})
                    return
                url = str(data.get("url", "")).strip()
                req = {"action": "set_rtsp", "url": url} if url else {"action": "clear_rtsp"}
                code, resp = app.proxy_switch(req)
                self._write_json(code, resp)
                return

            if parsed.path in {"/", "/tokens.css", "/api/manifest", "/api/state", "/api/frame.jpg", "/api/switch", "/api/rtsp"}:
                self._write_resp(405, "text/plain; charset=utf-8", b"Method Not Allowed")
            else:
                self._write_resp(404, "text/plain; charset=utf-8", b"Not Found")

    return _BoundedWebServer((host, port), ShowcaseHandler, max_inflight=max_inflight)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fire_smoke_web.server")
    ap.add_argument("--board", required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8082)
    ap.add_argument("--ipc-dir", default=os.environ.get("FIRE_SMOKE_IPC_DIR", DEFAULT_IPC_DIR))
    args = ap.parse_args(argv)

    srv: _BoundedWebServer | None = None

    def _on_sig(_signum: int, _frame: Any) -> None:
        if srv is None:
            raise SystemExit(0)
        # shutdown() blocks until serve_forever() returns, so it must not run on the main thread
        threading.Thread(target=srv.shutdown, name="fs-web-stop", daemon=True).start()

    # As container PID 1 the default SIGTERM action is ignored, so handlers must be explicit
    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    board_cfg = yaml.safe_load(Path(args.board).read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "ui" / "manifest.json").read_text(encoding="utf-8"))
    app = FireSmokeWebApp(manifest=manifest, board_cfg=board_cfg, ipc_dir=args.ipc_dir, start_mqtt=True)
    srv = create_web_server(app, host=args.host, port=args.port)
    print(f"Fire-Smoke Web Showcase listening on http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
        app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
