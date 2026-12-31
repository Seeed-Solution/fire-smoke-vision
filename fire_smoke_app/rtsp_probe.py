"""Bounded 4.0s stdlib RTSP OPTIONS+DESCRIBE probe with daemon DNS, per-op budget, and strict SDP checks."""
from __future__ import annotations

import base64
import hashlib
import re
import socket
import ssl
import threading
import time
from typing import Any, Callable
from urllib.parse import unquote, urlsplit, urlunsplit

PROBE_DEADLINE_S = 4.0
MAX_RESPONSE_BYTES = 65536
_DIGEST_KV_RE = re.compile(r'([A-Za-z0-9_-]+)\s*=\s*(?:"([^"]*)"|([^,\s]+))')
_RTPMAP_RE = re.compile(r"^a=rtpmap:\d+\s+([A-Za-z0-9._-]+)(?:/|$)", re.IGNORECASE)
_DNS_SEM = threading.BoundedSemaphore(4)


class RtspProbeError(Exception):
    """Structured RTSP probe error carrying HTTP status and machine error code."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def parse_sdp_video_codec(sdp: str) -> str:
    """Select unique video codec from SDP, rejecting any duplicate-codec multi-video track first."""
    video_tracks: list[set[str]] = []
    current_video: set[str] | None = None
    for raw_line in sdp.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("m="):
            if line.lower().startswith("m=video "):
                current_video = set()
                video_tracks.append(current_video)
            else:
                current_video = None
            continue
        if current_video is not None:
            m = _RTPMAP_RE.match(line)
            if m:
                enc = m.group(1).upper()
                if enc == "H264":
                    current_video.add("h264")
                elif enc in {"H265", "HEVC"}:
                    current_video.add("h265")

    h264_tracks = sum(1 for t in video_tracks if "h264" in t)
    h265_tracks = sum(1 for t in video_tracks if "h265" in t)
    if h264_tracks >= 2 or h265_tracks >= 2:
        raise RtspProbeError(
            400,
            "ambiguous_multi_video_track",
            f"Ambiguous multi-video SDP (h264_tracks={h264_tracks}, h265_tracks={h265_tracks})",
        )
    if h264_tracks == 1:
        return "h264"
    if h265_tracks == 1:
        return "h265"
    raise RtspProbeError(400, "unsupported_video_codec", "No supported H.264 or H.265 video track in SDP")


def _remaining(deadline: float, stop_event: threading.Event | None = None) -> float:
    if stop_event is not None and stop_event.is_set():
        raise RtspProbeError(503, "rtsp_probe_aborted", "RTSP probe interrupted by shutdown")
    rem = deadline - time.monotonic()
    if rem <= 0.0:
        raise RtspProbeError(504, "rtsp_probe_timeout", "RTSP probe exceeded deadline")
    return rem


def _resolve_with_deadline(
    host: str,
    port: int,
    deadline: float,
    getaddrinfo_fn: Callable[..., Any] = socket.getaddrinfo,
    stop_event: threading.Event | None = None,
) -> list[Any]:
    """Run blocking DNS in a bounded daemon thread so stuck DNS never blocks process exit (M07)."""
    if not _DNS_SEM.acquire(blocking=False):
        raise RtspProbeError(503, "rtsp_dns_busy", "Too many concurrent DNS resolutions in flight")
    done = threading.Event()
    box: dict[str, Any] = {}

    def _worker() -> None:
        try:
            box["res"] = getaddrinfo_fn(host, port, 0, socket.SOCK_STREAM)
        except BaseException as exc:
            box["err"] = exc
        finally:
            done.set()
            _DNS_SEM.release()

    threading.Thread(target=_worker, name="rtsp-dns-daemon", daemon=True).start()
    while not done.is_set():
        rem = _remaining(deadline, stop_event)
        done.wait(timeout=min(0.05, rem))
    if "err" in box:
        exc = box["err"]
        raise RtspProbeError(502, "rtsp_dns_error", f"DNS resolution failed: {exc}") from exc
    return box.get("res") or []


def _recv_rtsp_response(
    sock: socket.socket,
    deadline: float,
    max_bytes: int = MAX_RESPONSE_BYTES,
    stop_event: threading.Event | None = None,
) -> tuple[int, dict[str, str], bytes]:
    buf = bytearray()
    header_end = -1
    content_len = 0
    headers: dict[str, str] = {}
    status = 0

    while True:
        rem = _remaining(deadline, stop_event)
        sock.settimeout(min(0.2, rem) if stop_event is not None else rem)
        try:
            chunk = sock.recv(min(4096, max_bytes - len(buf) + 1))
        except (socket.timeout, TimeoutError) as exc:
            if stop_event is not None and not stop_event.is_set() and (deadline - time.monotonic()) > 0.0:
                continue
            raise RtspProbeError(504, "rtsp_probe_timeout", "Timed out reading RTSP response") from exc
        _remaining(deadline, stop_event)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise RtspProbeError(502, "rtsp_response_too_large", f"RTSP response exceeds {max_bytes} bytes")
        if header_end < 0:
            idx = buf.find(b"\r\n\r\n")
            if idx >= 0:
                header_end = idx + 4
                head_text = buf[:idx].decode("iso-8859-1", "replace")
                lines = head_text.split("\r\n")
                parts = lines[0].split(" ", 2)
                if len(parts) < 2 or not parts[0].upper().startswith("RTSP/"):
                    raise RtspProbeError(502, "rtsp_bad_response", "Invalid RTSP status line")
                try:
                    status = int(parts[1])
                except ValueError as exc:
                    raise RtspProbeError(502, "rtsp_bad_response", "Non-numeric RTSP status") from exc
                for ln in lines[1:]:
                    if ":" in ln:
                        k, v = ln.split(":", 1)
                        headers[k.strip().lower()] = v.strip()
                if "content-length" in headers:
                    try:
                        content_len = int(headers["content-length"])
                        if content_len < 0:
                            raise ValueError("negative Content-Length")
                    except ValueError as exc:
                        raise RtspProbeError(502, "rtsp_bad_response", "Invalid Content-Length") from exc
                if header_end + content_len > max_bytes:
                    raise RtspProbeError(502, "rtsp_response_too_large", f"RTSP response exceeds {max_bytes} bytes")
        if header_end >= 0 and len(buf) >= header_end + content_len:
            return status, headers, bytes(buf[header_end : header_end + content_len])

    if header_end < 0:
        raise RtspProbeError(502, "rtsp_bad_response", "Incomplete RTSP response headers")
    # M07: Never parse a truncated SDP body shorter than declared Content-Length!
    if len(buf) < header_end + content_len:
        raise RtspProbeError(
            502,
            "rtsp_truncated_response",
            f"Truncated RTSP body: got {len(buf) - header_end} of {content_len} bytes",
        )
    return status, headers, bytes(buf[header_end : header_end + content_len])


def _build_auth_header(challenge: str, method: str, uri: str, username: str, password: str) -> str:
    low = challenge.strip()
    if low.lower().startswith("basic"):
        tok = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
        return f"Basic {tok}"
    if low.lower().startswith("digest"):
        params = {m.group(1).lower(): (m.group(2) if m.group(2) is not None else m.group(3)) for m in _DIGEST_KV_RE.finditer(low[6:])}
        realm, nonce = params.get("realm", ""), params.get("nonce", "")
        hash_fn = hashlib.sha256 if params.get("algorithm", "MD5").upper().startswith("SHA-256") else hashlib.md5
        ha1 = hash_fn(f"{username}:{realm}:{password}".encode("utf-8")).hexdigest()
        ha2 = hash_fn(f"{method}:{uri}".encode("utf-8")).hexdigest()
        qop = params.get("qop", "")
        if "auth" in [q.strip().lower() for q in qop.split(",") if q.strip()]:
            nc, cnonce = "00000001", "fsprobe01"
            resp = hash_fn(f"{ha1}:{nonce}:{nc}:{cnonce}:auth:{ha2}".encode("utf-8")).hexdigest()
            extra = f', qop=auth, nc={nc}, cnonce="{cnonce}"'
        else:
            resp = hash_fn(f"{ha1}:{nonce}:{ha2}".encode("utf-8")).hexdigest()
            extra = ""
        return f'Digest username="{username}", realm="{realm}", nonce="{nonce}", uri="{uri}", response="{resp}"{extra}'
    raise RtspProbeError(401, "rtsp_unsupported_auth", "Unsupported RTSP auth challenge")


def _send_request(
    sock: socket.socket,
    method: str,
    uri: str,
    cseq: int,
    deadline: float,
    *,
    accept_sdp: bool = False,
    auth: str | None = None,
    stop_event: threading.Event | None = None,
) -> tuple[int, dict[str, str], bytes]:
    lines = [f"{method} {uri} RTSP/1.0", f"CSeq: {cseq}", "User-Agent: fire-smoke-probe/1"]
    if accept_sdp:
        lines.append("Accept: application/sdp")
    if auth:
        lines.append(f"Authorization: {auth}")
    raw = ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8")
    sock.settimeout(_remaining(deadline, stop_event))
    try:
        sock.sendall(raw)
    except (socket.timeout, TimeoutError) as exc:
        raise RtspProbeError(504, "rtsp_probe_timeout", "Timed out writing RTSP request") from exc
    return _recv_rtsp_response(sock, deadline, stop_event=stop_event)


def probe_rtsp_codec(
    url: str,
    *,
    deadline_s: float = PROBE_DEADLINE_S,
    getaddrinfo_fn: Callable[..., Any] = socket.getaddrinfo,
    ssl_context: ssl.SSLContext | None = None,
    stop_event: threading.Event | None = None,
) -> str:
    """Probe RTSP/RTSPS URL via OPTIONS+DESCRIBE under one monotonic deadline; return 'h264'|'h265'."""
    deadline = time.monotonic() + deadline_s
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in {"rtsp", "rtsps"} or not parsed.hostname:
        raise RtspProbeError(400, "invalid_rtsp_url", "URL must be rtsp:// or rtsps:// with host")
    host = parsed.hostname
    port = parsed.port or (322 if scheme == "rtsps" else 554)
    username = unquote(parsed.username) if parsed.username is not None else ""
    password = unquote(parsed.password) if parsed.password is not None else ""
    host_netloc = f"[{host}]" if ":" in host else host
    req_uri = urlunsplit((scheme, f"{host_netloc}:{port}", parsed.path or "/", parsed.query, ""))

    addrs = _resolve_with_deadline(host, port, deadline, getaddrinfo_fn=getaddrinfo_fn, stop_event=stop_event)
    sock: socket.socket | None = None
    last_exc: Exception | None = None
    for af, socktype, proto, _, sa in addrs:
        s = socket.socket(af, socktype, proto)
        try:
            s.settimeout(_remaining(deadline, stop_event))
            s.connect(sa)
            if scheme == "rtsps":
                # M07: Build SSLContext first, THEN recompute remaining deadline right before TLS handshake!
                _remaining(deadline, stop_event)
                ctx = ssl_context or ssl.create_default_context()
                s.settimeout(_remaining(deadline, stop_event))
                s = ctx.wrap_socket(s, server_hostname=host)
            sock = s
            break
        except ssl.SSLError as exc:
            s.close()
            raise RtspProbeError(502, "rtsp_tls_error", f"TLS verification failed: {exc}") from exc
        except (socket.timeout, TimeoutError) as exc:
            s.close()
            raise RtspProbeError(504, "rtsp_probe_timeout", "RTSP connect/TLS timed out") from exc
        except RtspProbeError:
            s.close()
            raise
        except OSError as exc:
            s.close()
            last_exc = exc
    if sock is None:
        raise RtspProbeError(502, "rtsp_connect_failed", f"Cannot connect to RTSP host: {last_exc}")

    try:
        cseq = 1
        auth_header: str | None = None
        status, headers, _ = _send_request(sock, "OPTIONS", req_uri, cseq, deadline, stop_event=stop_event)
        cseq += 1
        if 300 <= status < 400:
            raise RtspProbeError(400, "rtsp_redirect_rejected", f"RTSP redirect {status} rejected")
        if status == 401 and "www-authenticate" in headers:
            auth_header = _build_auth_header(headers["www-authenticate"], "DESCRIBE", req_uri, username, password)

        status, headers, body = _send_request(sock, "DESCRIBE", req_uri, cseq, deadline, accept_sdp=True, auth=auth_header, stop_event=stop_event)
        cseq += 1
        if 300 <= status < 400:
            raise RtspProbeError(400, "rtsp_redirect_rejected", f"RTSP redirect {status} rejected")
        if status == 401 and auth_header is None and "www-authenticate" in headers:
            auth_header = _build_auth_header(headers["www-authenticate"], "DESCRIBE", req_uri, username, password)
            status, headers, body = _send_request(sock, "DESCRIBE", req_uri, cseq, deadline, accept_sdp=True, auth=auth_header, stop_event=stop_event)
            if 300 <= status < 400:
                raise RtspProbeError(400, "rtsp_redirect_rejected", f"RTSP redirect {status} rejected")
        if status == 401:
            raise RtspProbeError(401, "rtsp_auth_failed", "RTSP authentication failed")
        if status != 200:
            raise RtspProbeError(502, "rtsp_describe_failed", f"RTSP DESCRIBE returned status {status}")
        return parse_sdp_video_codec(body.decode("utf-8", "replace"))
    finally:
        try:
            sock.close()
        except OSError:
            pass
