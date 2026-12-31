"""Pure headless FireSmokeApp (AppHooks) + async-connect AlertPublisher + preview writer.

Strict isolation: ZERO http.server and ZERO PIL imports.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import logging
import math
import os
import stat
import struct
import tempfile
import threading
import time
from typing import Any, Callable
import uuid

from .threshold import extract_stream_analyzers

log = logging.getLogger("fire_smoke_app")

CLASS_LABELS = {0: "smoke", 1: "fire"}  # D-Fire weight order; must match backends DEFAULT_CLASSES
PREVIEW_MAGIC = b"FSPRV01\x00"
MAX_ALERT_BOXES = 16
MAX_ALERT_BYTES = 4096
ALERT_QUEUE_MAXLEN = 64
ALERT_ITEM_TTL_S = 5.0
CLEAR_GRACE_S = 0.2
LEASE_MAX_AGE_S = 5.0
PREVIEW_MIN_INTERVAL_S = 0.5


@dataclass
class _AlertJob:
    topic: str
    payload_bytes: bytes
    payload_dict: dict[str, Any]
    enqueued_mono: float
    is_transition: bool
    is_clear: bool


class AlertPublisher:
    """Bounded QoS 1 MQTT publisher with async connect, transition eviction, and shared 1.5s close budget."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        client_id: str,
        topic_prefix: str,
        mqtt_client_factory: Callable[..., Any] | None = None,
        publish_timeout_s: float = 0.5,
        max_retries: int = 2,
        ttl_s: float = ALERT_ITEM_TTL_S,
        maxlen: int = ALERT_QUEUE_MAXLEN,
        offline_resync_s: float = 5.0,
    ) -> None:
        self.host = host
        self.port = port
        self.client_id = client_id
        self.topic_prefix = topic_prefix.rstrip("/")
        self._factory = mqtt_client_factory
        self.publish_timeout_s = publish_timeout_s
        self.max_retries = max_retries
        self.ttl_s = ttl_s
        self.maxlen = maxlen
        self.offline_resync_s = offline_resync_s
        self._queue: deque[_AlertJob] = deque()
        self._cv = threading.Condition()
        self._closing = False
        self._closed = False
        self._in_flight = False
        self._latest_by_stream: dict[str, _AlertJob] = {}
        self._disconnected_since: float | None = None
        self._client: Any = None
        self.stats = {
            "published": 0,
            "dropped_queue": 0,
            "dropped_ttl": 0,
            "failed_publish": 0,
            "dropped_shutdown": 0,
            "resynced": 0,
        }
        # Never block configure() waiting on MQTT CONNACK: connect happens asynchronously in worker thread (M03)
        self._thread = threading.Thread(target=self._run, name=f"fs-pub-{client_id[-8:]}", daemon=True)
        self._thread.start()

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        if self._factory is not None:
            self._client = self._factory(host=self.host, port=self.port, client_id=self.client_id)
            return self._client
        from vision_base.mqtt import MqttClient

        cli = MqttClient(self.host, self.port, client_id=self.client_id)
        self._client = cli
        # Kick off IO thread non-blockingly (0.01s wait) so reconnect continues in background
        cli.connect(timeout_s=0.01)
        return cli

    def enqueue(self, payload: dict[str, Any], *, is_transition: bool = False, is_clear: bool = False) -> None:
        topic = f"{self.topic_prefix}/{payload['device_id']}/{payload['stream_id']}"
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        job = _AlertJob(topic, raw, payload, time.monotonic(), is_transition, is_clear)
        with self._cv:
            if self._closing:
                self.stats["dropped_shutdown"] += 1
                return
            self._latest_by_stream[payload["stream_id"]] = job
            if len(self._queue) >= self.maxlen:
                self._evict_one_locked()
            self._queue.append(job)
            self._cv.notify()

    def _evict_one_locked(self) -> None:
        for idx, item in enumerate(self._queue):
            if not item.is_transition:
                del self._queue[idx]
                self.stats["dropped_queue"] += 1
                return
        for idx, item in enumerate(self._queue):
            if not item.is_clear:
                del self._queue[idx]
                self.stats["dropped_queue"] += 1
                return
        self._queue.popleft()
        self.stats["dropped_queue"] += 1

    def _run(self) -> None:
        try:
            self._ensure_client()
        except Exception:
            pass
        while True:
            with self._cv:
                self._check_reconnect_locked()
                while not self._queue and not self._closing:
                    self._cv.wait(timeout=0.1)
                    self._check_reconnect_locked()
                if not self._queue and self._closing:
                    return
                job = self._queue.popleft()
                self._in_flight = True
            try:
                self._deliver(job)
            finally:
                with self._cv:
                    self._in_flight = False

    def _check_reconnect_locked(self) -> None:
        cli = self._client
        if cli is None:
            return
        connected = bool(getattr(cli, "connected", True))
        now = time.monotonic()
        if not connected:
            if self._disconnected_since is None:
                self._disconnected_since = now
            return
        if self._disconnected_since is not None:
            offline_dur = now - self._disconnected_since
            self._disconnected_since = None
            if offline_dur >= self.offline_resync_s and not self._closing:
                for latest in self._latest_by_stream.values():
                    # M05: Never reset age of an already-expired record on reconnect!
                    if (now - latest.enqueued_mono) > self.ttl_s:
                        self.stats["dropped_ttl"] += 1
                        continue
                    fresh = _AlertJob(
                        latest.topic, latest.payload_bytes, latest.payload_dict,
                        latest.enqueued_mono, True, latest.is_clear,
                    )
                    if len(self._queue) >= self.maxlen:
                        self._evict_one_locked()
                    self._queue.append(fresh)
                    self.stats["resynced"] += 1

    def _deliver(self, job: _AlertJob) -> None:
        cli = self._client
        if cli is None:
            try:
                cli = self._ensure_client()
            except Exception:
                self.stats["failed_publish"] += 1
                return
        now = time.monotonic()
        if now - job.enqueued_mono > self.ttl_s:
            self.stats["dropped_ttl"] += 1
            return
        if not bool(getattr(cli, "connected", True)):
            with self._cv:
                if self._disconnected_since is None:
                    self._disconnected_since = now
            self.stats["failed_publish"] += 1
            return
        for _attempt in range(self.max_retries + 1):
            if time.monotonic() - job.enqueued_mono > self.ttl_s:
                self.stats["dropped_ttl"] += 1
                return
            try:
                ok = bool(cli.publish(job.topic, job.payload_bytes, qos=1, timeout_s=self.publish_timeout_s))
            except Exception:
                ok = False
            if ok:
                self.stats["published"] += 1
                return
        self.stats["failed_publish"] += 1

    def close(self, drain_timeout_s: float = 1.5) -> dict[str, int]:
        """Share single drain_timeout_s budget across worker join and MQTT client close."""
        deadline = time.monotonic() + max(0.0, drain_timeout_s)
        with self._cv:
            if self._closed:
                return dict(self.stats)
            self._closing = True
            self._cv.notify_all()
        # Reserve up to 0.25s (or 25% of small budget) for client close within shared deadline
        close_reserve = min(0.25, max(0.0, drain_timeout_s) * 0.25)
        join_wait = max(0.0, (deadline - close_reserve) - time.monotonic())
        self._thread.join(timeout=join_wait)
        with self._cv:
            remaining = len(self._queue) + (1 if self._in_flight and self._thread.is_alive() else 0)
            if self._queue:
                self._queue.clear()
            if remaining:
                self.stats["dropped_shutdown"] += remaining
            self._closed = True
            cli = self._client
        if cli is not None:
            close_fn = getattr(cli, "close", None)
            if callable(close_fn):
                rem = max(0.0, deadline - time.monotonic())
                t = threading.Thread(target=close_fn, daemon=True)
                t.start()
                t.join(timeout=rem)
        return dict(self.stats)


@dataclass
class _StreamState:
    active: bool = False
    consecutive_hits: int = 0
    fire_count: int = 0
    smoke_count: int = 0
    max_confidence: float = 0.0
    last_seq: int = -1
    first_frame_seen: bool = False
    first_frame_wall_ms: int = 0
    last_frame_wall_ms: int = 0
    frame_w: int = 0
    frame_h: int = 0
    last_publish_mono: float = -1e9
    pending_clear_seq: int | None = None
    pending_clear_wall_ms: int = 0
    pending_clear_timer: threading.Timer | None = None
    transitions: list[tuple[int, bool]] = field(default_factory=list)
    emitted_keys: deque[tuple[str, str, int, bool]] = field(default_factory=lambda: deque(maxlen=64))
    latest_frame_ctx: Any = None
    latest_frame_seq: int = -1
    latest_frame_ts_ms: int = 0
    latest_frame_dets: list[dict[str, Any]] = field(default_factory=list)
    latest_alarm: dict[str, Any] = field(default_factory=dict)

    def record_transition(self, seq: int, active: bool) -> None:
        self.transitions = [(s, a) for s, a in self.transitions if s != seq]
        self.transitions.append((seq, active))
        self.transitions.sort(key=lambda item: item[0])
        if len(self.transitions) > 64:
            self.transitions = self.transitions[-64:]

    def active_at_seq(self, seq: int) -> bool:
        """Fold only transitions with ev.seq <= seq so future flips never pollute older frames (M04)."""
        state = False
        for ev_seq, ev_active in self.transitions:
            if ev_seq <= seq:
                state = ev_active
            else:
                break
        return state


def _clip(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _box_to_source_pixels(geom: Any, d: Any) -> tuple[float, float, float, float] | None:
    vals = (d.cx, d.cy, d.w, d.h, d.score, geom.scale, geom.pad_x, geom.pad_y)
    if any(not math.isfinite(float(v)) for v in vals):
        return None
    if geom.src_w < 1 or geom.src_h < 1 or geom.model_w < 1 or geom.model_h < 1 or geom.scale <= 0.0:
        return None
    scx = (d.cx * geom.model_w - geom.pad_x) / geom.scale
    scy = (d.cy * geom.model_h - geom.pad_y) / geom.scale
    sw = d.w * geom.model_w / geom.scale
    sh = d.h * geom.model_h / geom.scale
    if not all(math.isfinite(v) for v in (scx, scy, sw, sh)) or sw < 0.0 or sh < 0.0:
        return None
    x1 = _clip(scx - sw * 0.5, 0.0, float(geom.src_w))
    y1 = _clip(scy - sh * 0.5, 0.0, float(geom.src_h))
    x2 = _clip(scx + sw * 0.5, 0.0, float(geom.src_w))
    y2 = _clip(scy + sh * 0.5, 0.0, float(geom.src_h))
    return x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)


def _build_alert_payload(
    *,
    device_id: str,
    stream_id: str,
    instance_id: str,
    seq: int,
    timestamp_ms: int,
    frame_w: int,
    frame_h: int,
    active: bool,
    consecutive_hits: int,
    raw_dets: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute full-frame stats BEFORE sorting/truncating to <=16 boxes and <=4096 B."""
    fire_count = sum(1 for d in raw_dets if d["label"] == "fire")
    smoke_count = sum(1 for d in raw_dets if d["label"] == "smoke")
    max_conf = round(max((float(d["confidence"]) for d in raw_dets), default=0.0), 4)

    ordered = sorted(raw_dets, key=lambda d: float(d["confidence"]), reverse=True)
    total_dets = len(ordered)
    trimmed = ordered[:MAX_ALERT_BOXES]
    truncated = total_dets > len(trimmed)

    def _assemble(items: list[dict[str, Any]], is_trunc: bool) -> dict[str, Any]:
        det_list = [{**item, "slot": slot} for slot, item in enumerate(items)]
        payload: dict[str, Any] = {
            "schema": "fire_smoke.alert/1",
            "device_id": device_id,
            "stream_id": stream_id,
            "instance_id": instance_id,
            "seq": int(seq),
            "timestamp": max(0, int(timestamp_ms)),
            "frame_width": int(frame_w),
            "frame_height": int(frame_h),
            "alarm": {
                "active": bool(active),
                "fire_count": int(fire_count),
                "smoke_count": int(smoke_count),
                "max_confidence": max_conf,
                "consecutive_hits": max(0, int(consecutive_hits)),
            },
            "detections": det_list,
        }
        if is_trunc:
            payload["detections_truncated"] = True
            payload["total_detections"] = total_dets
        return payload

    payload = _assemble(trimmed, truncated)
    while len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) > MAX_ALERT_BYTES and trimmed:
        trimmed = trimmed[:-1]
        payload = _assemble(trimmed, True)
    return payload


class FireSmokeApp:
    """Pure headless AppHooks implementation for vb-runtime."""

    name = "fire_smoke"
    wants_frames = True

    def __init__(self) -> None:
        self.options: dict[str, Any] = {}
        self.device_id = ""
        self.instance_id = ""
        self.source_epoch = 0
        self.worker_uid = ""
        self.publish_hz = 1.0
        self.preview_stream_id = ""
        self.preview_dir = ""
        self.lease_path = ""
        self.preview_gid = 10001
        self._chown_hook: Callable[[int, int, int], None] | None = None
        self._publisher: AlertPublisher | None = None
        self._preview_stop = threading.Event()
        self._preview_thread: threading.Thread | None = None
        self._mu = threading.Lock()
        self._streams: dict[str, _StreamState] = {}
        self._sample_seq = 0
        self._last_preview_seq = -1
        self._last_preview_mono = -1e9
        self.preview_write_errors = 0
        self.preview_writes = 0
        self.skipped_no_geom_clears = 0
        self.dropped_stale_frames = 0
        self._last_preview_err_log_mono = -1e9

    def configure(self, options: dict[str, Any], device_id: str) -> None:
        self.options = dict(options or {})
        self.device_id = str(device_id or "edge")
        self.instance_id = str(self.options.get("instance_id") or uuid.uuid4().hex)
        self.source_epoch = int(self.options.get("source_epoch", 0))
        self.worker_uid = uuid.uuid4().hex
        try:
            hz = float(self.options.get("publish_hz", 1.0))
            self.publish_hz = hz if math.isfinite(hz) and hz > 0 else 1.0
        except (TypeError, ValueError):
            self.publish_hz = 1.0
        self.preview_stream_id = str(self.options.get("preview_stream_id") or "")
        self.preview_dir = str(self.options.get("preview_dir") or "")
        self.lease_path = str(self.options.get("lease_path") or "")
        self.preview_gid = int(self.options.get("preview_gid", 10001))
        self._chown_hook = self.options.get("chown_hook")

        mqtt_cfg = self.options.get("mqtt") or {}
        if mqtt_cfg.get("enabled") and mqtt_cfg.get("host"):
            client_id = f"fs-{self.device_id[:16]}-{self.instance_id[:8]}-{self.worker_uid}"
            self._publisher = AlertPublisher(
                host=str(mqtt_cfg["host"]),
                port=int(mqtt_cfg.get("port", 1883)),
                client_id=client_id,
                topic_prefix=str(mqtt_cfg.get("topic_prefix") or "vision/fire-smoke"),
                mqtt_client_factory=self.options.get("mqtt_client_factory"),
                publish_timeout_s=float(mqtt_cfg.get("publish_timeout_s", 0.5)),
                max_retries=int(mqtt_cfg.get("max_retries", 2)),
                ttl_s=float(mqtt_cfg.get("ttl_s", ALERT_ITEM_TTL_S)),
                maxlen=int(mqtt_cfg.get("maxlen", ALERT_QUEUE_MAXLEN)),
                offline_resync_s=float(mqtt_cfg.get("offline_resync_s", 5.0)),
            )

        if self.preview_dir and self.lease_path:
            self._preview_stop.clear()
            self._preview_thread = threading.Thread(target=self._preview_loop, name="fs-preview", daemon=True)
            self._preview_thread.start()

    def analyzers(self, spec: Any) -> list[dict[str, Any]]:
        return extract_stream_analyzers(spec)

    def plugins(self) -> list[str]:
        return []

    def _get_state(self, ctx: Any) -> _StreamState:
        st = ctx.state.get("fs")
        if st is None:
            st = _StreamState()
            ctx.state["fs"] = st
        self._streams[ctx.stream_id] = st
        return st

    def on_stream_added(self, ctx: Any) -> None:
        with self._mu:
            st = self._get_state(ctx)
            st.latest_frame_ctx = ctx

    def on_stream_removed(self, ctx: Any) -> None:
        with self._mu:
            st = ctx.state.get("fs")
            if st is not None and st.pending_clear_timer is not None:
                st.pending_clear_timer.cancel()
                st.pending_clear_timer = None

    def _emit_alert_locked(
        self,
        stream_id: str,
        st: _StreamState,
        *,
        seq: int,
        ts_ms: int,
        active: bool,
        consecutive_hits: int,
        dets: list[dict[str, Any]],
        is_transition: bool,
        is_clear: bool,
    ) -> dict[str, Any] | None:
        if st.frame_w < 1 or st.frame_h < 1:
            if is_clear:
                self.skipped_no_geom_clears += 1
            return None
        dedup_key = (stream_id, self.instance_id, int(seq), bool(active))
        if dedup_key in st.emitted_keys:
            return None
        st.emitted_keys.append(dedup_key)
        payload = _build_alert_payload(
            device_id=self.device_id,
            stream_id=stream_id,
            instance_id=self.instance_id,
            seq=seq,
            timestamp_ms=ts_ms,
            frame_w=st.frame_w,
            frame_h=st.frame_h,
            active=active,
            consecutive_hits=consecutive_hits,
            raw_dets=dets,
        )
        st.last_publish_mono = time.monotonic()
        if self._publisher is not None:
            self._publisher.enqueue(payload, is_transition=is_transition, is_clear=is_clear)
        return payload

    def _flush_pending_clear_locked(
        self,
        stream_id: str,
        st: _StreamState,
        *,
        dets: list[dict[str, Any]] | None = None,
        consecutive_hits: int = 0,
    ) -> None:
        if st.pending_clear_seq is None:
            return
        clear_seq = st.pending_clear_seq
        clear_wall = st.pending_clear_wall_ms or st.last_frame_wall_ms or int(time.time() * 1000)
        if st.pending_clear_timer is not None:
            st.pending_clear_timer.cancel()
            st.pending_clear_timer = None
        st.pending_clear_seq = None
        self._emit_alert_locked(
            stream_id,
            st,
            seq=clear_seq,
            ts_ms=clear_wall,
            active=False,
            consecutive_hits=max(0, int(consecutive_hits)),
            dets=dets if dets is not None else [],
            is_transition=True,
            is_clear=True,
        )

    def _on_clear_timer(self, stream_id: str, expected_seq: int) -> None:
        with self._mu:
            st = self._streams.get(stream_id)
            if st is None or st.pending_clear_seq != expected_seq:
                return
            self._flush_pending_clear_locked(stream_id, st)

    def on_event(self, ctx: Any, ev: Any) -> list[Any]:
        if getattr(ev, "analyzer", "") != "temporal_debounce":
            return []
        ev_type = getattr(ev, "type", "")
        seq = int(getattr(ev, "seq", 0))
        wall_ms = int(round(float(getattr(ev, "wall_ms", 0.0)))) or int(time.time() * 1000)
        fields = getattr(ev, "fields", None) or {}
        with self._mu:
            st = self._get_state(ctx)
            st.latest_frame_ctx = ctx
            if ev_type == "debounce_clear":
                if st.pending_clear_seq is not None and st.pending_clear_seq != seq:
                    self._flush_pending_clear_locked(ctx.stream_id, st)
                st.record_transition(seq, False)
                st.active = False
                st.consecutive_hits = max(0, int(fields.get("consecutive_hits", 0)))
                st.pending_clear_seq = seq
                st.pending_clear_wall_ms = wall_ms
                if st.pending_clear_timer is not None:
                    st.pending_clear_timer.cancel()
                t = threading.Timer(CLEAR_GRACE_S, self._on_clear_timer, args=(ctx.stream_id, seq))
                t.daemon = True
                st.pending_clear_timer = t
                t.start()
            elif ev_type == "debounce_active":
                if st.pending_clear_seq is not None and seq > st.pending_clear_seq:
                    self._flush_pending_clear_locked(ctx.stream_id, st)
                st.record_transition(seq, True)
                st.active = True
                st.consecutive_hits = max(0, int(fields.get("consecutive_hits", 1)))
                if st.frame_w >= 1 and st.frame_h >= 1:
                    self._emit_alert_locked(
                        ctx.stream_id,
                        st,
                        seq=seq,
                        ts_ms=wall_ms,
                        active=True,
                        consecutive_hits=st.consecutive_hits,
                        dets=st.latest_frame_dets if st.last_seq == seq else [],
                        is_transition=True,
                        is_clear=False,
                    )
        return []

    def on_frame(self, ctx: Any, res: Any) -> list[Any]:
        geom = res.geom
        seq = int(res.seq)
        wall_ms = int(round(float(res.wall_ms)))
        valid_dets: list[dict[str, Any]] = []
        attrs_active: bool | None = None
        attrs_consec: int | None = None

        for d in res.detections:
            label = CLASS_LABELS.get(int(d.class_id))
            if label is None:
                continue
            if not math.isfinite(float(d.score)) or d.score < 0.0 or d.score > 1.0:
                continue
            px = _box_to_source_pixels(geom, d)
            if px is None:
                continue
            x1, y1, bw, bh = px
            cx_pct = round(_clip(((x1 + bw * 0.5) / max(1, geom.src_w)) * 100.0, 0.0, 100.0), 2)
            cy_pct = round(_clip(((y1 + bh * 0.5) / max(1, geom.src_h)) * 100.0, 0.0, 100.0), 2)
            valid_dets.append({
                "label": label,
                "class_id": int(d.class_id),
                "confidence": round(float(d.score), 4),
                "cx_pct": cx_pct,
                "cy_pct": cy_pct,
                "bbox": {"x": round(x1, 1), "y": round(y1, 1), "w": round(bw, 1), "h": round(bh, 1)},
            })
            if len(d.attrs) >= 2 and math.isfinite(float(d.attrs[0])) and math.isfinite(float(d.attrs[1])):
                attrs_active = bool(float(d.attrs[0]) >= 0.5)
                attrs_consec = max(0, int(round(float(d.attrs[1]))))

        with self._mu:
            st = self._get_state(ctx)
            # M04: Drop out-of-order stale frame BEFORE mutating any summary or state!
            if seq < st.last_seq:
                self.dropped_stale_frames += 1
                return []

            st.latest_frame_ctx = ctx
            if geom.src_w >= 1 and geom.src_h >= 1:
                st.frame_w, st.frame_h = int(geom.src_w), int(geom.src_h)
            if not st.first_frame_seen:
                st.first_frame_seen = True
                st.first_frame_wall_ms = wall_ms
            st.last_seq = seq
            st.last_frame_wall_ms = wall_ms

            # M04: Compute consecutive_hits (empty -> 0, non-empty -> attrs[1] if present)
            frame_consec = attrs_consec if (valid_dets and attrs_consec is not None) else 0

            # M04: Consume only transitions with ev.seq <= seq; preserve independent pending_clear_seq timer
            if st.pending_clear_seq is not None and seq == st.pending_clear_seq:
                frame_active = False
                self._flush_pending_clear_locked(ctx.stream_id, st, dets=valid_dets, consecutive_hits=frame_consec)
            elif st.pending_clear_seq is not None and seq > st.pending_clear_seq:
                self._flush_pending_clear_locked(ctx.stream_id, st)
                frame_active = attrs_active if attrs_active is not None else st.active_at_seq(seq)
            else:
                frame_active = attrs_active if attrs_active is not None else st.active_at_seq(seq)

            st.active = frame_active
            st.consecutive_hits = frame_consec
            st.fire_count = sum(1 for d in valid_dets if d["label"] == "fire")
            st.smoke_count = sum(1 for d in valid_dets if d["label"] == "smoke")
            st.max_confidence = round(max((float(d["confidence"]) for d in valid_dets), default=0.0), 4)
            st.latest_frame_seq = seq
            st.latest_frame_ts_ms = wall_ms
            st.latest_frame_dets = list(valid_dets)
            st.latest_alarm = {
                "active": frame_active,
                "fire_count": st.fire_count,
                "smoke_count": st.smoke_count,
                "max_confidence": st.max_confidence,
                "consecutive_hits": frame_consec,
            }

            now_mono = time.monotonic()
            if (now_mono - st.last_publish_mono) >= (1.0 / self.publish_hz):
                self._emit_alert_locked(
                    ctx.stream_id,
                    st,
                    seq=seq,
                    ts_ms=wall_ms,
                    active=frame_active,
                    consecutive_hits=frame_consec,
                    dets=valid_dets,
                    is_transition=False,
                    is_clear=False,
                )
        return []

    def _lease_valid(self) -> bool:
        if not self.lease_path:
            return False
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(self.lease_path, flags)
        except OSError:
            return False
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                return False
            age = time.time() - st.st_mtime
            if age < 0.0 or age > LEASE_MAX_AGE_S:
                return False
            data = json.loads(os.read(fd, 4096).decode("utf-8"))
            return isinstance(data, dict) and data.get("instance_id") == self.instance_id
        except Exception:
            return False
        finally:
            os.close(fd)

    def _write_preview_once(self) -> bool:
        if not self._lease_valid():
            return False
        now = time.monotonic()
        if (now - self._last_preview_mono) < PREVIEW_MIN_INTERVAL_S:
            return False
        with self._mu:
            st = self._streams.get(self.preview_stream_id)
            if st is None or st.latest_frame_ctx is None or st.latest_frame_seq < 0:
                return False
            if st.latest_frame_seq == self._last_preview_seq:
                return False
            ctx = st.latest_frame_ctx
            target_seq = st.latest_frame_seq
            ts_ms = st.latest_frame_ts_ms or int(time.time() * 1000)
            frame_w, frame_h = st.frame_w, st.frame_h
            alarm = dict(st.latest_alarm)
            dets = list(st.latest_frame_dets)

        try:
            meta, jpeg = ctx.request_snapshot(seq=target_seq, crop=False, max_side=1280, timeout_s=0.5)
        except Exception:
            return False
        if not isinstance(meta, dict) or not jpeg:
            return False
        if int(meta.get("stream_index", -1)) != int(ctx.index) or int(meta.get("seq", -1)) != int(target_seq):
            return False

        header_meta = json.dumps(
            {
                "instance_id": self.instance_id,
                "stream_id": self.preview_stream_id,
                "seq": target_seq,
                "ts_ms": ts_ms,
                "frame_width": frame_w,
                "frame_height": frame_h,
                "alarm": alarm,
                "detections": dets,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        blob = PREVIEW_MAGIC + struct.pack(">I", len(header_meta)) + header_meta + bytes(jpeg)
        target = os.path.join(self.preview_dir, "preview.bin")
        tmp: str | None = None
        try:
            if os.path.islink(self.preview_dir) or os.path.islink(target):
                raise OSError("refusing symlinked preview target")
            fd, tmp = tempfile.mkstemp(prefix="preview.", suffix=".tmp", dir=self.preview_dir)
            try:
                view = memoryview(blob)
                written = 0
                while written < len(view):
                    written += os.write(fd, view[written:])
                if self._chown_hook is not None:
                    self._chown_hook(fd, 0, self.preview_gid)
                elif hasattr(os, "geteuid") and os.geteuid() == 0:
                    os.fchown(fd, 0, self.preview_gid)
                os.fchmod(fd, 0o640)
                os.fsync(fd)
            finally:
                os.close(fd)
            os.replace(tmp, target)
            tmp = None
            self._last_preview_seq = target_seq
            self._last_preview_mono = time.monotonic()
            self.preview_writes += 1
            return True
        except OSError as exc:
            self.preview_write_errors += 1
            if tmp:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
            if time.monotonic() - self._last_preview_err_log_mono >= 5.0:
                self._last_preview_err_log_mono = time.monotonic()
                log.warning("preview write degraded (%s)", exc)
            return False

    def _preview_loop(self) -> None:
        while not self._preview_stop.is_set():
            self._write_preview_once()
            self._preview_stop.wait(0.1)

    def health(self) -> dict[str, Any]:
        with self._mu:
            self._sample_seq += 1
            primary_id = self.preview_stream_id if self.preview_stream_id in self._streams else next(iter(self._streams), "")
            st = self._streams.get(primary_id) if primary_id else None
            pub_stats = dict(self._publisher.stats) if self._publisher is not None else {}
            return {
                "instance_id": self.instance_id,
                "source_epoch": self.source_epoch,
                "stream_id": primary_id,
                "sample_seq": self._sample_seq,
                "first_frame_seen": bool(st.first_frame_seen) if st else False,
                "first_frame_wall_ms": int(st.first_frame_wall_ms) if st else 0,
                "last_frame_seq": int(st.last_seq) if st else -1,
                "last_frame_wall_ms": int(st.last_frame_wall_ms) if st else 0,
                "alarm_active": bool(st.active) if st else False,
                "fire_count": int(st.fire_count) if st else 0,
                "smoke_count": int(st.smoke_count) if st else 0,
                "max_confidence": float(st.max_confidence) if st else 0.0,
                "consecutive_hits": int(st.consecutive_hits) if st else 0,
                "frame_width": int(st.frame_w) if st else 0,
                "frame_height": int(st.frame_h) if st else 0,
                "preview_write_errors": self.preview_write_errors,
                "alert_dropped": pub_stats.get("dropped_queue", 0) + pub_stats.get("dropped_ttl", 0) + pub_stats.get("dropped_shutdown", 0),
                "alert_failed": pub_stats.get("failed_publish", 0),
            }

    def close(self) -> None:
        with self._mu:
            for st in self._streams.values():
                if st.pending_clear_timer is not None:
                    st.pending_clear_timer.cancel()
                    st.pending_clear_timer = None
        self._preview_stop.set()
        if self._preview_thread is not None:
            self._preview_thread.join(timeout=1.0)
            self._preview_thread = None
        if self._publisher is not None:
            self._publisher.close(drain_timeout_s=1.5)
            self._publisher = None
