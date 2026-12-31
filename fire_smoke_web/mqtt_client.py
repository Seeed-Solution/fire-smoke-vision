"""Inbound MQTT alert schema/type/monotonic-seq validator and session-aware vb.status tracker."""
from __future__ import annotations

import json
import math
import threading
import time
from typing import Any


def _is_nonneg_int(v: Any) -> bool:
    return type(v) is int and v >= 0


def _is_finite_num(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))


def validate_alert_message(
    msg: Any,
    *,
    expected_device_id: str | None = None,
    expected_stream_id: str | None = None,
    expected_instance_id: str | None = None,
) -> tuple[bool, str]:
    """Validate fire_smoke.alert/1 schema + strict extension types (instance_id, seq)."""
    if not isinstance(msg, dict):
        return False, "payload must be an object"
    if msg.get("schema") != "fire_smoke.alert/1":
        return False, "bad schema"
    dev = msg.get("device_id")
    sid = msg.get("stream_id")
    if not isinstance(dev, str) or not dev or not isinstance(sid, str) or not sid:
        return False, "missing device_id/stream_id"
    if expected_device_id and dev != expected_device_id:
        return False, "device_id mismatch"
    if expected_stream_id and sid != expected_stream_id:
        return False, "stream_id mismatch"

    iid = msg.get("instance_id")
    seq = msg.get("seq")
    if not isinstance(iid, str) or not iid:
        return False, "invalid instance_id"
    if not _is_nonneg_int(seq):
        return False, "invalid seq (must be non-negative int, not bool)"
    if expected_instance_id is not None and iid != expected_instance_id:
        return False, "instance_id mismatch"

    if not _is_nonneg_int(msg.get("timestamp")):
        return False, "invalid timestamp"
    fw, fh = msg.get("frame_width"), msg.get("frame_height")
    if type(fw) is not int or fw < 1 or type(fh) is not int or fh < 1:
        return False, "invalid frame dimensions"

    alarm = msg.get("alarm")
    if not isinstance(alarm, dict):
        return False, "missing alarm"
    if type(alarm.get("active")) is not bool:
        return False, "invalid alarm.active"
    for k in ("fire_count", "smoke_count", "consecutive_hits"):
        if not _is_nonneg_int(alarm.get(k)):
            return False, f"invalid alarm.{k}"
    mc = alarm.get("max_confidence")
    if not _is_finite_num(mc) or not (0.0 <= float(mc) <= 1.0):
        return False, "invalid alarm.max_confidence"

    dets = msg.get("detections")
    if not isinstance(dets, list):
        return False, "detections must be a list"
    for d in dets:
        if not isinstance(d, dict):
            return False, "detection must be object"
        if not _is_nonneg_int(d.get("slot")) or d.get("label") not in {"fire", "smoke"}:
            return False, "invalid detection slot/label"
        if not _is_nonneg_int(d.get("class_id")):
            return False, "invalid detection class_id"
        conf, cx, cy = d.get("confidence"), d.get("cx_pct"), d.get("cy_pct")
        if not (_is_finite_num(conf) and 0.0 <= float(conf) <= 1.0):
            return False, "invalid detection confidence"
        if not (_is_finite_num(cx) and 0.0 <= float(cx) <= 100.0 and _is_finite_num(cy) and 0.0 <= float(cy) <= 100.0):
            return False, "invalid detection center"
        bbox = d.get("bbox")
        if not isinstance(bbox, dict):
            return False, "invalid detection bbox"
        if not all(_is_finite_num(bbox.get(k)) for k in ("x", "y", "w", "h")):
            return False, "non-finite bbox"
        if float(bbox["w"]) < 0.0 or float(bbox["h"]) < 0.0:
            return False, "negative bbox size"
    return True, ""


class AlertStateStore:
    """Thread-safe store keeping strictly advancing seq per (instance_id, stream_id) and session-aware vb.status."""

    def __init__(self) -> None:
        self._mu = threading.Lock()
        self._alerts: dict[tuple[str, str], tuple[int, float, dict[str, Any]]] = {}
        # M05: Persist per-generation max seen seq independently from display cache!
        self._max_seen_seq: dict[tuple[str, str], int] = {}
        self._vb_online: bool | None = None
        self._vb_session_id: str | None = None
        self._retired_sessions: set[str] = set()
        self._vb_status_ts: int = 0
        self._vb_status_mono: float = 0.0
        self._infer_ms_p50: float = 0.0
        self._active_instance_id: str = ""
        # Last non-empty instance; survives the "" phase of a switch and transient UDS outages
        self._last_instance_id: str = ""
        self.rejected_count = 0

    def sync_instance(self, instance_id: str) -> None:
        """Update active instance; preserve same-generation _max_seen_seq across transient outage (M05)."""
        with self._mu:
            if instance_id != self._active_instance_id:
                self._active_instance_id = instance_id
                self._alerts = {k: v for k, v in self._alerts.items() if instance_id and k[0] == instance_id}
                if instance_id:
                    if self._last_instance_id and instance_id != self._last_instance_id:
                        # The replaced instance's online=false must not keep the new one stale until its first heartbeat
                        self._vb_online = None
                        self._vb_session_id = None
                    self._last_instance_id = instance_id
                    # Only drop progress records belonging to OTHER (retired) generations
                    self._max_seen_seq = {k: v for k, v in self._max_seen_seq.items() if k[0] == instance_id}
                else:
                    self._vb_online = None
                    self._vb_session_id = None
                    self._retired_sessions.clear()
                    self._vb_status_ts = 0
                    self._infer_ms_p50 = 0.0

    def clear_display(self) -> None:
        """Clear display cache on transient UDS outage WITHOUT forgetting same-gen max seen seq (M05)."""
        with self._mu:
            self._alerts.clear()
            self._vb_online = None
            self._vb_session_id = None
            self._retired_sessions.clear()
            self._vb_status_ts = 0
            self._infer_ms_p50 = 0.0
            self._active_instance_id = ""

    def clear_all(self) -> None:
        with self._mu:
            self._alerts.clear()
            self._max_seen_seq.clear()
            self._last_instance_id = ""
            self._vb_online = None
            self._vb_session_id = None
            self._retired_sessions.clear()
            self._vb_status_ts = 0
            self._infer_ms_p50 = 0.0
            self._active_instance_id = ""

    def ingest_alert(
        self,
        raw: bytes | str | dict[str, Any],
        *,
        expected_device_id: str,
        expected_stream_id: str,
        expected_instance_id: str,
        now_mono: float | None = None,
    ) -> bool:
        try:
            msg = raw if isinstance(raw, dict) else json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
        except Exception:
            with self._mu:
                self.rejected_count += 1
            return False
        if not expected_instance_id:
            with self._mu:
                self.rejected_count += 1
            return False
        ok, _ = validate_alert_message(
            msg,
            expected_device_id=expected_device_id,
            expected_stream_id=expected_stream_id,
            expected_instance_id=expected_instance_id,
        )
        if not ok:
            with self._mu:
                self.rejected_count += 1
            return False

        key = (msg["instance_id"], msg["stream_id"])
        seq = int(msg["seq"])
        ts_mono = time.monotonic() if now_mono is None else now_mono
        with self._mu:
            prev_seq = self._max_seen_seq.get(key)
            # M05: Strictly require seq > max_seen_seq (even across transient UDS outages!)
            if prev_seq is not None and seq <= prev_seq:
                return False
            self._max_seen_seq[key] = seq
            self._alerts[key] = (seq, ts_mono, dict(msg))
            return True

    def ingest_vb_status(
        self,
        raw: bytes | str | dict[str, Any],
        *,
        expected_device_id: str,
        expected_stream_id: str,
        now_mono: float | None = None,
    ) -> bool:
        """Accept same-session LWT offline even if its connect-time timestamp precedes latest online (M05)."""
        try:
            msg = raw if isinstance(raw, dict) else json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
        except Exception:
            return False
        if not isinstance(msg, dict) or msg.get("schema") != "vb.status/1":
            return False
        if msg.get("device_id") != expected_device_id:
            return False
        online = msg.get("online")
        ts = msg.get("timestamp")
        if type(online) is not bool or not _is_nonneg_int(ts):
            return False
        raw_sid = msg.get("session_id")
        session_id = raw_sid if isinstance(raw_sid, str) and raw_sid else None

        infer_p50: float | None = None
        for st in msg.get("streams") or []:
            if isinstance(st, dict) and st.get("stream_id") == expected_stream_id:
                v = st.get("inference_ms_p50")
                if _is_finite_num(v) and float(v) >= 0.0:
                    infer_p50 = round(float(v), 1)
                break

        with self._mu:
            if session_id is not None:
                if session_id in self._retired_sessions:
                    return False
                if self._vb_session_id is None:
                    self._vb_session_id = session_id
                    self._vb_status_ts = ts
                    self._vb_online = online
                elif session_id == self._vb_session_id:
                    if online is False:
                        # Same-session LWT offline uses connect-time timestamp (< latest heartbeat): ALWAYS accept!
                        self._vb_online = False
                        self._vb_status_ts = max(self._vb_status_ts, ts)
                    else:
                        if ts < self._vb_status_ts:
                            return False
                        if self._vb_online is False and ts <= self._vb_status_ts:
                            return False
                        self._vb_status_ts = ts
                        self._vb_online = True
                else:
                    # Different session: accept only if strictly newer (or >= when old session offline)
                    if ts < self._vb_status_ts:
                        return False
                    self._retired_sessions.add(self._vb_session_id)
                    self._vb_session_id = session_id
                    self._vb_status_ts = ts
                    self._vb_online = online
            else:
                if online is False and self._vb_online is True:
                    self._vb_online = False
                    self._vb_status_ts = max(self._vb_status_ts, ts)
                else:
                    if ts < self._vb_status_ts:
                        return False
                    self._vb_status_ts = ts
                    self._vb_online = online

            self._vb_status_mono = time.monotonic() if now_mono is None else now_mono
            if infer_p50 is not None:
                self._infer_ms_p50 = infer_p50
            return True

    def snapshot(
        self,
        *,
        instance_id: str,
        stream_id: str,
        ttl_s: float,
        now_mono: float | None = None,
    ) -> tuple[dict[str, Any], str, float]:
        """Return (payload, freshness: 'live'|'stale', infer_ms)."""
        now = time.monotonic() if now_mono is None else now_mono
        with self._mu:
            if not instance_id:
                return {}, "stale", 0.0
            if self._vb_online is False:
                return {}, "stale", self._infer_ms_p50
            entry = self._alerts.get((instance_id, stream_id))
            if entry is None:
                return {}, "stale", self._infer_ms_p50
            _seq, rx_mono, payload = entry
            if (now - rx_mono) > ttl_s:
                return dict(payload), "stale", self._infer_ms_p50
            return dict(payload), "live", self._infer_ms_p50


class WebMqttSubscriber:
    """Thin wrapper around vision_base.mqtt.MqttClient feeding AlertStateStore."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        topic_prefix: str,
        device_id: str,
        stream_id: str,
        store: AlertStateStore,
        get_instance_id: Any,
    ) -> None:
        self.store = store
        self.device_id = device_id
        self.stream_id = stream_id
        self.get_instance_id = get_instance_id
        self.topic_prefix = topic_prefix.rstrip("/")
        self._client: Any = None
        self._host = host
        self._port = port

    def start(self) -> None:
        from vision_base.mqtt import MqttClient
        import uuid

        cli = MqttClient(self._host, self._port, client_id=f"fs-web-{self.device_id[:16]}-{uuid.uuid4().hex[:8]}")
        cli.subscribe(f"{self.topic_prefix}/{self.device_id}/{self.stream_id}", 1, self._on_alert)
        cli.subscribe(f"{self.topic_prefix}/vb/{self.device_id}/status", 0, self._on_status)
        cli.connect(timeout_s=2.0)
        self._client = cli

    def _on_alert(self, _topic: str, payload: bytes, _retain: bool) -> None:
        self.store.ingest_alert(
            payload,
            expected_device_id=self.device_id,
            expected_stream_id=self.stream_id,
            expected_instance_id=str(self.get_instance_id() or ""),
        )

    def _on_status(self, _topic: str, payload: bytes, _retain: bool) -> None:
        self.store.ingest_vb_status(
            payload,
            expected_device_id=self.device_id,
            expected_stream_id=self.stream_id,
        )

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None
