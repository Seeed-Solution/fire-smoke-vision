"""PID 1 headless launcher: vb.config rendering, UDS control, PID 1 reaping, and B3/B04 recovery."""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import signal
import socketserver
import stat
import subprocess
import sys
import threading
import time
from typing import Any, Callable
import uuid

import yaml

from .config_render import (
    BACKEND_MAP,
    call_healthz_budget as _call_healthz_budget,
    call_state_writer as _call_state_writer,
    call_with_optional_stop as _call_with_optional_stop,
    fetch_healthz as _fetch_healthz,
    port_is_free as _port_is_free,
    render_vb_config as _render_vb_config,
)
from .rtsp_probe import RtspProbeError, probe_rtsp_codec
from .state_io import (
    BeforeReplaceError,
    BeforeReplaceTimeoutError,
    PostReplaceSyncError,
    ensure_private_dir,
    read_state_snapshot,
    redact_url,
    validate_rtsp_url,
    write_state_atomic,
)

log = logging.getLogger("fire_smoke_launcher")

DEFAULT_IPC_DIR = "/run/fire-smoke-ipc"
DEFAULT_CONTROL_SOCK = "/run/fire-smoke-ipc/ctl/control.sock"
DEFAULT_PRIVATE_DIR = "/run/fire-smoke-private"
DEFAULT_DATA_DIR = "/app/data"
DEFAULT_SAMPLES_DIR = "/app/samples"
DEFAULT_HEALTH_PORT = 8099
DEFAULT_PREVIEW_GID = 10001
READY_TIMEOUT_S = 22.0
TERM_TIMEOUT_S = 6.0
KILL_GRACE_S = 1.0
MONITOR_INTERVAL_S = 0.5
_MQTT_DISABLED = frozenset({"none", "off", "disabled", "false"})
_BACKEND_MAP = BACKEND_MAP


class FatalControlSocketError(RuntimeError):
    """Raised when control.sock cannot be created/bound/chowned/verified; must exit non-zero."""


class ReapBlockedError(RuntimeError):
    """Raised when old process group or healthz port could not be cleared; forbids spawning."""


class _UnixThreadingServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


def _default_spawn(cfg_path: str, env: dict[str, str]) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [sys.executable, "-m", "vision_base.main", "--config", cfg_path],
        env=env,
        start_new_session=True,
    )


class FireSmokeLauncher:
    """Owns vb-runtime lifecycle, UDS control socket, single source_state.json, and recovery."""

    def __init__(
        self,
        board_cfg: dict[str, Any],
        *,
        samples_dir: str | Path = DEFAULT_SAMPLES_DIR,
        data_dir: str | Path = DEFAULT_DATA_DIR,
        ipc_dir: str | Path = DEFAULT_IPC_DIR,
        private_dir: str | Path = DEFAULT_PRIVATE_DIR,
        control_sock: str | Path | None = None,
        health_host: str = "127.0.0.1",
        health_port: int = DEFAULT_HEALTH_PORT,
        preview_gid: int = DEFAULT_PREVIEW_GID,
        ready_timeout_s: float = READY_TIMEOUT_S,
        term_timeout_s: float = TERM_TIMEOUT_S,
        kill_grace_s: float = KILL_GRACE_S,
        monitor_interval_s: float = MONITOR_INTERVAL_S,
        env: dict[str, str] | None = None,
        probe_fn: Callable[..., str] = probe_rtsp_codec,
        spawn_fn: Callable[[str, dict[str, str]], Any] = _default_spawn,
        healthz_fn: Callable[..., dict[str, Any] | None] | None = None,
        port_free_fn: Callable[[str, int], bool] = _port_is_free,
        chown_fn: Callable[[str, int, int], None] | None = None,
        state_writer_fn: Callable[..., None] = write_state_atomic,
        private_writer_fn: Callable[[str, dict[str, Any]], None] | None = None,
        use_vb_loader: bool = True,
    ) -> None:
        self.board_cfg = dict(board_cfg)
        self.env = dict(os.environ if env is None else env)
        self.samples_dir = Path(samples_dir)
        self.data_dir = Path(data_dir)
        self.ipc_dir = Path(ipc_dir)
        self.private_dir = Path(private_dir)
        self.ctl_dir = self.ipc_dir / "ctl"
        self.preview_dir = self.ipc_dir / "preview"
        self.lease_dir = self.ipc_dir / "lease"
        self.control_sock = Path(control_sock) if control_sock else (self.ctl_dir / "control.sock")
        self.state_path = self.data_dir / "vb-state" / "source_state.json"
        self.legacy_rtsp_path = Path(self.env.get("RTSP_STATE_PATH", "").strip() or (self.data_dir / "rtsp_source.json"))
        self.health_host = health_host
        self.health_port = health_port
        self.preview_gid = preview_gid
        self.ready_timeout_s = ready_timeout_s
        self.term_timeout_s = term_timeout_s
        self.kill_grace_s = kill_grace_s
        self.monitor_interval_s = monitor_interval_s
        self.probe_fn = probe_fn
        self.spawn_fn = spawn_fn
        self.healthz_fn = healthz_fn or _fetch_healthz
        self.port_free_fn = port_free_fn
        self.chown_fn = chown_fn
        self.state_writer_fn = state_writer_fn
        self.private_writer_fn = private_writer_fn
        self.use_vb_loader = use_vb_loader

        self.device_id = str(self.board_cfg.get("device_id") or "edge")
        self.stream_id = str(self.board_cfg.get("stream_id") or "cam-01")
        raw_backend = str(self.board_cfg.get("backend") or "rknn").lower()
        self.vb_backend = _BACKEND_MAP.get(raw_backend, raw_backend)
        self.model_path = self.env.get("MODEL_PATH", "").strip() or str(self.board_cfg.get("model_path") or "")
        self.model_sha256 = self.env.get("MODEL_SHA256", "").strip() or str(self.board_cfg.get("model_sha256") or "")
        self.backend_label = f"{raw_backend.upper()} · {Path(self.model_path).name}"
        self.publish_hz = float(self.board_cfg.get("publish_hz", 1.0))

        mqtt_cfg = self.board_cfg.get("mqtt") or {}
        mqtt_host_raw = self.env.get("MQTT_HOST", "").strip() or str(mqtt_cfg.get("host") or "").strip()
        self.mqtt_enabled = bool(mqtt_host_raw) and mqtt_host_raw.lower() not in _MQTT_DISABLED
        self.mqtt_host = mqtt_host_raw if self.mqtt_enabled else "127.0.0.1"
        self.mqtt_port = int(self.env.get("MQTT_PORT", "").strip() or mqtt_cfg.get("port", 1883))
        self.topic_prefix = (
            self.env.get("MQTT_TOPIC_PREFIX", "").strip()
            or str(mqtt_cfg.get("topic_prefix") or "vision/fire-smoke")
        ).rstrip("/")

        self.samples: dict[str, str] = {}
        if self.samples_dir.is_dir():
            for p in sorted(self.samples_dir.glob("*.mp4")):
                self.samples[p.stem] = f"file://{p.resolve()}"

        env_rtsp_raw = self.env.get("RTSP_URL", "").strip()
        self.env_rtsp_override = bool(env_rtsp_raw)
        self.env_rtsp_url = validate_rtsp_url(env_rtsp_raw) if env_rtsp_raw else ""

        self._switch_lock = threading.Lock()
        self._state_mu = threading.Lock()
        self._stop_event = threading.Event()
        self._stopping = False
        self._reap_blocked = False
        self._child: Any = None
        self._child_pgid: int | None = None
        self._uds_srv: _UnixThreadingServer | None = None
        self._uds_thread: threading.Thread | None = None
        self._monitor_thread: threading.Thread | None = None

        self.source_epoch = 0
        self.active_instance_id = ""
        self.switch_in_progress = False
        self.runtime_phase = "starting"
        self.recovery_origin = "normal"
        self.source_error: str | None = None
        self.app_health: dict[str, Any] = {}
        self.forced_kill_count = 0
        self.post_replace_sync_errors = 0
        self.cleanup_errors = 0

        self.active_source: dict[str, str] | None = None
        self.saved_rtsp: dict[str, str] | None = None
        self.rtsp_cleared = False

    # ------------------------------------------------------------------ IPC setup

    def init_ipc_dirs(self) -> None:
        if os.path.islink(self.ipc_dir):
            raise FatalControlSocketError(f"refusing symlinked ipc_dir: {self.ipc_dir}")
        os.makedirs(self.ipc_dir, mode=0o755, exist_ok=True)
        for d, mode in ((self.ctl_dir, 0o750), (self.preview_dir, 0o750), (self.lease_dir, 0o770)):
            if os.path.islink(d):
                raise FatalControlSocketError(f"refusing symlinked ipc subdir: {d}")
            os.makedirs(d, mode=mode, exist_ok=True)
            if self.chown_fn is not None:
                self.chown_fn(str(d), 0, self.preview_gid)
            elif hasattr(os, "geteuid") and os.geteuid() == 0:
                os.chown(d, 0, self.preview_gid)
            os.chmod(d, mode)

    def cleanup_preview_and_lease(self) -> bool:
        """Unconditionally remove stale preview.bin & preview.lease; log errors explicitly (M10)."""
        ok = True
        for p in (self.lease_dir / "preview.lease", self.preview_dir / "preview.bin"):
            try:
                if os.path.lexists(p):
                    os.unlink(p)
            except OSError as exc:
                ok = False
                self.cleanup_errors += 1
                log.warning("failed to remove stale ipc file %s: %s", p, exc)
        return ok

    def _bind_control_socket(self) -> None:
        sock_path = str(self.control_sock)
        try:
            ensure_private_dir(self.control_sock.parent, mode=0o750)
            if os.path.islink(sock_path):
                raise FatalControlSocketError(f"refusing symlinked control socket: {sock_path}")
            if os.path.exists(sock_path):
                os.unlink(sock_path)
            srv = _UnixThreadingServer(sock_path, self._make_uds_handler())
            if self.chown_fn is not None:
                self.chown_fn(sock_path, 0, self.preview_gid)
            elif hasattr(os, "geteuid") and os.geteuid() == 0:
                os.chown(sock_path, 0, self.preview_gid)
            os.chmod(sock_path, 0o660)
            st = os.lstat(sock_path)
            if not stat.S_ISSOCK(st.st_mode) or (st.st_mode & 0o777) != 0o660:
                srv.server_close()
                raise FatalControlSocketError("control.sock lstat mode/type verification failed")
            if hasattr(os, "geteuid") and os.geteuid() == 0 and st.st_gid != self.preview_gid:
                srv.server_close()
                raise FatalControlSocketError(f"control.sock gid={st.st_gid} != {self.preview_gid}")
            self._uds_srv = srv
            self._uds_thread = threading.Thread(target=srv.serve_forever, name="fs-uds", daemon=True)
            self._uds_thread.start()
        except FatalControlSocketError:
            raise
        except Exception as exc:
            raise FatalControlSocketError(f"control.sock bind/setup failed: {exc}") from exc

    # ------------------------------------------------------------ config & source

    def _available_source_keys(self) -> list[str]:
        keys: list[str] = []
        if self.env_rtsp_override or (self.saved_rtsp and self.saved_rtsp.get("url")):
            keys.append("rtsp")
        keys.extend(self.samples.keys())
        return keys

    def _default_sample_source(self) -> dict[str, str]:
        if not self.samples:
            raise RuntimeError("No bundled samples available for fallback")
        key = next(iter(self.samples))
        return {"kind": "sample", "key": key, "url": self.samples[key], "codec": ""}

    def _probe(self, url: str) -> str:
        return _call_with_optional_stop(self.probe_fn, url, self._stop_event)

    def _load_initial_sources(self) -> dict[str, str]:
        disk = read_state_snapshot(self.state_path)
        if disk is not None:
            self.saved_rtsp = dict(disk["saved_rtsp"]) if isinstance(disk.get("saved_rtsp"), dict) else None
            self.rtsp_cleared = bool(disk.get("rtsp_cleared", False))
        elif not self.env_rtsp_override and self.legacy_rtsp_path.is_file() and not self.legacy_rtsp_path.is_symlink():
            try:
                legacy = json.loads(self.legacy_rtsp_path.read_text(encoding="utf-8"))
                legacy_url = validate_rtsp_url(str(legacy.get("rtsp_url", "")))
                if legacy_url:
                    self.saved_rtsp = {"url": legacy_url, "codec": ""}
                    disk = {
                        "version": 1,
                        "active_source": {"kind": "rtsp", "key": "rtsp", "url": legacy_url, "codec": ""},
                        "saved_rtsp": dict(self.saved_rtsp),
                        "rtsp_cleared": False,
                        "updated_at_ms": int(time.time() * 1000),
                    }
                    self.state_writer_fn(self.state_path, disk)
            except Exception as exc:
                log.warning("legacy RTSP migration skipped: %s", exc)

        if self.env_rtsp_override:
            try:
                codec = self._probe(self.env_rtsp_url)
                return {"kind": "rtsp", "key": "rtsp", "url": self.env_rtsp_url, "codec": codec}
            except Exception as exc:
                self.source_error = redact_url(str(exc)).replace(self.env_rtsp_url, redact_url(self.env_rtsp_url))
                return self._default_sample_source()

        if disk is not None and isinstance(disk.get("active_source"), dict):
            src = dict(disk["active_source"])
            if src.get("kind") == "sample" and src.get("key") in self.samples:
                src["url"] = self.samples[src["key"]]
                return src
            if src.get("kind") == "rtsp" and src.get("url"):
                try:
                    codec = self._ensure_rtsp_codec(src)
                    src["codec"] = codec
                    return src
                except Exception as exc:
                    self.source_error = redact_url(str(exc))
                    return self._default_sample_source()
        return self._default_sample_source()

    def _ensure_rtsp_codec(self, src: dict[str, str], *, force_probe: bool = False) -> str:
        url = src["url"]
        if not force_probe and src.get("codec") in {"h264", "h265"}:
            if self.saved_rtsp and self.saved_rtsp.get("url") == url and self.saved_rtsp.get("codec") == src["codec"]:
                return src["codec"]
        return self._probe(url)

    def render_vb_config(self, src: dict[str, str], instance_id: str, source_epoch: int) -> dict[str, Any]:
        return _render_vb_config(
            self.board_cfg,
            src=src,
            instance_id=instance_id,
            source_epoch=source_epoch,
            device_id=self.device_id,
            stream_id=self.stream_id,
            vb_backend=self.vb_backend,
            model_path=self.model_path,
            model_sha256=self.model_sha256,
            publish_hz=self.publish_hz,
            mqtt_enabled=self.mqtt_enabled,
            mqtt_host=self.mqtt_host,
            mqtt_port=self.mqtt_port,
            topic_prefix=self.topic_prefix,
            health_host=self.health_host,
            health_port=self.health_port,
            preview_dir=str(self.preview_dir),
            lease_path=str(self.lease_dir / "preview.lease"),
            preview_gid=self.preview_gid,
            use_vb_loader=self.use_vb_loader,
        )

    # ------------------------------------------------------------ PID 1 & ready

    def _reap_zombies(self) -> None:
        while True:
            try:
                pid, _ = os.waitpid(-1, os.WNOHANG)
                if pid == 0:
                    break
            except (ChildProcessError, OSError):
                break

    @staticmethod
    def _pgid_alive(pgid: int) -> bool:
        try:
            os.killpg(pgid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def _reap_child(self) -> None:
        """Keep child/pgid ownership until BOTH group empty AND :8099 free (B04)."""
        child = self._child
        pgid = self._child_pgid
        if child is not None:
            pid = getattr(child, "pid", None)
            if child.poll() is None:
                try:
                    if hasattr(child, "terminate"):
                        child.terminate()
                    elif pid:
                        os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass
                deadline = time.monotonic() + self.term_timeout_s
                while time.monotonic() < deadline:
                    if child.poll() is not None and (pgid is None or not self._pgid_alive(pgid)):
                        break
                    self._reap_zombies()
                    time.sleep(0.05)

            need_kill = (child.poll() is None) or (pgid is not None and self._pgid_alive(pgid))
            if need_kill:
                self.forced_kill_count += 1
                if pgid is not None:
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                    except OSError:
                        pass
                if hasattr(child, "kill") and child.poll() is None:
                    try:
                        child.kill()
                    except OSError:
                        pass
                kill_deadline = time.monotonic() + self.kill_grace_s
                while time.monotonic() < kill_deadline:
                    self._reap_zombies()
                    if child.poll() is not None and (pgid is None or not self._pgid_alive(pgid)):
                        break
                    time.sleep(0.05)
            try:
                child.wait(timeout=0.2)
            except Exception:
                pass
            self._reap_zombies()
            if child.poll() is None or (pgid is not None and self._pgid_alive(pgid)):
                self._reap_blocked = True
                raise ReapBlockedError(f"process group {pgid} still alive after SIGKILL")

        port_deadline = time.monotonic() + 1.0
        while not self.port_free_fn(self.health_host, self.health_port):
            if time.monotonic() >= port_deadline:
                self._reap_blocked = True
                raise ReapBlockedError(f"health port {self.health_port} still occupied")
            time.sleep(0.05)

        # ONLY clear ownership after BOTH group empty AND port free!
        self._child = None
        self._child_pgid = None
        self._reap_blocked = False

    def _write_private_config(self, cfg: dict[str, Any]) -> str:
        ensure_private_dir(self.private_dir, mode=0o700)
        cfg_path = str(self.private_dir / "vb.config.json")
        if self.private_writer_fn is not None:
            self.private_writer_fn(cfg_path, cfg)
        else:
            write_state_atomic(cfg_path, cfg, file_mode=0o600, dir_mode=0o700)
        return cfg_path

    def _spawn_and_wait_ready(self, cfg: dict[str, Any], instance_id: str, *, deadline: float | None = None) -> dict[str, Any]:
        if self._stop_event.is_set():
            raise RuntimeError("launcher_stopping")
        if self._reap_blocked or self._child is not None:
            raise ReapBlockedError("cannot spawn while previous child ownership is still active")
        eff_deadline = (time.monotonic() + self.ready_timeout_s) if deadline is None else deadline
        self.cleanup_preview_and_lease()
        cfg_path = self._write_private_config(cfg)
        spawn_wall_ms = int(time.time() * 1000)
        child = self.spawn_fn(cfg_path, dict(self.env))
        self._child = child
        pid = getattr(child, "pid", None)
        try:
            self._child_pgid = os.getpgid(pid) if pid and not getattr(child, "_fake_pgid_disabled", False) else None
        except OSError:
            self._child_pgid = None

        while True:
            if self._stop_event.is_set():
                raise RuntimeError("launcher_stopping")
            rem = eff_deadline - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError(f"instance {instance_id} did not become ready within {self.ready_timeout_s}s")
            if child.poll() is not None:
                raise RuntimeError(f"child exited early during startup (code={child.returncode})")
            body = _call_healthz_budget(self.healthz_fn, self.health_host, self.health_port, rem)
            if self._stop_event.is_set():
                raise RuntimeError("launcher_stopping")
            if time.monotonic() >= eff_deadline:
                raise TimeoutError(f"instance {instance_id} readiness response arrived past {self.ready_timeout_s}s deadline")
            if isinstance(body, dict) and self._check_ready_5points(body, pid, instance_id, spawn_wall_ms):
                # M03: Re-check stop_event & single absolute deadline AFTER _check_ready_5points completes!
                if self._stop_event.is_set():
                    raise RuntimeError("launcher_stopping")
                if time.monotonic() >= eff_deadline:
                    raise TimeoutError(f"instance {instance_id} exceeded deadline during readiness verification")
                return body
            sleep_for = min(0.05, max(0.0, eff_deadline - time.monotonic()))
            if sleep_for > 0.0:
                self._stop_event.wait(sleep_for)

    def _check_ready_5points(
        self, body: dict[str, Any], child_pid: int | None, expected_iid: str, spawn_wall_ms: int
    ) -> bool:
        sup = body.get("supervisor") or {}
        if child_pid is not None and sup.get("pid") != child_pid:
            return False
        if body.get("app_error") is not None:
            return False
        shards = body.get("shards") or []
        if not shards or not isinstance(shards[0], dict):
            return False
        sh0 = shards[0]
        rt0 = sh0.get("runtime") or {}
        if sh0.get("alive") is not True or rt0.get("alive") is not True:
            return False
        if sh0.get("restarts") != 0 or rt0.get("restarts") != 0:
            return False
        if sh0.get("app_error") is not None:
            return False
        app0 = sh0.get("app") or {}
        if app0.get("instance_id") != expected_iid or app0.get("stream_id") != self.stream_id:
            return False
        if app0.get("first_frame_seen") is not True:
            return False
        if int(app0.get("first_frame_wall_ms") or 0) < spawn_wall_ms:
            return False
        return True

    # ------------------------------------------------------------ switch & B3/B04

    def _build_snapshot_obj(self, active: dict[str, str], saved_rtsp: dict[str, str] | None, cleared: bool) -> dict[str, Any]:
        return {
            "version": 1,
            "active_source": dict(active),
            "saved_rtsp": dict(saved_rtsp) if saved_rtsp else None,
            "rtsp_cleared": bool(cleared),
            "updated_at_ms": int(time.time() * 1000),
        }

    def _enter_degraded_locked(self, err_msg: str | None = None) -> None:
        with self._state_mu:
            self.active_instance_id = ""
            self.runtime_phase = "degraded"
            self.recovery_origin = "normal"
            if err_msg:
                self.source_error = err_msg

    def _recover_bounded(self, prev_src: dict[str, str] | None) -> tuple[bool, str]:
        """Unified bounded recovery; never spawns a second child if reap is blocked (B04)."""
        with self._state_mu:
            self.runtime_phase = "recovering"
            self.active_instance_id = ""
        try:
            self._reap_child()
        except ReapBlockedError as exc:
            self._enter_degraded_locked(str(exc))
            return False, "reap_blocked"

        if self._stop_event.is_set():
            self._enter_degraded_locked("launcher_stopping")
            return False, "degraded"

        candidates: list[tuple[dict[str, str], str]] = []
        if prev_src is not None:
            candidates.append((dict(prev_src), "restored_previous"))
        if self.samples:
            default_src = self._default_sample_source()
            if prev_src is None or prev_src.get("url") != default_src["url"]:
                candidates.append((default_src, "fallback_sample"))

        for cand_src, origin in candidates:
            if self._stop_event.is_set():
                break
            try:
                self.source_epoch += 1
                iid = uuid.uuid4().hex
                cfg = self.render_vb_config(cand_src, iid, self.source_epoch)
                cand_deadline = time.monotonic() + self.ready_timeout_s
                body = self._spawn_and_wait_ready(cfg, iid, deadline=cand_deadline)
                with self._state_mu:
                    if self._stop_event.is_set():
                        raise RuntimeError("launcher_stopping")
                    if time.monotonic() >= cand_deadline:
                        raise TimeoutError(f"recovery instance {iid} exceeded deadline before publication")
                    self.active_source = dict(cand_src)
                    self.active_instance_id = iid
                    self.runtime_phase = "running"
                    self.recovery_origin = origin
                    self.app_health = dict((body.get("shards") or [{}])[0].get("app") or {})
                return True, origin
            except Exception as exc:
                log.warning("recovery attempt (%s) failed: %s", origin, exc)
                try:
                    self._reap_child()
                except ReapBlockedError as r_exc:
                    self._enter_degraded_locked(str(r_exc))
                    return False, "reap_blocked"

        self._enter_degraded_locked()
        return False, "degraded"

    def handle_switch(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if self._stopping or self._stop_event.is_set():
            return 503, {"ok": False, "error": "launcher_stopping"}
        if not self._switch_lock.acquire(blocking=False):
            return 409, {"ok": False, "error": "switch_in_progress"}
        try:
            if self._stopping or self._stop_event.is_set():
                return 503, {"ok": False, "error": "launcher_stopping"}
            if self._reap_blocked:
                try:
                    self._reap_child()
                except ReapBlockedError as exc:
                    self._enter_degraded_locked(str(exc))
                    return 503, {"ok": False, "error": "reap_blocked", "detail": str(exc), "runtime_phase": "degraded"}

            action = str(req.get("action") or "switch")
            new_saved_rtsp = dict(self.saved_rtsp) if self.saved_rtsp else None
            new_cleared = self.rtsp_cleared

            if action == "switch":
                name = str(req.get("name") or "")
                if name == "rtsp":
                    if self.env_rtsp_override:
                        codec = self._probe(self.env_rtsp_url)
                        target_src = {"kind": "rtsp", "key": "rtsp", "url": self.env_rtsp_url, "codec": codec}
                    elif self.saved_rtsp and self.saved_rtsp.get("url"):
                        codec = self._ensure_rtsp_codec(self.saved_rtsp, force_probe=not self.saved_rtsp.get("codec"))
                        new_saved_rtsp = {"url": self.saved_rtsp["url"], "codec": codec}
                        target_src = {"kind": "rtsp", "key": "rtsp", "url": self.saved_rtsp["url"], "codec": codec}
                    else:
                        return 404, {"ok": False, "error": "unknown_source"}
                elif name in self.samples:
                    target_src = {"kind": "sample", "key": name, "url": self.samples[name], "codec": ""}
                else:
                    return 404, {"ok": False, "error": "unknown_source"}
            elif action == "set_rtsp":
                if self.env_rtsp_override:
                    return 409, {"ok": False, "error": "env_override_active"}
                try:
                    cleaned = validate_rtsp_url(str(req.get("url") or ""))
                except ValueError as exc:
                    return 400, {"ok": False, "error": str(exc)}
                if not cleaned:
                    return self._handle_clear_rtsp_locked()
                try:
                    codec = self._probe(cleaned)
                except RtspProbeError as exc:
                    return exc.status_code, {"ok": False, "error": exc.code, "detail": redact_url(exc.message)}
                new_saved_rtsp = {"url": cleaned, "codec": codec}
                new_cleared = False
                target_src = {"kind": "rtsp", "key": "rtsp", "url": cleaned, "codec": codec}
            elif action == "clear_rtsp":
                if self.env_rtsp_override:
                    return 409, {"ok": False, "error": "env_override_active"}
                return self._handle_clear_rtsp_locked()
            else:
                return 400, {"ok": False, "error": f"unsupported action: {action}"}

            return self._execute_switch_locked(target_src, new_saved_rtsp, new_cleared, unlink_legacy=False)
        except RtspProbeError as exc:
            return exc.status_code, {"ok": False, "error": exc.code, "detail": redact_url(exc.message)}
        finally:
            with self._state_mu:
                self.switch_in_progress = False
            self._switch_lock.release()

    def _handle_clear_rtsp_locked(self) -> tuple[int, dict[str, Any]]:
        if not self.samples:
            return 400, {"ok": False, "error": "Cannot clear RTSP URL when no fallback sample sources exist"}
        cur = self.active_source
        if cur is not None and cur.get("kind") == "sample" and cur.get("key") in self.samples:
            target_src = dict(cur)
        else:
            target_src = self._default_sample_source()
        return self._execute_switch_locked(target_src, None, True, unlink_legacy=True)

    def _execute_switch_locked(
        self,
        target_src: dict[str, str],
        new_saved_rtsp: dict[str, str] | None,
        new_cleared: bool,
        *,
        unlink_legacy: bool,
    ) -> tuple[int, dict[str, Any]]:
        next_epoch = self.source_epoch + 1
        new_iid = uuid.uuid4().hex
        try:
            cfg = self.render_vb_config(target_src, new_iid, next_epoch)
        except Exception as exc:
            return 400, {"ok": False, "error": f"invalid_vb_config: {exc}"}

        prev_effective = dict(self.active_source) if self.active_source else None
        with self._state_mu:
            self.switch_in_progress = True
            self.runtime_phase = "starting"
            self.active_instance_id = ""
            self.source_error = None
        self.cleanup_preview_and_lease()

        try:
            self._reap_child()
            if self._stop_event.is_set():
                raise RuntimeError("launcher_stopping")
            self.source_epoch = next_epoch
            cand_deadline = time.monotonic() + self.ready_timeout_s
            body = self._spawn_and_wait_ready(cfg, new_iid, deadline=cand_deadline)

            def _pre_commit_check() -> None:
                if self._stop_event.is_set():
                    raise BeforeReplaceError("launcher_stopping")
                if time.monotonic() >= cand_deadline:
                    raise BeforeReplaceTimeoutError(f"instance {new_iid} exceeded deadline before atomic replace")

            _pre_commit_check()
            if not self.env_rtsp_override:
                snap = self._build_snapshot_obj(target_src, new_saved_rtsp, new_cleared)
                try:
                    _call_state_writer(self.state_writer_fn, self.state_path, snap, pre_replace_check=_pre_commit_check)
                except PostReplaceSyncError as exc:
                    self.post_replace_sync_errors += 1
                    log.warning("PostReplaceSyncError (continuing without rollback): %s", exc)
                if unlink_legacy:
                    try:
                        if os.path.lexists(self.legacy_rtsp_path):
                            os.unlink(self.legacy_rtsp_path)
                    except OSError as exc:
                        log.warning("failed removing legacy rtsp file: %s", exc)

            with self._state_mu:
                if self.env_rtsp_override:
                    _pre_commit_check()
                self.active_source = dict(target_src)
                self.saved_rtsp = dict(new_saved_rtsp) if new_saved_rtsp else None
                self.rtsp_cleared = new_cleared
                self.active_instance_id = new_iid
                self.runtime_phase = "running"
                self.recovery_origin = "normal"
                self.app_health = dict((body.get("shards") or [{}])[0].get("app") or {})
            return 200, {
                "ok": True,
                "active_source": target_src["key"],
                "sources": self._available_source_keys(),
                "rtsp_url_redacted": self._redacted_rtsp(),
                "active_instance_id": new_iid,
            }
        except ReapBlockedError as exc:
            err_msg = redact_url(str(exc))
            self._enter_degraded_locked(err_msg)
            return 503, {"ok": False, "error": "reap_blocked", "detail": err_msg, "runtime_phase": "degraded", "recovery_origin": "normal"}
        except Exception as exc:
            is_timeout = isinstance(exc, TimeoutError) or isinstance(exc.__cause__, TimeoutError)
            status_code = 504 if is_timeout else (503 if self._stop_event.is_set() else 502)
            err_msg = redact_url(str(exc))
            _ok, origin = self._recover_bounded(prev_effective)
            if origin == "reap_blocked":
                return 503, {"ok": False, "error": "reap_blocked", "detail": err_msg, "runtime_phase": "degraded", "recovery_origin": "normal"}
            with self._state_mu:
                self.source_error = err_msg
                phase = self.runtime_phase
                rec_origin = self.recovery_origin
            return status_code, {"ok": False, "error": err_msg, "runtime_phase": phase, "recovery_origin": rec_origin}

    def _redacted_rtsp(self) -> str:
        if self.env_rtsp_override:
            return redact_url(self.env_rtsp_url)
        if self.saved_rtsp and self.saved_rtsp.get("url"):
            return redact_url(self.saved_rtsp["url"])
        return ""

    def get_status(self) -> dict[str, Any]:
        with self._state_mu:
            active_key = self.active_source["key"] if self.active_source else ""
            return {
                "ok": True,
                "device_id": self.device_id,
                "stream_id": self.stream_id,
                "backend_label": self.backend_label,
                "sources": self._available_source_keys(),
                "active_source": active_key,
                "active_instance_id": self.active_instance_id,
                "rtsp_url_redacted": self._redacted_rtsp(),
                "env_rtsp_override": self.env_rtsp_override,
                "source_error": self.source_error,
                "switch_in_progress": self.switch_in_progress,
                "runtime_phase": self.runtime_phase,
                "recovery_origin": self.recovery_origin,
                "mqtt_enabled": self.mqtt_enabled,
                "publish_hz": self.publish_hz,
                "app_health": dict(self.app_health),
                "forced_kill_count": self.forced_kill_count,
            }

    # ------------------------------------------------------------ UDS HTTP server

    def _make_uds_handler(self) -> type[socketserver.StreamRequestHandler]:
        launcher = self

        class UdsHandler(socketserver.StreamRequestHandler):
            def _reply(self, code: int, data: dict[str, Any]) -> None:
                reason = {200: "OK", 400: "Bad Request", 404: "Not Found", 409: "Conflict", 413: "Payload Too Large", 502: "Bad Gateway", 503: "Service Unavailable", 504: "Gateway Timeout"}.get(code, "Error")
                raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                hdr = f"HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {len(raw)}\r\nConnection: close\r\n\r\n".encode("ascii")
                try:
                    self.wfile.write(hdr + raw)
                    self.wfile.flush()
                except OSError:
                    pass

            def handle(self) -> None:
                self.request.settimeout(5.0)
                req_line = self.rfile.readline(2048).decode("iso-8859-1", "replace").strip()
                parts = req_line.split(" ")
                if len(parts) < 2:
                    return
                method, target = parts[0].upper(), parts[1].split("?", 1)[0]
                headers: dict[str, str] = {}
                while True:
                    line = self.rfile.readline(4096)
                    if not line or line in (b"\r\n", b"\n"):
                        break
                    text = line.decode("iso-8859-1", "replace").strip()
                    if ":" in text:
                        k, v = text.split(":", 1)
                        headers[k.strip().lower()] = v.strip()

                if method == "GET" and target == "/status":
                    self._reply(200, launcher.get_status())
                    return
                if method == "POST" and target == "/switch":
                    try:
                        length = int(headers.get("content-length", "0"))
                        if length < 0 or length > 8192:
                            self._reply(413, {"ok": False, "error": "body_too_large"})
                            return
                        body = self.rfile.read(length) if length else b"{}"
                        req = json.loads(body.decode("utf-8"))
                        if not isinstance(req, dict):
                            raise ValueError("JSON body must be an object")
                    except Exception:
                        self._reply(400, {"ok": False, "error": "invalid_json"})
                        return
                    code, resp = launcher.handle_switch(req)
                    self._reply(code, resp)
                    return
                self._reply(404, {"ok": False, "error": "not_found"})

        return UdsHandler

    # ------------------------------------------------------------ steady monitor

    def monitor_tick(self) -> bool:
        """Steady health tick; re-checks (child, instance_id, epoch) under lock before acting (M02/B04)."""
        with self._state_mu:
            if self._stopping or self.runtime_phase != "running" or self.switch_in_progress:
                return False
            child = self._child
            expected_iid = self.active_instance_id
            epoch = self.source_epoch
        if child is None or not expected_iid:
            return False

        unhealthy = child.poll() is not None
        body = None if unhealthy else _call_healthz_budget(self.healthz_fn, self.health_host, self.health_port, 1.0)
        if not unhealthy:
            if not isinstance(body, dict):
                unhealthy = True
            else:
                sup = body.get("supervisor") or {}
                shards = body.get("shards") or []
                sh0 = shards[0] if shards and isinstance(shards[0], dict) else {}
                rt0 = sh0.get("runtime") or {}
                app0 = sh0.get("app") or {}
                if (
                    (getattr(child, "pid", None) is not None and sup.get("pid") != child.pid)
                    or sh0.get("alive") is not True
                    or rt0.get("alive") is not True
                    or int(sh0.get("restarts") or 0) > 0
                    or int(rt0.get("restarts") or 0) > 0
                    or sh0.get("app_error") is not None
                    or body.get("app_error") is not None
                    or app0.get("instance_id") != expected_iid
                ):
                    unhealthy = True
                else:
                    # M02: Re-verify generation under lock before updating app_health!
                    with self._state_mu:
                        if self._child is child and self.active_instance_id == expected_iid and self.source_epoch == epoch and self.runtime_phase == "running":
                            self.app_health = dict(app0)
                    return False

        if not self._switch_lock.acquire(blocking=False):
            return False
        try:
            with self._state_mu:
                # M02: Re-verify child & generation after acquiring switch lock!
                if self._stopping or self.runtime_phase != "running" or self._child is not child or self.active_instance_id != expected_iid or self.source_epoch != epoch:
                    return False
                self.active_instance_id = ""
                self.switch_in_progress = True
                prev_src = dict(self.active_source) if self.active_source else None
            self.cleanup_preview_and_lease()
            self._recover_bounded(prev_src)
            return True
        finally:
            with self._state_mu:
                self.switch_in_progress = False
            self._switch_lock.release()

    def _monitor_loop(self) -> None:
        while not self._stop_event.wait(self.monitor_interval_s):
            try:
                self.monitor_tick()
            except Exception as exc:
                log.warning("monitor_tick error (continuing): %s", exc)

    # ------------------------------------------------------------ lifecycle (M01)

    def start(self) -> None:
        """Hold lifecycle lock across initial source load & spawn before accepting switches (M01)."""
        self.init_ipc_dirs()
        self.cleanup_preview_and_lease()
        with self._switch_lock:
            with self._state_mu:
                self.switch_in_progress = True
                self.runtime_phase = "starting"
            self._bind_control_socket()
            try:
                init_src = self._load_initial_sources()
                self.source_epoch += 1
                iid = uuid.uuid4().hex
                cfg = self.render_vb_config(init_src, iid, self.source_epoch)
                init_deadline = time.monotonic() + self.ready_timeout_s
                body = self._spawn_and_wait_ready(cfg, iid, deadline=init_deadline)
                with self._state_mu:
                    if self._stop_event.is_set():
                        raise RuntimeError("launcher_stopping")
                    if time.monotonic() >= init_deadline:
                        raise TimeoutError(f"initial instance {iid} exceeded deadline before publication")
                    self.active_source = dict(init_src)
                    self.active_instance_id = iid
                    self.runtime_phase = "running"
                    self.recovery_origin = "normal"
                    self.app_health = dict((body.get("shards") or [{}])[0].get("app") or {})
            except Exception as exc:
                self.source_error = redact_url(str(exc))
                self._recover_bounded(None)
            finally:
                with self._state_mu:
                    self.switch_in_progress = False
        self._monitor_thread = threading.Thread(target=self._monitor_loop, name="fs-monitor", daemon=True)
        self._monitor_thread.start()

    def stop(self) -> None:
        """Reject new switches, interrupt waits/probes, wait for sole lock holder, and reap once (M01)."""
        self._stopping = True
        self._stop_event.set()
        if self._uds_srv is not None:
            try:
                self._uds_srv.shutdown()
                self._uds_srv.server_close()
            except Exception:
                pass
        if self._monitor_thread is not None:
            self._monitor_thread.join(timeout=2.0)
        with self._switch_lock:
            with self._state_mu:
                self.active_instance_id = ""
                self.switch_in_progress = False
            self.cleanup_preview_and_lease()
            try:
                self._reap_child()
            except Exception as exc:
                log.warning("stop reap error: %s", exc)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fire_smoke_app.launcher")
    ap.add_argument("--board", required=True)
    ap.add_argument("--ipc-dir", default=os.environ.get("FIRE_SMOKE_IPC_DIR", DEFAULT_IPC_DIR))
    ap.add_argument("--data-dir", default=os.environ.get("FIRE_SMOKE_DATA_DIR", DEFAULT_DATA_DIR))
    ap.add_argument("--samples-dir", default=os.environ.get("FIRE_SMOKE_SAMPLES_DIR", DEFAULT_SAMPLES_DIR))
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    board_cfg = yaml.safe_load(Path(args.board).read_text(encoding="utf-8"))
    launcher = FireSmokeLauncher(board_cfg, samples_dir=args.samples_dir, data_dir=args.data_dir, ipc_dir=args.ipc_dir)

    def _on_sig(signum: int, _frame: Any) -> None:
        launcher._stopping = True
        launcher._stop_event.set()

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)
    try:
        launcher.start()
        while not launcher._stop_event.wait(0.5):
            pass
        return 0
    except FatalControlSocketError as exc:
        log.error("Fatal control socket error: %s", exc)
        return 2
    finally:
        launcher.stop()


if __name__ == "__main__":
    raise SystemExit(main())
