"""Zero-skip tests for launcher B01/B04/M01/M02/M03/M07/M10, B1 IPC, B3 commit-point groups, and M6 RTSP."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

import pytest

from fire_smoke_app.app import FireSmokeApp
from fire_smoke_app.launcher import FatalControlSocketError, FireSmokeLauncher, ReapBlockedError, _fetch_healthz
from fire_smoke_app.rtsp_probe import RtspProbeError, parse_sdp_video_codec, probe_rtsp_codec
from fire_smoke_app.state_io import write_state_atomic

ROOT = Path(__file__).resolve().parents[1]
BOARD_CFG = {
    "device_id": "rk3588-fire-smoke",
    "stream_id": "cam-01",
    "backend": "rknn",
    "model_path": "/app/models/fire_smoke.rknn",
    "input_size": 640,
    "conf_threshold": 0.35,
    "nms_threshold": 0.45,
    "publish_hz": 1.0,
    "debouncer": {"window_size": 8, "min_hits": 5, "cooldown_s": 5.0},
    "mqtt": {"host": "127.0.0.1", "port": 1883, "topic_prefix": "vision/fire-smoke"},
}


class _FakeChild:
    _pid_counter = 50000

    def __init__(self, *, exit_immediately: bool = False, cfg: dict[str, Any] | None = None, stubborn_unkillable: bool = False) -> None:
        _FakeChild._pid_counter += 1
        self.pid = _FakeChild._pid_counter
        self.cfg = cfg or {}
        self.returncode: int | None = 1 if exit_immediately else None
        self.terminated = False
        self.killed = False
        self._stubborn_unkillable = stubborn_unkillable
        self._fake_pgid_disabled = True

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        if not self._stubborn_unkillable:
            self.returncode = 0

    def kill(self) -> None:
        self.killed = True
        if not self._stubborn_unkillable:
            self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        return 0 if self.returncode is None else self.returncode


def _make_healthz_body(pid: int, iid: str, *, rt_alive: bool = True, sh_restarts: int = 0, rt_restarts: int = 0, first_seen: bool = True, wall_ms: int | None = None, app_error: Any = None, sample_seq: int = 1, fire_count: int = 0) -> dict[str, Any]:
    now_ms = int(time.time() * 1000) + 20 if wall_ms is None else wall_ms
    return {
        "status": "ok" if (rt_alive and app_error is None) else "degraded",
        "supervisor": {"pid": pid},
        "app_error": app_error,
        "shards": [{
            "index": 0, "alive": True, "restarts": sh_restarts, "app_error": None,
            "runtime": {"alive": rt_alive, "restarts": rt_restarts},
            "app": {
                "instance_id": iid, "stream_id": "cam-01", "sample_seq": sample_seq,
                "first_frame_seen": first_seen, "first_frame_wall_ms": now_ms,
                "last_frame_seq": 1, "last_frame_wall_ms": now_ms,
                "alarm_active": fire_count > 0, "fire_count": fire_count, "smoke_count": 0,
            },
        }],
    }


def _make_harness(tmp_path: Path, *, env: dict[str, str] | None = None, probe_fn: Any = None, state_writer_fn: Any = write_state_atomic, private_writer_fn: Any = None, ready_timeout_s: float = 0.4, term_timeout_s: float = 0.1, kill_grace_s: float = 0.1, fail_spawn_on: set[int] | None = None, fail_ready_on: set[int] | None = None, slow_ready_on: dict[int, float] | None = None, stubborn_on: set[int] | None = None, port_free_fn: Any = None, ipc_dir: Path | None = None):
    samples_dir = tmp_path / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    (samples_dir / "fire_smoke_alert.mp4").write_bytes(b"mp4-a")
    (samples_dir / "normal_scene.mp4").write_bytes(b"mp4-b")
    short_ipc = ipc_dir if ipc_dir is not None else Path(tempfile.mkdtemp(prefix="fs-"))
    spawn_log: list[tuple[int, dict[str, Any], _FakeChild]] = []
    call_n = {"n": 0}
    fail_spawn, fail_ready, slow_ready, stubborn = fail_spawn_on or set(), fail_ready_on or set(), slow_ready_on or {}, stubborn_on or set()

    def spawn_fn(cfg_path: str, _env: dict[str, str]) -> _FakeChild:
        call_n["n"] += 1
        idx = call_n["n"]
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        if idx in fail_spawn:
            raise OSError(f"injected spawn failure #{idx}")
        ch = _FakeChild(cfg=cfg, stubborn_unkillable=(idx in stubborn))
        spawn_log.append((idx, cfg, ch))
        return ch

    def healthz_fn(_h: str, _p: int, _t: float = 1.0) -> dict[str, Any] | None:
        if not spawn_log:
            return None
        idx, cfg, ch = spawn_log[-1]
        if idx in slow_ready:
            time.sleep(slow_ready[idx])
        if idx in fail_ready:
            return _make_healthz_body(ch.pid, cfg["app"]["options"]["instance_id"], rt_alive=False)
        return _make_healthz_body(ch.pid, cfg["app"]["options"]["instance_id"])

    launcher = FireSmokeLauncher(
        BOARD_CFG,
        samples_dir=samples_dir,
        data_dir=tmp_path / "data",
        ipc_dir=short_ipc,
        private_dir=tmp_path / "private",
        ready_timeout_s=ready_timeout_s,
        term_timeout_s=term_timeout_s,
        kill_grace_s=kill_grace_s,
        monitor_interval_s=60.0,
        env={} if env is None else env,
        probe_fn=probe_fn or (lambda url: "h264"),
        spawn_fn=spawn_fn,
        healthz_fn=healthz_fn,
        port_free_fn=port_free_fn or (lambda _h, _p: True),
        state_writer_fn=state_writer_fn,
        private_writer_fn=private_writer_fn,
        use_vb_loader=False,
    )
    return launcher, spawn_log


def test_b01_launcher_isolated_import_no_http_no_pil() -> None:
    """Importing fire_smoke_app.launcher never pulls in http.server or PIL."""
    code = "import sys, fire_smoke_app.launcher; assert 'http.server' not in sys.modules and 'PIL' not in sys.modules; print('OK')"
    assert subprocess.check_output([sys.executable, "-c", code], cwd=str(ROOT), text=True).strip() == "OK"


def test_b04_reap_failure_preserves_ownership_forbids_second_spawn_across_all_3_paths(tmp_path: Path) -> None:
    """B04: Group alive OR port occupied keeps child/pgid ownership, enters degraded, spawn==1 across switch/recovery/monitor."""
    # Path 1: Direct switch with unkillable group -> 503 reap_blocked, spawn==1, degraded, repeat switch still refuses!
    l_grp, sp_grp = _make_harness(tmp_path / "b04_grp", stubborn_on={1})
    l_grp.start()
    try:
        assert len(sp_grp) == 1
        code, r = l_grp.handle_switch({"action": "switch", "name": "normal_scene"})
        assert code == 503 and r["error"] == "reap_blocked" and r["runtime_phase"] == "degraded"
        assert len(sp_grp) == 1 and l_grp._child is not None and l_grp.get_status()["switch_in_progress"] is False
        # Repeat request re-checks old group and still forbids 2nd spawn!
        code2, r2 = l_grp.handle_switch({"action": "switch", "name": "normal_scene"})
        assert code2 == 503 and r2["error"] == "reap_blocked" and len(sp_grp) == 1
    finally:
        sp_grp[0][2].returncode = -9
        l_grp.stop()

    # Path 2: Port still occupied on direct switch & recovery candidate -> 503 reap_blocked, spawn==1, degraded
    port_free = {"ok": True}
    l_port, sp_port = _make_harness(tmp_path / "b04_port", port_free_fn=lambda _h, _p: port_free["ok"])
    l_port.start()
    try:
        port_free["ok"] = False
        code, r = l_port.handle_switch({"action": "switch", "name": "normal_scene"})
        assert code == 503 and r["error"] == "reap_blocked" and len(sp_port) == 1
        assert l_port.get_status()["runtime_phase"] == "degraded" and l_port.get_status()["switch_in_progress"] is False
    finally:
        port_free["ok"] = True
        l_port.stop()

    # Path 3: Automatic monitor path with port occupied -> enters degraded, spawn==1, monitor thread stays alive!
    pf3 = {"ok": True}
    l_mon, sp_mon = _make_harness(tmp_path / "b04_mon", port_free_fn=lambda _h, _p: pf3["ok"])
    l_mon.start()
    try:
        pf3["ok"] = False
        sp_mon[0][2].returncode = 137
        assert l_mon.monitor_tick() is True
        assert len(sp_mon) == 1 and l_mon.get_status()["runtime_phase"] == "degraded"
        assert l_mon._monitor_thread is not None and l_mon._monitor_thread.is_alive()
    finally:
        pf3["ok"] = True
        l_mon.stop()


def test_m01_lifecycle_mutex_stop_interrupts_probe_and_m02_stale_monitor_guard_and_m03_deadline(tmp_path: Path) -> None:
    """Verify M01 start/switch/stop mutex, M02 stale monitor barrier guard, and M03 strict readiness deadline."""
    # M01a: Concurrent switch during initial startup gets 409 (zero leaked 2nd child)
    entered_load = threading.Event()
    release_load = threading.Event()
    l_boot, sp_boot = _make_harness(tmp_path / "m01_boot")
    orig_load = l_boot._load_initial_sources

    def gated_load():
        entered_load.set()
        release_load.wait(2.0)
        return orig_load()

    l_boot._load_initial_sources = gated_load  # type: ignore[method-assign]
    t_start = threading.Thread(target=l_boot.start, daemon=True)
    t_start.start()
    assert entered_load.wait(2.0)
    code_race, r_race = l_boot.handle_switch({"action": "switch", "name": "normal_scene"})
    assert code_race == 409 and r_race["error"] == "switch_in_progress"
    release_load.set()
    t_start.join(timeout=3.0)
    assert len(sp_boot) == 1 and l_boot.get_status()["runtime_phase"] == "running"
    l_boot.stop()

    # M01b: stop() interrupts blocking RTSP probe & rejects new switches cleanly
    probe_started = threading.Event()

    def slow_probe(url: str, stop_event: threading.Event | None = None) -> str:
        probe_started.set()
        if stop_event is not None:
            stop_event.wait(5.0)
            if stop_event.is_set():
                raise RtspProbeError(503, "rtsp_probe_aborted", "aborted")
        return "h264"

    l_stop, _ = _make_harness(tmp_path / "m01_stop", probe_fn=slow_probe)
    l_stop.start()
    sw_res: list[tuple[int, dict[str, Any]]] = []
    t_sw = threading.Thread(target=lambda: sw_res.append(l_stop.handle_switch({"action": "set_rtsp", "url": "rtsp://10.0.0.2/s"})), daemon=True)
    t_sw.start()
    assert probe_started.wait(2.0)
    t0 = time.monotonic()
    l_stop.stop()
    t_sw.join(timeout=2.0)
    assert (time.monotonic() - t0) < 1.5 and sw_res and sw_res[0][0] == 503
    assert l_stop.handle_switch({"action": "switch", "name": "normal_scene"})[0] == 503

    # M02: Barrier-fixed stale monitor_tick from instance A returning AFTER switch to B must NOT overwrite or restart B!
    l_m02, sp_m02 = _make_harness(tmp_path / "m02")
    l_m02.start()
    try:
        hz_entered = threading.Event()
        hz_release = threading.Event()
        mode = {"ret": "success"}
        orig_hz = l_m02.healthz_fn

        def barrier_hz(h: str, p: int, t: float = 1.0):
            if not hz_entered.is_set():
                hz_entered.set()
                hz_release.wait(2.0)
                if mode["ret"] == "success":
                    return _make_healthz_body(sp_m02[0][2].pid, sp_m02[0][1]["app"]["options"]["instance_id"], fire_count=99)
                return None
            return orig_hz(h, p, t)

        l_m02.healthz_fn = barrier_hz
        t_mon = threading.Thread(target=l_m02.monitor_tick, daemon=True)
        t_mon.start()
        assert hz_entered.wait(2.0)
        assert l_m02.handle_switch({"action": "switch", "name": "normal_scene"})[0] == 200
        iid_b = l_m02.get_status()["active_instance_id"]
        hz_release.set()
        t_mon.join(timeout=2.0)
        assert l_m02.get_status()["active_instance_id"] == iid_b
        assert l_m02.get_status()["app_health"].get("fire_count", 0) == 0  # A's fire_count=99 did NOT overwrite B!

        # Same check with A failing -> must NOT revoke/restart healthy B!
        hz_entered.clear()
        hz_release.clear()
        mode["ret"] = "fail"
        t_mon2 = threading.Thread(target=l_m02.monitor_tick, daemon=True)
        t_mon2.start()
        assert hz_entered.wait(2.0)
        assert l_m02.handle_switch({"action": "switch", "name": "fire_smoke_alert"})[0] == 200
        iid_c = l_m02.get_status()["active_instance_id"]
        hz_release.set()
        t_mon2.join(timeout=2.0)
        assert l_m02.get_status()["active_instance_id"] == iid_c and l_m02.get_status()["runtime_phase"] == "running"
    finally:
        l_m02.stop()

    # M03: ready_timeout_s=0.04 with healthz delay 0.12s AND _check_ready_5points delay 0.12s MUST both reject (no snapshot write!)
    l_m03, _ = _make_harness(tmp_path / "m03", slow_ready_on={2: 0.12}, ready_timeout_s=0.04)
    l_m03.start()
    try:
        assert l_m03.handle_switch({"action": "switch", "name": "normal_scene"})[0] == 504
        assert not l_m03.state_path.exists()
    finally:
        l_m03.stop()

    l_m03b, _ = _make_harness(tmp_path / "m03b", ready_timeout_s=0.04)
    l_m03b.start()
    try:
        orig_chk = l_m03b._check_ready_5points
        delay_next = {"on": True}

        def slow_5pt(*a: Any, **kw: Any) -> bool:
            if delay_next["on"]:
                delay_next["on"] = False
                time.sleep(0.12)
            return orig_chk(*a, **kw)

        l_m03b._check_ready_5points = slow_5pt  # type: ignore[method-assign]
        code_5pt, _ = l_m03b.handle_switch({"action": "switch", "name": "normal_scene"})
        assert code_5pt == 504 and not l_m03b.state_path.exists()
    finally:
        l_m03b.stop()

    # M03c: Slow fsync_file_fn (0.12s > 0.04s budget) caught right before os.replace -> 504, old snapshot byte-identical, 0 .tmp!
    slow_fsync = {"on": False}

    def fsync_delay_writer(path: Any, obj: dict[str, Any], **kw: Any) -> None:
        if slow_fsync["on"]:
            slow_fsync["on"] = False
            write_state_atomic(path, obj, fsync_file_fn=lambda fd: (os.fsync(fd), time.sleep(0.12)), **kw)
        else:
            write_state_atomic(path, obj, **kw)

    l_m03c, _ = _make_harness(tmp_path / "m03c", state_writer_fn=fsync_delay_writer, ready_timeout_s=0.25)
    l_m03c.start()
    try:
        assert l_m03c.handle_switch({"action": "switch", "name": "fire_smoke_alert"})[0] == 200
        old_bytes = l_m03c.state_path.read_bytes()
        l_m03c.ready_timeout_s = 0.04
        slow_fsync["on"] = True
        code_fs, r_fs = l_m03c.handle_switch({"action": "switch", "name": "normal_scene"})
        assert code_fs == 504 and l_m03c.state_path.read_bytes() == old_bytes
        assert list(l_m03c.state_path.parent.glob("*.tmp")) == []
        assert r_fs["recovery_origin"] == "restored_previous"

        # M03d: Delay inside _build_snapshot_obj (0.12s > 0.04s) -> 504, old snapshot byte-identical, 0 .tmp!
        orig_snap = l_m03c._build_snapshot_obj
        l_m03c._build_snapshot_obj = lambda *a, **k: (time.sleep(0.12), orig_snap(*a, **k))[1]  # type: ignore[method-assign]
        code_sn, _ = l_m03c.handle_switch({"action": "switch", "name": "normal_scene"})
        assert code_sn == 504 and l_m03c.state_path.read_bytes() == old_bytes
        assert list(l_m03c.state_path.parent.glob("*.tmp")) == []

        # M03e: _stop_event set inside _build_snapshot_obj -> rejected (503), old snapshot byte-identical, 0 .tmp!
        l_m03c.ready_timeout_s = 1.0
        l_m03c._build_snapshot_obj = lambda *a, **k: (l_m03c._stop_event.set(), orig_snap(*a, **k))[1]  # type: ignore[method-assign]
        code_st, _ = l_m03c.handle_switch({"action": "switch", "name": "normal_scene"})
        assert code_st == 503 and l_m03c.state_path.read_bytes() == old_bytes
        assert list(l_m03c.state_path.parent.glob("*.tmp")) == []
    finally:
        l_m03c.stop()

    # M03f (Minor): **kw writer raising TypeError/ValueError MUST NOT be retried without pre_replace_check!
    writer_calls: list[bool] = []
    fail_with_type_err = {"on": False}

    def err_writer(path: Any, obj: dict[str, Any], **kw: Any) -> None:
        writer_calls.append("pre_replace_check" in kw and kw["pre_replace_check"] is not None)
        if fail_with_type_err["on"]:
            fail_with_type_err["on"] = False
            raise TypeError("injected writer internal TypeError")
        write_state_atomic(path, obj, **kw)

    l_m03f, _ = _make_harness(tmp_path / "m03f", state_writer_fn=err_writer, ready_timeout_s=0.5)
    l_m03f.start()
    try:
        assert l_m03f.handle_switch({"action": "switch", "name": "fire_smoke_alert"})[0] == 200
        old_bytes_f = l_m03f.state_path.read_bytes()
        writer_calls.clear()
        fail_with_type_err["on"] = True
        code_te, _ = l_m03f.handle_switch({"action": "switch", "name": "normal_scene"})
        assert code_te == 502 and writer_calls == [True] and l_m03f.state_path.read_bytes() == old_bytes_f
    finally:
        l_m03f.stop()


def test_b1_ipc_b3_commit_points_real_3point_subprocess_abort_and_pid1(tmp_path: Path) -> None:
    """Verify B1 fchown/fchmod/ENOSPC/cleanup_errors, B3 pre/post-replace groups, real 3-point subprocess crash, and PID1."""
    # B1: fchown/fchmod double replace, O_NOFOLLOW, future mtime, wrong iid, ENOSPC, fatal control.sock
    chowns: list[tuple[int, int, int]] = []
    pdir, ldir = tmp_path / "ipc" / "preview", tmp_path / "ipc" / "lease"
    pdir.mkdir(parents=True)
    ldir.mkdir(parents=True)
    lf = ldir / "preview.lease"
    app = FireSmokeApp()
    app.configure({"instance_id": "iid-b1", "preview_stream_id": "cam-01", "preview_dir": str(pdir), "lease_path": str(lf), "chown_hook": lambda fd, u, g: chowns.append((fd, u, g))}, "dev")
    lf.write_text(json.dumps({"instance_id": "iid-b1"}))
    from tests.test_vb_fire_smoke_app_events import _FakeCtx, _make_frame
    ctx = _FakeCtx(0, "cam-01")
    app.on_frame(ctx, _make_frame(1, 1000.0, []))
    app._last_preview_mono = -1e9
    assert app._write_preview_once() is True
    ino1 = (pdir / "preview.bin").stat().st_ino
    c1 = len(chowns)
    assert c1 >= 1 and (pdir / "preview.bin").stat().st_mode & 0o777 == 0o640
    app.on_frame(ctx, _make_frame(2, 2000.0, []))
    app._last_preview_mono = -1e9
    assert app._write_preview_once() is True and (pdir / "preview.bin").stat().st_ino != ino1 and len(chowns) > c1
    assert all((u, g) == (0, 10001) for _, u, g in chowns)
    sym = ldir / "sym.lease"
    sym.symlink_to(lf)
    app.lease_path = str(sym)
    assert app._lease_valid() is False
    app.lease_path = str(lf)
    app._chown_hook = lambda fd, u, g: (_ for _ in ()).throw(OSError(28, "ENOSPC"))
    app.on_frame(ctx, _make_frame(3, 3000.0, []))
    app._last_preview_mono = -1e9
    assert app._write_preview_once() is False and app.preview_write_errors == 1
    app.close()

    # Fatal control.sock on symlink
    bad_ipc = tmp_path / "bad_ipc"
    (bad_ipc / "ctl").mkdir(parents=True)
    (bad_ipc / "ctl" / "control.sock").symlink_to(tmp_path / "missing")
    with pytest.raises(FatalControlSocketError):
        FireSmokeLauncher(BOARD_CFG, samples_dir=tmp_path, data_dir=tmp_path / "d", ipc_dir=bad_ipc, use_vb_loader=False).start()

    # B3 pre-replace failure group vs post-replace fsync_dir failure (keep B, 200, no rollback)
    inject: dict[str, Any] = {"mode": None}

    def flaky_writer(path: Any, obj: dict[str, Any], **kw: Any) -> None:
        m = inject["mode"]
        if m == "mkstemp":
            write_state_atomic(path, obj, mkstemp_fn=lambda **k: (_ for _ in ()).throw(OSError(28, "ENOSPC")), **kw)
        elif m == "fsync_file":
            write_state_atomic(path, obj, fsync_file_fn=lambda fd: (_ for _ in ()).throw(OSError("fsync fail")), **kw)
        elif m == "chmod":
            write_state_atomic(path, obj, chmod_fn=lambda p, mode: (_ for _ in ()).throw(OSError("chmod fail")), **kw)
        elif m == "replace":
            write_state_atomic(path, obj, replace_fn=lambda a, b: (_ for _ in ()).throw(OSError(28, "ENOSPC")), **kw)
        elif m == "fsync_dir":
            write_state_atomic(path, obj, fsync_dir_fn=lambda d: (_ for _ in ()).throw(OSError("dir fsync fail")), **kw)
        else:
            write_state_atomic(path, obj, **kw)

    l_b3, _ = _make_harness(tmp_path / "b3", state_writer_fn=flaky_writer)
    l_b3.start()
    try:
        assert l_b3.handle_switch({"action": "switch", "name": "normal_scene"})[0] == 200
        bytes_a = l_b3.state_path.read_bytes()
        for mode in ("mkstemp", "fsync_file", "chmod", "replace"):
            inject["mode"] = mode
            code, r = l_b3.handle_switch({"action": "switch", "name": "fire_smoke_alert"})
            inject["mode"] = None
            assert code == 502 and l_b3.state_path.read_bytes() == bytes_a and r["recovery_origin"] == "restored_previous"
        inject["mode"] = "fsync_dir"
        code, r_post = l_b3.handle_switch({"action": "switch", "name": "fire_smoke_alert"})
        inject["mode"] = None
        assert code == 200 and r_post["ok"] is True and l_b3.post_replace_sync_errors == 1
        assert json.loads(l_b3.state_path.read_text())["active_source"]["key"] == "fire_smoke_alert"
    finally:
        l_b3.stop()

    # M10: Real FireSmokeLauncher UDS 3-point crash abort & restart convergence (before replace -> A, after replace pre-reply -> B, after reply -> B)
    def _uds_post(sock_path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raw = json.dumps(body).encode()
        req = f"POST /switch HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(raw)}\r\nConnection: close\r\n\r\n".encode() + raw
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(3.0)
        try:
            s.connect(sock_path)
            s.sendall(req)
            buf = bytearray()
            while True:
                ch = s.recv(4096)
                if not ch:
                    break
                buf.extend(ch)
        finally:
            s.close()
        idx = buf.find(b"\r\n\r\n")
        assert idx > 0
        return int(buf[:idx].split(b" ", 2)[1]), json.loads(buf[idx + 4 :].decode())

    child_driver = """
import json, os, sys, time
from pathlib import Path
from fire_smoke_app.launcher import FireSmokeLauncher
from fire_smoke_app.state_io import write_state_atomic
data_dir, samples_dir, ipc_dir, pt = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
board = {"device_id":"rk-c3","stream_id":"cam-01","backend":"rknn","model_path":"/app/m.rknn","input_size":640,"conf_threshold":0.35,"nms_threshold":0.45,"publish_hz":1.0,"debouncer":{"window_size":8,"min_hits":5,"cooldown_s":5.0},"mqtt":{"host":"127.0.0.1","port":1883,"topic_prefix":"t"}}
class FC:
    pid = 61001
    returncode = None
    _fake_pgid_disabled = True
    def poll(self): return self.returncode
    def terminate(self): self.returncode = 0
    def kill(self): self.returncode = -9
    def wait(self, timeout=None): return 0
cur = {"iid": ""}
def sp(cfg_p, env):
    cur["iid"] = json.loads(Path(cfg_p).read_text())["app"]["options"]["instance_id"]
    return FC()
def hz(h, p, t=1.0):
    now = int(time.time()*1000) + 20
    return {"status":"ok","supervisor":{"pid":61001},"shards":[{"index":0,"alive":True,"restarts":0,"app_error":None,"runtime":{"alive":True,"restarts":0},"app":{"instance_id":cur["iid"],"stream_id":"cam-01","first_frame_seen":True,"first_frame_wall_ms":now,"last_frame_seq":1,"last_frame_wall_ms":now}}]}
def writer(p, obj, **kw):
    if pt == "before_replace":
        write_state_atomic(p, obj, replace_fn=lambda a, b: os._exit(137))
    write_state_atomic(p, obj, **kw)
    if pt == "after_replace_pre_reply":
        os._exit(137)
l = FireSmokeLauncher(board, samples_dir=samples_dir, data_dir=data_dir, ipc_dir=ipc_dir, private_dir=data_dir/"priv", monitor_interval_s=60.0, spawn_fn=sp, healthz_fn=hz, port_free_fn=lambda h,p: True, state_writer_fn=writer, use_vb_loader=False)
l.start()
print("READY", flush=True)
time.sleep(5.0)
"""
    for point, expected_key in (("before_replace", "fire_smoke_alert"), ("after_replace_pre_reply", "normal_scene"), ("after_reply", "normal_scene")):
        cdir = tmp_path / f"uds_crash_{point}"
        sdir = cdir / "samples"
        sdir.mkdir(parents=True)
        (sdir / "fire_smoke_alert.mp4").write_bytes(b"a")
        (sdir / "normal_scene.mp4").write_bytes(b"b")
        write_state_atomic(cdir / "data" / "vb-state" / "source_state.json", {"version": 1, "active_source": {"kind": "sample", "key": "fire_smoke_alert", "url": f"file://{(sdir/'fire_smoke_alert.mp4').resolve()}", "codec": ""}, "saved_rtsp": None, "rtsp_cleared": False, "updated_at_ms": 1})
        ipc_short = Path(tempfile.mkdtemp(prefix="fsc-"))
        proc = subprocess.Popen([sys.executable, "-c", child_driver, str(cdir / "data"), str(sdir), str(ipc_short), point], cwd=str(ROOT), stdout=subprocess.PIPE, text=True)
        assert proc.stdout is not None and proc.stdout.readline().strip() == "READY"
        sock_p = str(ipc_short / "ctl" / "control.sock")
        if point == "after_reply":
            code_r, body_r = _uds_post(sock_p, {"action": "switch", "name": "normal_scene"})
            assert code_r == 200 and body_r["active_source"] == "normal_scene"
            proc.kill()
        else:
            with pytest.raises((OSError, AssertionError, ValueError)):
                _uds_post(sock_p, {"action": "switch", "name": "normal_scene"})
        proc.wait(timeout=3.0)
        # Restart fresh launcher on same data_dir -> converges to disk with zero lingering 409!
        l_re, _ = _make_harness(cdir)
        l_re.start()
        try:
            assert l_re.get_status()["active_source"] == expected_key
            assert l_re.get_status()["active_instance_id"]
            assert l_re.handle_switch({"action": "switch", "name": "fire_smoke_alert"})[0] == 200
        finally:
            l_re.stop()

    # M10: Real HTTP 503 degraded /healthz server parsed via _fetch_healthz + cleanup_errors logged/counted
    from http.server import BaseHTTPRequestHandler, HTTPServer
    spawn_ts = int(time.time() * 1000)
    body_503 = _make_healthz_body(777, "iid-503", rt_alive=True, wall_ms=spawn_ts + 50)
    body_503["status"] = "degraded"

    class _H503(BaseHTTPRequestHandler):
        def log_message(self, *a): return
        def do_GET(self):
            raw = json.dumps(body_503).encode()
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    hs = HTTPServer(("127.0.0.1", 0), _H503)
    threading.Thread(target=hs.handle_request, daemon=True).start()
    fetched = _fetch_healthz("127.0.0.1", hs.server_address[1], 1.0)
    hs.server_close()
    assert fetched is not None and fetched["status"] == "degraded"

    # Real PID 1 -pgid reap of stubborn child + grandchild & cleanup_errors counter
    rl = FireSmokeLauncher(BOARD_CFG, samples_dir=tmp_path, data_dir=tmp_path / "rd", ipc_dir=Path(tempfile.mkdtemp(prefix="fs-")), term_timeout_s=0.15, kill_grace_s=0.8, port_free_fn=lambda _h, _p: True, use_vb_loader=False)
    assert rl._check_ready_5points(fetched, 777, "iid-503", spawn_ts) is True
    (rl.ipc_dir / "lease").mkdir(parents=True)
    (rl.ipc_dir / "lease" / "preview.lease").mkdir()  # directory at file path -> unlink OSError!
    assert rl.cleanup_preview_and_lease() is False and rl.cleanup_errors >= 1
    stubborn = subprocess.Popen([sys.executable, "-c", "import signal, subprocess, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); time.sleep(30)"], start_new_session=True)
    time.sleep(0.15)
    pgid = os.getpgid(stubborn.pid)
    rl._child, rl._child_pgid = stubborn, pgid
    rl._reap_child()
    assert rl.forced_kill_count == 1 and not rl._pgid_alive(pgid)

    # RTSP_URL env override -> 409; empty env restores disk; clear_rtsp deletes legacy file
    e_dir = tmp_path / "env_t"
    l1, _ = _make_harness(e_dir)
    l1.start()
    assert l1.handle_switch({"action": "switch", "name": "normal_scene"})[0] == 200
    l1.stop()
    l_env, _ = _make_harness(e_dir, env={"RTSP_URL": "rtsp://u:p@10.0.0.9/s"})
    l_env.start()
    assert l_env.handle_switch({"action": "set_rtsp", "url": "rtsp://10.0.0.10/s2"})[0] == 409
    assert l_env.handle_switch({"action": "clear_rtsp"})[0] == 409
    l_env.stop()
    l_after, _ = _make_harness(e_dir, env={"RTSP_URL": ""})
    l_after.start()
    assert l_after.get_status()["active_source"] == "normal_scene"
    l_after.stop()


def test_m06_m07_rtsp_sdp_multitrack_slow_tls_daemon_dns_exit_and_truncated_body() -> None:
    """Verify M6 duplicate multi-track + M07 slow TLS deadline, non-blocking daemon DNS exit, and truncated body rejection."""
    assert parse_sdp_video_codec("m=video 0 RTP/AVP 96\na=rtpmap:96 H264/90000\n") == "h264"
    assert parse_sdp_video_codec("m=video 0 RTP/AVP 96\na=rtpmap:96 HEVC/90000\n") == "h265"
    for sdp in (
        "m=video 0 RTP/AVP 96\na=rtpmap:96 H264/90000\nm=video 0 RTP/AVP 97\na=rtpmap:97 H264/90000\nm=video 0 RTP/AVP 98\na=rtpmap:98 H265/90000\n",
        "m=video 0 RTP/AVP 98\na=rtpmap:98 H265/90000\nm=video 0 RTP/AVP 96\na=rtpmap:96 H264/90000\nm=video 0 RTP/AVP 97\na=rtpmap:97 H264/90000\n",
        "m=video 0 RTP/AVP 96\na=rtpmap:96 H264/90000\nm=video 0 RTP/AVP 97\na=rtpmap:97 H265/90000\nm=video 0 RTP/AVP 98\na=rtpmap:98 H265/90000\n",
        "m=video 0 RTP/AVP 97\na=rtpmap:97 H265/90000\nm=video 0 RTP/AVP 98\na=rtpmap:98 H265/90000\nm=video 0 RTP/AVP 96\na=rtpmap:96 H264/90000\n",
    ):
        with pytest.raises(RtspProbeError) as ei:
            parse_sdp_video_codec(sdp)
        assert ei.value.status_code == 400 and ei.value.code == "ambiguous_multi_video_track"

    # M07a: Subprocess with stuck blocking DNS exits promptly (daemon thread does NOT block interpreter exit!)
    dns_code = (
        "import time\n"
        "from fire_smoke_app.rtsp_probe import probe_rtsp_codec, RtspProbeError\n"
        "try:\n"
        "    probe_rtsp_codec('rtsp://stuck.local/s', deadline_s=0.1, getaddrinfo_fn=lambda *a: (time.sleep(30) or []))\n"
        "except RtspProbeError as e:\n"
        "    assert e.status_code == 504\n"
        "    print('EXITED')\n"
    )
    t0 = time.monotonic()
    res = subprocess.run([sys.executable, "-c", dns_code], cwd=str(ROOT), capture_output=True, text=True, timeout=3.0)
    assert res.returncode == 0 and "EXITED" in res.stdout and (time.monotonic() - t0) < 1.5

    def _serve_once(handler_fn: Any) -> int:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]

        def _run() -> None:
            try:
                c, _ = srv.accept()
                handler_fn(c)
                c.close()
            finally:
                srv.close()

        threading.Thread(target=_run, daemon=True).start()
        return port

    # M07b: Slow TLS handshake AND 0.12s SSLContext creation delay share single 0.15s budget (tightened bound!)
    p_slow_tls = _serve_once(lambda c: time.sleep(1.0))
    t0 = time.monotonic()
    with pytest.raises(RtspProbeError) as ei_tls:
        probe_rtsp_codec(f"rtsps://127.0.0.1:{p_slow_tls}/s", deadline_s=0.15)
    assert ei_tls.value.status_code == 504 and (time.monotonic() - t0) < 0.25

    import ssl as _ssl
    orig_ctx = _ssl.create_default_context
    p_slow_ctx = _serve_once(lambda c: time.sleep(1.0))

    def _slow_ctx() -> _ssl.SSLContext:
        time.sleep(0.12)
        return orig_ctx()

    _ssl.create_default_context = _slow_ctx  # type: ignore[assignment]
    try:
        t0 = time.monotonic()
        with pytest.raises(RtspProbeError) as ei_ctx:
            probe_rtsp_codec(f"rtsps://127.0.0.1:{p_slow_ctx}/s", deadline_s=0.15)
        elapsed_ctx = time.monotonic() - t0
        assert ei_ctx.value.status_code == 504 and elapsed_ctx < 0.22, f"ctx+TLS exceeded budget: {elapsed_ctx:.3f}s"
    finally:
        _ssl.create_default_context = orig_ctx  # type: ignore[assignment]

    # M07c: Truncated DESCRIBE body (EOF before Content-Length) rejected with 502 rtsp_truncated_response!
    def _trunc_rtsp(c: socket.socket) -> None:
        c.recv(4096)
        c.sendall(b"RTSP/1.0 200 OK\r\nCSeq: 1\r\n\r\n")
        c.recv(4096)
        partial = b"v=0\r\nm=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\n"
        c.sendall(f"RTSP/1.0 200 OK\r\nCSeq: 2\r\nContent-Length: {len(partial) + 80}\r\n\r\n".encode() + partial)

    p_trunc = _serve_once(_trunc_rtsp)
    with pytest.raises(RtspProbeError) as ei_tr:
        probe_rtsp_codec(f"rtsp://127.0.0.1:{p_trunc}/s", deadline_s=2.0)
    assert ei_tr.value.code == "rtsp_truncated_response"
