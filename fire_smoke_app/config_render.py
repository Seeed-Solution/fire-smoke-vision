"""Pure board YAML -> vb.config/1 renderer and launcher probe/health helpers."""
from __future__ import annotations

import inspect
import json
import socket
import threading
from typing import Any, Callable
import urllib.error
import urllib.request

from .threshold import (
    native_strict_cutoff_f32,
    to_f32,
    validate_board_config,
    validate_decoder_spec,
    validate_vb_config_object,
)

BACKEND_MAP = {
    "tensorrt": "trt",
    "trt": "trt",
    "rknn": "rknn",
    "onnx": "onnx",
    "cpu": "cpu",
    "synthetic": "synthetic",
}


def resolve_decoder_and_input(board_cfg: dict[str, Any], vb_backend: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return explicit 2-class YOLO11 decoder and RGB/255 input spec (never YOLOX fallback)."""
    if "decoder" in board_cfg:
        decoder = validate_decoder_spec(board_cfg["decoder"])
    elif vb_backend == "rknn":
        decoder = {"type": "yolov8_dfl", "num_classes": 2, "reg_max": 16, "strides": [8, 16, 32]}
    else:
        decoder = {"type": "yolov8", "num_classes": 2}
    raw_inp = board_cfg.get("input")
    if isinstance(raw_inp, dict):
        inp = {"color_order": raw_inp.get("color_order", "rgb"), "divide": float(raw_inp.get("divide", 255.0))}
    else:
        inp = {"color_order": "rgb", "divide": 255.0}
    return decoder, inp


def render_vb_config(
    board_cfg: dict[str, Any],
    *,
    src: dict[str, str],
    instance_id: str,
    source_epoch: int,
    device_id: str,
    stream_id: str,
    vb_backend: str,
    model_path: str,
    model_sha256: str = "",
    publish_hz: float = 1.0,
    mqtt_enabled: bool = True,
    mqtt_host: str = "127.0.0.1",
    mqtt_port: int = 1883,
    topic_prefix: str = "vision/fire-smoke",
    health_host: str = "127.0.0.1",
    health_port: int = 8099,
    preview_dir: str = "/run/fire-smoke-ipc/preview",
    lease_path: str = "/run/fire-smoke-ipc/lease/preview.lease",
    preview_gid: int = 10001,
    use_vb_loader: bool = True,
) -> dict[str, Any]:
    """Validate raw board YAML first (M08), render explicit YOLO11 decoder (B02), and validate."""
    validate_board_config(board_cfg)
    conf = float(board_cfg.get("conf_threshold", 0.35))
    nms = float(board_cfg.get("nms_threshold", 0.45))
    size_raw = board_cfg.get("input_size", 640)
    input_size = list(size_raw) if isinstance(size_raw, list) else [int(size_raw), int(size_raw)]
    deb_cfg: dict[str, Any] = dict(board_cfg.get("debouncer") or {})
    deb_cfg["min_confidence"] = float(to_f32(conf))
    deb_cfg.setdefault("window_size", 8)
    deb_cfg.setdefault("min_hits", 5)
    deb_cfg.setdefault("cooldown_s", 5.0)

    decoder, inp_spec = resolve_decoder_and_input(board_cfg, vb_backend)
    backend_obj: dict[str, Any] = {
        "name": vb_backend,
        "model_path": model_path,
        "input_size": input_size,
        "score_threshold": native_strict_cutoff_f32(conf),
        "nms_threshold": nms,
        "decoder": decoder,
        "input": inp_spec,
    }
    if model_sha256:
        backend_obj["model_sha256"] = model_sha256

    stream_opts: dict[str, Any] = {"analyzers": [{"name": "temporal_debounce", "config": deb_cfg}]}
    if src.get("kind") == "rtsp" and src.get("codec"):
        stream_opts["codec"] = src["codec"]

    cfg: dict[str, Any] = {
        "schema": "vb.config/1",
        "device_id": device_id,
        "backend": backend_obj,
        "runtime": {"restart_backoff_s": 300.0},
        "analyzers": {"plugins": []},
        "mqtt": {
            "host": mqtt_host,
            "port": mqtt_port,
            "topic_root": f"{topic_prefix}/vb/{device_id}",
            "publish_topic_root": topic_prefix,
            "control_enabled": False,
        },
        "health": {"host": health_host, "port": health_port},
        "streams_file": "",
        "streams": [
            {
                "stream_id": stream_id,
                "url": src["url"],
                "transport": "tcp",
                "score_threshold": native_strict_cutoff_f32(conf),
                "options": stream_opts,
            }
        ],
        "app": {
            "module": "fire_smoke_app.app:FireSmokeApp",
            "options": {
                "instance_id": instance_id,
                "source_epoch": source_epoch,
                "publish_hz": publish_hz,
                "preview_stream_id": stream_id,
                "preview_dir": preview_dir,
                "lease_path": lease_path,
                "preview_gid": preview_gid,
                "mqtt": {
                    "enabled": mqtt_enabled,
                    "host": mqtt_host,
                    "port": mqtt_port,
                    "topic_prefix": topic_prefix,
                },
            },
        },
    }
    validate_vb_config_object(cfg, use_vb_loader=use_vb_loader)
    return cfg


def port_is_free(host: str, port: int) -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def fetch_healthz(host: str, port: int, timeout_s: float = 1.0) -> dict[str, Any] | None:
    if timeout_s <= 0.0:
        return None
    url = f"http://{host}:{port}/healthz"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        try:
            return json.loads(err.read().decode("utf-8"))
        except Exception:
            return None
    except Exception:
        return None


def call_with_optional_stop(fn: Callable[..., Any], url: str, stop_event: threading.Event) -> str:
    try:
        if "stop_event" in inspect.signature(fn).parameters:
            return fn(url, stop_event=stop_event)
    except (TypeError, ValueError):
        pass
    return fn(url)


def call_healthz_budget(fn: Callable[..., Any], host: str, port: int, rem_s: float) -> dict[str, Any] | None:
    if rem_s <= 0.0:
        return None
    try:
        if len(inspect.signature(fn).parameters) >= 3:
            return fn(host, port, min(1.0, rem_s))
    except (TypeError, ValueError):
        pass
    return fn(host, port)


def call_state_writer(
    fn: Callable[..., Any],
    path: Any,
    obj: dict[str, Any],
    *,
    pre_replace_check: Callable[[], None] | None = None,
) -> None:
    """Run pre_replace_check right before writer invocation and forward it to atomic replace (M03)."""
    if pre_replace_check is not None:
        pre_replace_check()
    supports_check = False
    try:
        params = inspect.signature(fn).parameters
        supports_check = "pre_replace_check" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        supports_check = False
    if supports_check:
        fn(path, obj, pre_replace_check=pre_replace_check)
    else:
        fn(path, obj)
