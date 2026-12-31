"""Float32 threshold parity and pre-write vb.config validation (stdlib only)."""
from __future__ import annotations

import json
import math
import os
import re
import struct
import tempfile
from typing import Any

NATIVE_NMS_THRESHOLD = 0.45
MAX_WINDOW_SIZE = 1024
ALLOWED_DEBOUNCE_KEYS = frozenset({"window_size", "min_hits", "min_confidence", "cooldown_s"})
BOARD_DEBOUNCE_KEYS = frozenset({"window_size", "min_hits", "cooldown_s"})
DEFAULT_DEBOUNCE_CFG: dict[str, Any] = {
    "window_size": 8,
    "min_hits": 5,
    "min_confidence": 0.35,
    "cooldown_s": 5.0,
}
ALLOWED_FIRE_SMOKE_DECODERS = frozenset({"yolov8", "yolov8_dfl"})
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def to_f32(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Expected numeric float, got {type(value).__name__}")
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def nextafter_f32_down(value: float) -> float:
    f32 = to_f32(value)
    if not math.isfinite(f32) or f32 <= 0.0:
        raise ValueError(f"nextafter_f32_down requires positive finite float, got {value!r}")
    (bits,) = struct.unpack("<I", struct.pack("<f", f32))
    return struct.unpack("<f", struct.pack("<I", bits - 1))[0]


def native_strict_cutoff_f32(conf_threshold: float) -> float:
    """Map inclusive >= conf_threshold to native strict > score_threshold (float32)."""
    if isinstance(conf_threshold, bool) or not isinstance(conf_threshold, (int, float)):
        raise ValueError(f"conf_threshold must be finite number, got {conf_threshold!r}")
    raw = float(conf_threshold)
    if not math.isfinite(raw) or raw < 0.0 or raw > 1.0:
        raise ValueError(f"conf_threshold must be finite in [0.0, 1.0], got {conf_threshold!r}")
    f32 = to_f32(raw)
    return 0.0 if f32 == 0.0 else nextafter_f32_down(f32)


def is_valid_score_f32(score: float, min_confidence: float) -> bool:
    """Match native temporal_debounce.cpp:206 finite float32 >= semantics."""
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return False
    s = float(score)
    if not math.isfinite(s):
        return False
    sf32, mf32 = to_f32(s), to_f32(min_confidence)
    return math.isfinite(sf32) and math.isfinite(mf32) and (sf32 >= mf32)


def _check_exact_int(val: Any, name: str, lo: int, hi: int) -> int:
    if type(val) is not int:
        raise ValueError(f"{name} must be exact int (no bool/float/null), got {val!r}")
    if val < lo or val > hi:
        raise ValueError(f"{name} out of range [{lo}, {hi}], got {val}")
    return val


def validate_temporal_debounce_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize temporal_debounce config; reject unknown keys and explicit null."""
    if not isinstance(cfg, dict):
        raise ValueError("temporal_debounce config must be a dict")
    unknown = sorted(set(cfg.keys()) - ALLOWED_DEBOUNCE_KEYS)
    if unknown:
        raise ValueError(f"temporal_debounce: unknown or disallowed config key(s): {unknown}")
    for key in ALLOWED_DEBOUNCE_KEYS:
        if key in cfg and cfg[key] is None:
            raise ValueError(f"temporal_debounce.{key} must not be null")

    ws_raw = cfg["window_size"] if "window_size" in cfg else DEFAULT_DEBOUNCE_CFG["window_size"]
    window_size = _check_exact_int(ws_raw, "temporal_debounce.window_size", 1, MAX_WINDOW_SIZE)
    mh_raw = cfg["min_hits"] if "min_hits" in cfg else DEFAULT_DEBOUNCE_CFG["min_hits"]
    min_hits = _check_exact_int(mh_raw, "temporal_debounce.min_hits", 1, window_size)

    mc_raw = cfg["min_confidence"] if "min_confidence" in cfg else DEFAULT_DEBOUNCE_CFG["min_confidence"]
    if isinstance(mc_raw, bool) or not isinstance(mc_raw, (int, float)):
        raise ValueError(f"temporal_debounce.min_confidence must be finite number, got {mc_raw!r}")
    mc = float(mc_raw)
    if not math.isfinite(mc) or mc <= 0.0 or mc > 1.0:
        raise ValueError(f"temporal_debounce.min_confidence must be finite in (0.0, 1.0], got {mc_raw!r}")

    cd_raw = cfg["cooldown_s"] if "cooldown_s" in cfg else DEFAULT_DEBOUNCE_CFG["cooldown_s"]
    if isinstance(cd_raw, bool) or not isinstance(cd_raw, (int, float)):
        raise ValueError(f"temporal_debounce.cooldown_s must be finite number, got {cd_raw!r}")
    cd = float(cd_raw)
    if not math.isfinite(cd) or cd < 0.0:
        raise ValueError(f"temporal_debounce.cooldown_s must be finite >= 0.0, got {cd_raw!r}")

    return {
        "window_size": window_size,
        "min_hits": min_hits,
        "min_confidence": float(to_f32(mc)),
        "cooldown_s": cd,
    }


def validate_decoder_spec(decoder: Any) -> dict[str, Any]:
    """Validate explicit 2-class YOLO11 decoder (forbidding silent YOLOX fallback)."""
    if not isinstance(decoder, dict):
        raise ValueError("backend.decoder must be a non-empty object (YOLOX default is forbidden)")
    dtype = decoder.get("type")
    if dtype not in ALLOWED_FIRE_SMOKE_DECODERS:
        raise ValueError(f"backend.decoder.type must be one of {sorted(ALLOWED_FIRE_SMOKE_DECODERS)}, got {dtype!r}")
    nc = _check_exact_int(decoder.get("num_classes"), "backend.decoder.num_classes", 2, 2)
    out: dict[str, Any] = {"type": dtype, "num_classes": nc}
    if dtype == "yolov8_dfl":
        allowed = {"type", "num_classes", "reg_max", "strides"}
        extra = sorted(set(decoder.keys()) - allowed)
        if extra:
            raise ValueError(f"backend.decoder unknown key(s): {extra}")
        reg_max = _check_exact_int(decoder.get("reg_max", 16), "backend.decoder.reg_max", 1, 64)
        strides = decoder.get("strides", [8, 16, 32])
        if not isinstance(strides, list) or strides != [8, 16, 32]:
            raise ValueError(f"backend.decoder.strides must be [8, 16, 32], got {strides!r}")
        out["reg_max"] = reg_max
        out["strides"] = list(strides)
    else:
        extra = sorted(set(decoder.keys()) - {"type", "num_classes"})
        if extra:
            raise ValueError(f"backend.decoder unknown key(s): {extra}")
    return out


def validate_board_config(board_cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate raw board YAML BEFORE defaults or float casting (M08)."""
    if not isinstance(board_cfg, dict):
        raise ValueError("board config must be a mapping")
    for req_key in ("conf_threshold", "nms_threshold", "input_size", "publish_hz"):
        if req_key in board_cfg and board_cfg[req_key] is None:
            raise ValueError(f"board.{req_key} must not be null")

    conf_raw = board_cfg.get("conf_threshold", 0.35)
    if isinstance(conf_raw, bool) or not isinstance(conf_raw, (int, float)):
        raise ValueError(f"board.conf_threshold must be finite number, got {conf_raw!r}")
    conf = float(conf_raw)
    if not math.isfinite(conf) or conf <= 0.0 or conf > 1.0:
        raise ValueError(f"board.conf_threshold must be finite in (0.0, 1.0], got {conf_raw!r}")

    nms_raw = board_cfg.get("nms_threshold", NATIVE_NMS_THRESHOLD)
    if isinstance(nms_raw, bool) or not isinstance(nms_raw, (int, float)) or not math.isfinite(float(nms_raw)) or float(nms_raw) != NATIVE_NMS_THRESHOLD:
        raise ValueError(f"board.nms_threshold must be {NATIVE_NMS_THRESHOLD}, got {nms_raw!r}")

    size_raw = board_cfg.get("input_size", 640)
    if isinstance(size_raw, list):
        if len(size_raw) != 2 or any(type(v) is not int or v <= 0 for v in size_raw):
            raise ValueError(f"board.input_size must be positive int or [w, h], got {size_raw!r}")
    else:
        _check_exact_int(size_raw, "board.input_size", 32, 4096)

    if "debouncer" in board_cfg:
        deb_raw = board_cfg["debouncer"]
        if not isinstance(deb_raw, dict):
            raise ValueError("board.debouncer must be a mapping")
        # M08: Board YAML specifies threshold ONLY via top-level conf_threshold; forbid debouncer.min_confidence!
        disallowed = sorted(set(deb_raw.keys()) - BOARD_DEBOUNCE_KEYS)
        if disallowed:
            raise ValueError(f"board.debouncer: disallowed or unknown key(s) {disallowed} (use top-level conf_threshold)")
        validate_temporal_debounce_config({**deb_raw, "min_confidence": conf})

    if "decoder" in board_cfg:
        if board_cfg["decoder"] is None:
            raise ValueError("board.decoder must not be null")
        validate_decoder_spec(board_cfg["decoder"])

    if "model_sha256" in board_cfg:
        sha = board_cfg["model_sha256"]
        if not isinstance(sha, str) or (sha and not _SHA256_RE.match(sha)):
            raise ValueError(f"board.model_sha256 must be 64 hex chars, got {sha!r}")

    if "input" in board_cfg:
        inp = board_cfg["input"]
        if not isinstance(inp, dict) or set(inp.keys()) - {"color_order", "divide"}:
            raise ValueError(f"board.input invalid: {inp!r}")
        if inp.get("color_order", "rgb") not in {"rgb", "bgr"}:
            raise ValueError(f"board.input.color_order invalid: {inp!r}")
        dv = inp.get("divide", 255.0)
        if isinstance(dv, bool) or not isinstance(dv, (int, float)) or not math.isfinite(float(dv)) or float(dv) <= 0.0:
            raise ValueError(f"board.input.divide must be positive finite number, got {dv!r}")

    return board_cfg


def extract_stream_analyzers(spec: Any) -> list[dict[str, Any]]:
    """Read stream-level options.analyzers for FireSmokeApp.analyzers(spec)."""
    opts = getattr(spec, "options", None)
    if not isinstance(opts, dict) or not isinstance(opts.get("analyzers"), list):
        return []
    out: list[dict[str, Any]] = []
    for item in opts["analyzers"]:
        if isinstance(item, dict):
            entry = {"name": item.get("name"), "config": dict(item.get("config") or {})}
            if entry["name"] == "temporal_debounce":
                entry["config"] = validate_temporal_debounce_config(entry["config"])
            out.append(entry)
    return out


def validate_vb_config_object(cfg: dict[str, Any], *, use_vb_loader: bool = True) -> None:
    """Strict pre-write validation of rendered vb.config/1 object (B02, M07, M08)."""
    if not isinstance(cfg, dict):
        raise ValueError("vb.config must be a JSON object")
    if "plugins" in cfg:
        raise ValueError("top-level 'plugins' is forbidden; use 'analyzers': {'plugins': [...]}")
    backend = cfg.get("backend")
    if not isinstance(backend, dict):
        raise ValueError("backend must be an object")
    validate_decoder_spec(backend.get("decoder"))
    inp = backend.get("input")
    if not isinstance(inp, dict) or inp.get("color_order") not in {"rgb", "bgr"}:
        raise ValueError(f"backend.input must specify color_order and divide, got {inp!r}")
    dv = inp.get("divide")
    if isinstance(dv, bool) or not isinstance(dv, (int, float)) or not math.isfinite(float(dv)) or float(dv) <= 0.0:
        raise ValueError(f"backend.input.divide must be finite > 0, got {dv!r}")
    if "model_sha256" in backend:
        sha = backend["model_sha256"]
        if not isinstance(sha, str) or (sha and not _SHA256_RE.match(sha)):
            raise ValueError(f"backend.model_sha256 must be 64 hex chars, got {sha!r}")

    nms = backend.get("nms_threshold", NATIVE_NMS_THRESHOLD)
    if isinstance(nms, bool) or not isinstance(nms, (int, float)) or not math.isfinite(float(nms)) or float(nms) != NATIVE_NMS_THRESHOLD:
        raise ValueError(f"backend.nms_threshold must be {NATIVE_NMS_THRESHOLD}, got {nms!r}")

    streams = cfg.get("streams")
    if not isinstance(streams, list) or not streams:
        raise ValueError("streams must be a non-empty list")
    for idx, st in enumerate(streams):
        if not isinstance(st, dict):
            raise ValueError(f"streams[{idx}] must be an object")
        opts = st.get("options") or {}
        if not isinstance(opts, dict):
            raise ValueError(f"streams[{idx}].options must be an object")
        if "transport" in opts:
            raise ValueError(f"streams[{idx}].options.transport is forbidden; use streams[{idx}].transport")
        analyzers = opts.get("analyzers") or []
        if not isinstance(analyzers, list):
            raise ValueError(f"streams[{idx}].options.analyzers must be a list")
        debounce_mc: float | None = None
        for a_idx, an in enumerate(analyzers):
            if not isinstance(an, dict):
                raise ValueError(f"streams[{idx}].options.analyzers[{a_idx}] must be an object")
            if an.get("name") == "temporal_debounce":
                debounce_mc = validate_temporal_debounce_config(an.get("config"))["min_confidence"]
        if debounce_mc is not None:
            expected_cutoff = native_strict_cutoff_f32(debounce_mc)
            st_thr = st.get("score_threshold")
            if st_thr is None or isinstance(st_thr, bool) or not isinstance(st_thr, (int, float)):
                raise ValueError(f"streams[{idx}].score_threshold required with temporal_debounce")
            if not math.isfinite(float(st_thr)) or abs(float(st_thr) - expected_cutoff) > 1e-12:
                raise ValueError(f"streams[{idx}].score_threshold={st_thr!r} != {expected_cutoff!r}")

    if use_vb_loader:
        from vision_base.config import load as vb_load  # Never silently skip when requested!

        fd, tmp_path = tempfile.mkstemp(prefix="vb-validate-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(cfg, f)
            vb_load(tmp_path)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def eval_legacy_three_columns(score: float, conf_threshold: float = 0.35) -> dict[str, bool]:
    """Compare legacy yolo_decode / smoother / publisher behavior for a single score."""
    s_f64, s_f32 = float(score), to_f32(float(score))
    cutoff, min_conf_f32 = native_strict_cutoff_f32(conf_threshold), to_f32(conf_threshold)
    yolo_accepts = bool(s_f32 >= min_conf_f32)
    native_decode = bool(math.isfinite(s_f32) and (s_f32 > cutoff))
    return {
        "yolo_decode": yolo_accepts,
        "smoother_direct": bool(s_f64 >= conf_threshold),
        "smoother_chained": bool(yolo_accepts and (s_f32 >= conf_threshold)),
        "publisher_schema_valid": bool(math.isfinite(s_f64) and 0.0 <= s_f64 <= 1.0),
        "native_strict": bool(native_decode and math.isfinite(s_f32) and (s_f32 >= min_conf_f32)),
    }
