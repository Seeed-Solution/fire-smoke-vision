#!/usr/bin/env python3
"""Run fire-smoke-vision pipeline on video / image directory / RTSP stream."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from backends.sources import iter_frames
from fire_smoke_core import BatchPublisher, TemporalDebouncer, build_payload


def _make_detector(backend_name: str, cfg: dict):
    model_path = cfg["model_path"]
    input_size = int(cfg.get("input_size", 640))
    conf = float(cfg.get("conf_threshold", 0.35))
    nms = float(cfg.get("nms_threshold", 0.45))

    if backend_name == "onnx":
        from backends.onnx_yolo import OnnxYoloDetector

        return OnnxYoloDetector(model_path, input_size=input_size, conf_threshold=conf, nms_threshold=nms)
    if backend_name == "rknn":
        from backends.rknn_yolo import RknnYoloDetector

        return RknnYoloDetector(
            model_path,
            input_size=input_size,
            conf_threshold=conf,
            nms_threshold=nms,
            core_mask=cfg.get("npu_core_mask"),
        )
    if backend_name == "tensorrt":
        from backends.trt_yolo import TrtYoloDetector

        return TrtYoloDetector(model_path, input_size=input_size, conf_threshold=conf, nms_threshold=nms)
    raise ValueError(f"Unsupported backend: {backend_name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", required=True, help="Path to board config.yaml")
    ap.add_argument("--source", required=True, help="Video file, image dir, or RTSP URL")
    ap.add_argument("--backend", default=None, help="Override backend (onnx|rknn|tensorrt)")
    ap.add_argument("--model", default=None, help="Override model path")
    ap.add_argument("--out", default="out", help="Output directory for payloads.jsonl")
    ap.add_argument("--mqtt", default=None, help="Override MQTT broker host")
    args = ap.parse_args()

    with open(args.board, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.model:
        cfg["model_path"] = args.model
    backend_name = args.backend or cfg["backend"]

    detector = _make_detector(backend_name, cfg)
    deb_cfg = cfg.get("debouncer", {})
    debouncer = TemporalDebouncer(
        window_size=int(deb_cfg.get("window_size", 8)),
        min_hits=int(deb_cfg.get("min_hits", 5)),
        min_confidence=float(cfg.get("conf_threshold", 0.35)),
        cooldown_s=float(deb_cfg.get("cooldown_s", 5.0)),
    )
    mqtt_cfg = cfg.get("mqtt", {})
    mqtt_host = args.mqtt or os.environ.get("MQTT_HOST", "").strip() or None
    publisher = BatchPublisher(
        publish_hz=float(cfg.get("publish_hz", 1.0)),
        mqtt_host=mqtt_host,
        mqtt_port=int(mqtt_cfg.get("port", 1883)),
        topic_prefix=mqtt_cfg.get("topic_prefix", "vision/fire-smoke"),
        client_id=f"fire-smoke-{cfg['device_id']}",
    )

    os.makedirs(args.out, exist_ok=True)
    jsonl_path = os.path.join(args.out, "payloads.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as out_f:
        for frame_rgb, ts_s in iter_frames(args.source):
            h, w = frame_rgb.shape[:2]
            dets = detector.detect(frame_rgb)
            alarm = debouncer.update(dets, ts_s)
            payload = build_payload(
                device_id=cfg["device_id"],
                stream_id=cfg["stream_id"],
                frame_width=w,
                frame_height=h,
                detections=dets,
                alarm=alarm,
                timestamp_ms=int(ts_s * 1000),
            )
            if publisher.maybe_publish(payload, ts_s):
                out_f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    publisher.close()
    if hasattr(detector, "close"):
        detector.close()


if __name__ == "__main__":
    main()
