# fire-smoke-vision

Cross-accelerator edge fire and smoke detection reference application for **Rockchip RK3576 / RK3588 (RKNN Lite)**, **NVIDIA Jetson Orin (TensorRT)**, and **CPU (ONNX Runtime)**.

> **Safety Notice**: This software is a computer-vision reference application and is **not** a certified fire-alarm or life-safety system. Always maintain certified physical smoke and heat detectors.

## Architecture

| Directory | Responsibility |
|---|---|
| `contracts/` | `alert.v1.schema.json` (`fire_smoke.alert/1`) + zero-dependency validator `validate_payload.py` |
| `fire_smoke_core/` | Temporal sliding-window debouncer, 1 Hz batch payload builder, and MQTT publisher (pure Python) |
| `backends/` | Single-threaded frame reader (`sources.py`) and YOLO backends (`onnx_yolo`, `rknn_yolo`, `trt_yolo`) |
| `ui/` | SenseCraft Web Showcase runner (`server.py` + `manifest.json`) with live overlay and RTSP configuration |
| `sensecraft_showcase/` | Lightweight SenseCraft Web Showcase UI server (`zh` / `en`) |
| `boards/` | Reference board configs and Docker Compose files (`rk3576`, `rk3588`, `orin-nx`) |
| `tools/` | Dataset preparation, training, static ONNX/RKNN export, and headless CLI runner |
| `tests/` | Contract, debouncer, decoder parity, MQTT publisher, and RTSP tests |

## Quick Start

### Local Tests (CPU / ONNX)

```bash
uv sync --extra onnx --extra mqtt
uv run pytest -q
python3 contracts/validate_payload.py tests/fixtures/valid_alerts.jsonl
```

### Run Web Showcase with RTSP & MQTT

```bash
RTSP_URL="rtsp://user:pass@192.0.2.50:554/media/video1" \
python3 ui/server.py \
  --board boards/rk3576/config.yaml \
  --mqtt 127.0.0.1 \
  --port 8082
```

- `RTSP_URL` overrides bundled sample clips on startup. Credentials in RTSP URLs are redacted in logs and HTTP API responses.
- You can also enter or clear an `rtsp://` / `rtsps://` URL in the Web UI (`http://<host>:8082/`); when `RTSP_URL` is unset, the saved URL is persisted to `RTSP_STATE_PATH` (default `data/rtsp_source.json`, mode `0600`).
- MQTT broker settings resolve in order: `--mqtt` CLI flag -> `MQTT_HOST` env var -> `mqtt.host` in `config.yaml`. Set `MQTT_HOST=none` to disable MQTT.
- On RK3576 / RK3588, `_resolve_model_path` auto-selects the matching `*.rk3576.rknn` or `*.rk3588.rknn` model based on `/proc/device-tree/compatible` (or `RK_SOC` env override).

## MQTT Alert Schema (`fire_smoke.alert/1`)

Published at `publish_hz` (default `1.0` Hz) to `<topic_prefix>/<device_id>/<stream_id>` (default `vision/fire-smoke/<device_id>/<stream_id>`). See [contracts/alert.v1.schema.json](contracts/alert.v1.schema.json) for the full JSON schema.

## Licensing & Third-Party Notices

- **Application source code**: Apache License 2.0 (see [LICENSE](LICENSE)).
- **Training scripts (`tools/train.py`, `tools/export_model.py`)**: Invoke `ultralytics` (AGPL-3.0) when training/exporting YOLO11n checkpoints. Runtime inference containers (`Dockerfile.rk`, `Dockerfile.jetson`) do **not** include `ultralytics` or PyTorch. If you distribute commercial products using YOLO11n weights trained via Ultralytics, ensure AGPL-3.0 compliance, obtain an Ultralytics commercial license, or train an Apache-2.0 detector (e.g., YOLOX / RT-DETR / D-FINE) that outputs the same detection head or ONNX interface.
- **Dataset (`D-Fire`)**: Originally published by `gaia-solutions-on-demand/DFireDataset` under `CC0-1.0` (with upstream third-party image disclaimer).
