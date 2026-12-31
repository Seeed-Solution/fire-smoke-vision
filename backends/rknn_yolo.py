"""RKNN Lite backend for Rockchip RK3576 / RK3588 NPU.

Host `librknnrt.so` must be bind-mounted into the container (never baked in).
Model must be exported with static `640x640` input and simplified with `onnxsim`.
"""
from __future__ import annotations

import numpy as np

from fire_smoke_core.types import DetectionBox

from .rknn_common import init_rknn_runtime
from .yolo_decode import decode_yolo_head, letterbox_rgb

DEFAULT_CLASSES = {0: "smoke", 1: "fire"}


class RknnYoloDetector:
    """RKNN NPU YOLO detector implementing `detect(frame_rgb) -> list[DetectionBox]`."""

    def __init__(
        self,
        model_path: str,
        input_size: int = 640,
        conf_threshold: float = 0.35,
        nms_threshold: float = 0.45,
        class_names: dict[int, str] | None = None,
        core_mask: int | str | None = None,
    ) -> None:
        self.rknn = init_rknn_runtime(model_path, core_mask=core_mask)

        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.class_names = class_names or DEFAULT_CLASSES

    def detect(self, frame_rgb: np.ndarray) -> list[DetectionBox]:
        h, w = frame_rgb.shape[:2]
        canvas, scale, pad = letterbox_rgb(frame_rgb, self.input_size)
        # RKNN mean/std normalization is configured at conversion time (0, 255).
        outputs = self.rknn.inference(inputs=[canvas[None]], data_format="nhwc")
        return decode_yolo_head(
            outputs[0],
            self.class_names,
            frame_width=w,
            frame_height=h,
            scale=scale,
            pad=pad,
            conf_threshold=self.conf_threshold,
            nms_threshold=self.nms_threshold,
        )

    def close(self) -> None:
        self.rknn.release()
