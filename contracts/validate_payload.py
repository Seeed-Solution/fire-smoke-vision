#!/usr/bin/env python3
"""Dependency-free contract validator for fire_smoke.alert/1 payloads."""
from __future__ import annotations

import json
import sys

LABELS = {"fire", "smoke"}


def check(msg: dict) -> list[str]:
    errors: list[str] = []
    if msg.get("schema") != "fire_smoke.alert/1":
        errors.append(f"invalid schema={msg.get('schema')!r}")
    for key in ("device_id", "stream_id", "timestamp", "frame_width", "frame_height", "alarm", "detections"):
        if key not in msg:
            errors.append(f"missing {key}")
    if errors:
        return errors

    if not isinstance(msg["timestamp"], int) or msg["timestamp"] < 0:
        errors.append("timestamp must be non-negative integer epoch ms")
    alarm = msg["alarm"]
    for key in ("active", "fire_count", "smoke_count", "max_confidence", "consecutive_hits"):
        if key not in alarm:
            errors.append(f"alarm.{key} missing")

    dets = msg["detections"]
    if not isinstance(dets, list):
        return errors + ["detections must be a list"]

    fire_n = smoke_n = 0
    for i, d in enumerate(dets):
        if d.get("slot") != i:
            errors.append(f"detections[{i}].slot={d.get('slot')} must equal batch index {i}")
        label = d.get("label")
        if label not in LABELS:
            errors.append(f"detections[{i}].label={label!r} not in {sorted(LABELS)}")
        elif label == "fire":
            fire_n += 1
        else:
            smoke_n += 1
        for key in ("class_id", "confidence", "cx_pct", "cy_pct", "bbox"):
            if key not in d:
                errors.append(f"detections[{i}].{key} missing")
        for pct_key in ("cx_pct", "cy_pct"):
            val = d.get(pct_key)
            if isinstance(val, (int, float)) and not (0.0 <= float(val) <= 100.0):
                errors.append(f"detections[{i}].{pct_key}={val} out of [0, 100]")

    if alarm.get("fire_count") != fire_n or alarm.get("smoke_count") != smoke_n:
        errors.append(
            f"alarm counts (fire={alarm.get('fire_count')}, smoke={alarm.get('smoke_count')}) "
            f"do not match detections (fire={fire_n}, smoke={smoke_n})"
        )
    return errors


def main() -> int:
    stream = open(sys.argv[1], encoding="utf-8") if len(sys.argv) > 1 else sys.stdin
    total = bad = 0
    for line in stream:
        line = line.strip()
        if not line:
            continue
        total += 1
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            bad += 1
            print(f"[{total}] invalid JSON: {exc}")
            continue
        errs = check(msg)
        if errs:
            bad += 1
            for e in errs:
                print(f"[{total}] {e}")
    print(f"checked={total} invalid={bad}")
    return 1 if bad or total == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
