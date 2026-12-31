"""Unit tests for fire-smoke-vision contracts, debouncer, and YOLO decoder parity."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from backends.trt_yolo import read_plan
from backends.yolo_decode import decode_yolo_head
from contracts.validate_payload import check as check_contract
from fire_smoke_core import BatchPublisher, DetectionBox, TemporalDebouncer, build_payload


def test_debouncer_suppresses_transient_and_activates_on_window():
    deb = TemporalDebouncer(window_size=5, min_hits=3, min_confidence=0.4, cooldown_s=2.0)
    fire = [DetectionBox(1, "fire", 0.8, 10, 10, 50, 50)]

    assert deb.update(fire, 0.0).active is False
    assert deb.update([], 0.2).active is False
    assert deb.update(fire, 0.4).active is False
    # 3rd hit within 5 frames -> active
    st = deb.update(fire, 0.6)
    assert st.active is True
    assert st.fire_count == 1
    # Cooldown holds active for 2.0s after last window hit (t=1.5 still has 3/5 hits in window)
    assert deb.update([], 1.5).active is True
    assert deb.update([], 3.6).active is False


def test_payload_contract_and_rate_limit():
    deb = TemporalDebouncer(window_size=3, min_hits=1)
    dets = [
        DetectionBox(1, "fire", 0.9, 100, 100, 200, 200),
        DetectionBox(0, "smoke", 0.7, 300, 100, 400, 200),
    ]
    alarm = deb.update(dets, 1.0)
    payload = build_payload("orin-nx-01", "cam-01", 1280, 720, dets, alarm, timestamp_ms=1000)
    assert check_contract(payload) == []

    # Invalid slot order must fail contract
    bad = json.loads(json.dumps(payload))
    bad["detections"][0]["slot"] = 1
    assert check_contract(bad)

    pub = BatchPublisher(publish_hz=1.0)
    assert pub.maybe_publish(payload, 1.0) is True
    assert pub.maybe_publish(payload, 1.3) is False
    assert pub.maybe_publish(payload, 2.1) is True


def test_fixtures_valid():
    fixture = Path(__file__).parent / "fixtures" / "valid_alerts.jsonl"
    for line in fixture.read_text(encoding="utf-8").splitlines():
        if line.strip():
            assert check_contract(json.loads(line)) == []


def test_yolo_head_decode_and_transposed_parity():
    # Synthetic [1, 6, 4] and transposed [1, 4, 6] heads must produce identical boxes
    head = np.zeros((1, 6, 4), dtype=np.float32)
    head[0, :4, 0] = [320.0, 320.0, 100.0, 100.0]
    head[0, 4, 0] = 0.92  # smoke
    head[0, :4, 1] = [322.0, 322.0, 98.0, 98.0]
    head[0, 4, 1] = 0.70  # overlapping smoke -> suppressed by NMS
    head[0, :4, 2] = [100.0, 100.0, 40.0, 60.0]
    head[0, 5, 2] = 0.65  # fire

    classes = {0: "smoke", 1: "fire"}
    res_a = decode_yolo_head(head, classes, 640, 640, scale=1.0, pad=(0.0, 0.0))
    res_b = decode_yolo_head(head.transpose(0, 2, 1), classes, 640, 640, scale=1.0, pad=(0.0, 0.0))
    assert res_a == res_b
    assert [d.label for d in res_a] == ["smoke", "fire"]


def test_read_plan_strips_ultralytics_header(tmp_path):
    meta = json.dumps({"imgsz": [640, 640], "names": {"0": "smoke", "1": "fire"}}).encode("utf-8")
    raw_plan = b"TRTPLAN_MAGIC_BYTES"
    eng = tmp_path / "model.engine"
    eng.write_bytes(len(meta).to_bytes(4, "little") + meta + raw_plan)

    plan, parsed = read_plan(str(eng))
    assert plan == raw_plan
    assert parsed["imgsz"] == [640, 640]
