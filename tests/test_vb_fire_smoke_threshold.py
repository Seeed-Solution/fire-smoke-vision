"""Zero-skip tests for threshold parity, B02 decoder, M07/M08 config validation, M09 release gate, and H.264 samples."""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import subprocess
import sys

import jsonschema
import numpy as np
import onnx
from onnx import TensorProto, helper
import pytest
import yaml

from backends.yolo_decode import decode_yolo_head
from fire_smoke_app.config_render import BACKEND_MAP, render_vb_config
from fire_smoke_app.threshold import (
    eval_legacy_three_columns,
    extract_stream_analyzers,
    is_valid_score_f32,
    native_strict_cutoff_f32,
    nextafter_f32_down,
    to_f32,
    validate_board_config,
    validate_temporal_debounce_config,
    validate_vb_config_object,
)
from fire_smoke_core.publisher import build_payload
from fire_smoke_core.smoother import TemporalDebouncer
from fire_smoke_core.types import DetectionBox
from tests._vb_env import ensure_vision_base
from tools.eval_fire_smoke_parity import (
    ParityBox,
    assert_raw_tensors_finite,
    evaluate_parity_20,
    main as eval_cli_main,
    match_detections_greedy,
)
from tools.export_model import (
    build_hybrid_quantize_config,
    convert_rknn,
    find_score_conv_hybrid_pairs,
    find_score_conv_output_names,
)

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((ROOT / "contracts" / "alert.v1.schema.json").read_text(encoding="utf-8"))


def _nextafter_f32_up(v: float) -> float:
    (bits,) = struct.unpack("<I", struct.pack("<f", to_f32(v)))
    return struct.unpack("<f", struct.pack("<I", bits + 1))[0]


def _single_yolo_out(score: float) -> np.ndarray:
    arr = np.zeros((1, 6, 1), dtype=np.float32)
    arr[0, :4, 0] = (320.0, 320.0, 100.0, 100.0)
    arr[0, 4, 0], arr[0, 5, 0] = np.float32(score), np.float32(-1.0)
    return arr


def _make_vb_cfg(conf: float = 0.35, nms: float = 0.45, extra_opts: dict | None = None, decoder: dict | None = None) -> dict:
    opts = {
        "analyzers": [
            {
                "name": "temporal_debounce",
                "config": {"window_size": 8, "min_hits": 5, "min_confidence": to_f32(conf), "cooldown_s": 5.0},
            }
        ]
    }
    if extra_opts:
        opts.update(extra_opts)
    return {
        "schema": "vb.config/1",
        "device_id": "rk3588-fire-smoke",
        "backend": {
            "name": "rknn",
            "model_path": "/app/models/fire_smoke.rknn",
            "input_size": [640, 640],
            "score_threshold": native_strict_cutoff_f32(conf),
            "nms_threshold": nms,
            "decoder": decoder if decoder is not None else {"type": "yolov8_dfl", "num_classes": 2, "reg_max": 16, "strides": [8, 16, 32]},
            "input": {"color_order": "rgb", "divide": 255.0},
        },
        "runtime": {"restart_backoff_s": 300.0},
        "analyzers": {"plugins": []},
        "mqtt": {
            "host": "127.0.0.1",
            "port": 1883,
            "topic_root": "vision/fire-smoke/vb/rk3588-fire-smoke",
            "publish_topic_root": "vision/fire-smoke",
            "control_enabled": False,
        },
        "health": {"host": "127.0.0.1", "port": 8099},
        "streams_file": "",
        "streams": [
            {
                "stream_id": "cam-01",
                "url": "file:///app/samples/fire_smoke_alert.mp4",
                "transport": "tcp",
                "score_threshold": native_strict_cutoff_f32(conf),
                "options": opts,
            }
        ],
        "app": {"module": "fire_smoke_app.app:FireSmokeApp", "options": {"publish_hz": 1.0}},
    }


@pytest.mark.parametrize("conf_thr", [0.25, 0.35, 0.60])
def test_three_column_legacy_vs_native_threshold_parity(conf_thr: float) -> None:
    thr_f32 = to_f32(conf_thr)
    below, above = nextafter_f32_down(thr_f32), _nextafter_f32_up(thr_f32)
    subnormal = struct.unpack("<f", struct.pack("<I", 1))[0]
    assert native_strict_cutoff_f32(conf_thr) == below
    assert native_strict_cutoff_f32(0.0) == 0.0 and native_strict_cutoff_f32(-0.0) == 0.0 and native_strict_cutoff_f32(subnormal) == 0.0

    vectors = [
        ("below_1ulp", below, False), ("exact_thr", thr_f32, True), ("above_1ulp", above, True),
        ("half", 0.5, 0.5 >= thr_f32), ("zero", 0.0, False), ("neg_zero", -0.0, False),
        ("subnormal", subnormal, False), ("pos_inf", float("inf"), False),
        ("neg_inf", float("-inf"), False), ("nan", float("nan"), False),
    ]
    for name, score, expected_native in vectors:
        cols = eval_legacy_three_columns(score, conf_thr)
        assert cols["native_strict"] is expected_native, f"{name}@{conf_thr}"
        assert is_valid_score_f32(score, conf_thr) is expected_native
        decoded = decode_yolo_head(_single_yolo_out(score), {0: "smoke", 1: "fire"}, 640, 640, 1.0, (0.0, 0.0), conf_thr)
        assert (len(decoded) == 1) is cols["yolo_decode"]
        direct_box = DetectionBox(0, "smoke", score, 10.0, 10.0, 50.0, 50.0)
        alarm_direct = TemporalDebouncer(1, 1, conf_thr).update([direct_box], 1.0)
        alarm_chain = TemporalDebouncer(1, 1, conf_thr).update(decoded, 1.0)
        assert alarm_direct.active is cols["smoother_direct"]
        assert alarm_chain.active is cols["smoother_chained"]
        payload = build_payload("dev", "cam-01", 640, 640, [direct_box], alarm_direct, 1000)
        if cols["publisher_schema_valid"]:
            jsonschema.validate(payload, SCHEMA)
        elif math.isfinite(score):
            with pytest.raises(jsonschema.ValidationError):
                jsonschema.validate(payload, SCHEMA)
        else:
            with pytest.raises(ValueError):
                json.dumps(payload, allow_nan=False)

    assert eval_legacy_three_columns(float("inf"), conf_thr)["native_strict"] is False
    assert to_f32(subnormal) > native_strict_cutoff_f32(0.0) and not (to_f32(0.0) > native_strict_cutoff_f32(0.0))


def test_raw_tensor_finiteness_m9_scorer_and_release_gate_cli(tmp_path: Path) -> None:
    assert_raw_tensors_finite({"score0": np.zeros((1, 2, 80, 80), dtype=np.float32)})
    for bad_val in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError, match="non-finite"):
            assert_raw_tensors_finite({"score0": np.array([0.1, bad_val], dtype=np.float32)})

    matched, fn_i, fp_i = match_detections_greedy(
        [ParityBox("fire", 0.80, 0, 0, 100, 100)],
        [ParityBox("fire", 0.70, 0, 0, 100, 100), ParityBox("fire", 0.79, 0, 0, 100, 100)],
    )
    assert len(matched) == 1 and matched[0].cand_idx == 1 and fn_i == [] and fp_i == [0]

    # Single-class zero TP & duplicate box dedup fail
    rep_zero = evaluate_parity_20({"i0": [ParityBox("fire", 0.8, 10, 10, 110, 110)]}, {"i0": [ParityBox("fire", 0.8, 10, 10, 110, 110)]})
    assert rep_zero["passed"] is False and any("smoke" in f for f in rep_zero["failures"])
    rep_dup = evaluate_parity_20(
        {"i0": [ParityBox("fire", 0.8, 10, 10, 110, 110)], "i1": [ParityBox("smoke", 0.75, 20, 20, 120, 120)]},
        {"i0": [ParityBox("fire", 0.8, 10, 10, 110, 110), ParityBox("fire", 0.79, 10, 10, 110, 110)], "i1": [ParityBox("smoke", 0.75, 20, 20, 120, 120)]},
    )
    assert rep_dup["tp"] == 2 and rep_dup["fp"] == 1 and rep_dup["passed"] is False

    # M09 release gate CLI: enforces frozen 20-image manifest, fixed output contract (rk_dfl6 / single_head), non-empty numeric finite tensors, and baseline range
    ids_20 = [f"img{i:02d}" for i in range(20)]
    refs_20 = {k: [{"label": "fire" if i % 2 == 0 else "smoke", "score": 0.80, "x1": 10, "y1": 10, "x2": 110, "y2": 110}] for i, k in enumerate(ids_20)}
    cands_20 = {k: [{"label": "fire" if i % 2 == 0 else "smoke", "score": 0.79, "x1": 11, "y1": 10, "x2": 110, "y2": 110}] for i, k in enumerate(ids_20)}
    rk6_heads = ("box0", "score0", "box1", "score1", "box2", "score2")
    tensors_rk6 = {k: {h: [0.1, 0.2] for h in rk6_heads} for k in ids_20}
    tensors_single = {k: {"output0": [0.1, 0.2]} for k in ids_20}

    f_ref, f_cand, f_list, f_tens = tmp_path / "ref.json", tmp_path / "cand.json", tmp_path / "ids.json", tmp_path / "tens_rk6.json"
    f_single = tmp_path / "tens_single.json"
    f_ref.write_text(json.dumps(refs_20))
    f_cand.write_text(json.dumps(cands_20))
    f_list.write_text(json.dumps(ids_20))
    f_tens.write_text(json.dumps(tensors_rk6))
    f_single.write_text(json.dumps(tensors_single))

    assert eval_cli_main(["--mode", "parity20", "--ref", str(f_ref), "--cand", str(f_cand)]) != 0
    # Complete rk_dfl6 (default) and complete single_head both pass
    assert eval_cli_main(["--mode", "parity20", "--ref", str(f_ref), "--cand", str(f_cand), "--image-list", str(f_list), "--raw-tensors", str(f_tens)]) == 0
    assert eval_cli_main(["--mode", "parity20", "--output-contract", "single_head", "--ref", str(f_ref), "--cand", str(f_cand), "--image-list", str(f_list), "--raw-tensors", str(f_single)]) == 0

    # M09: 1 of 20 images missing 1 required head (box2) -> fail
    t_miss_box2 = {k: dict(v) for k, v in tensors_rk6.items()}
    t_miss_box2["img19"].pop("box2")
    f_miss_box2 = tmp_path / "t_miss_box2.json"
    f_miss_box2.write_text(json.dumps(t_miss_box2))
    assert eval_cli_main(["--mode", "parity20", "--ref", str(f_ref), "--cand", str(f_cand), "--image-list", str(f_list), "--raw-tensors", str(f_miss_box2)]) != 0

    # M09: Arbitrary key {"arbitrary": [1]} fails BOTH rk_dfl6 and single_head contracts!
    f_arb = tmp_path / "t_arb.json"
    f_arb.write_text(json.dumps({k: {"arbitrary": [1]} for k in ids_20}))
    assert eval_cli_main(["--mode", "parity20", "--ref", str(f_ref), "--cand", str(f_cand), "--image-list", str(f_list), "--raw-tensors", str(f_arb)]) != 0
    assert eval_cli_main(["--mode", "parity20", "--output-contract", "single_head", "--ref", str(f_ref), "--cand", str(f_cand), "--image-list", str(f_list), "--raw-tensors", str(f_arb)]) != 0

    # Fewer than 20 images -> fail
    f_short = tmp_path / "short.json"
    f_short.write_text(json.dumps(["img00"]))
    assert eval_cli_main(["--mode", "parity20", "--ref", str(f_ref), "--cand", str(f_cand), "--image-list", str(f_short), "--raw-tensors", str(f_tens)]) != 0
    # Missing 1 raw tensor image entry -> fail
    f_t19 = tmp_path / "t19.json"
    f_t19.write_text(json.dumps({k: v for k, v in tensors_rk6.items() if k != "img19"}))
    assert eval_cli_main(["--mode", "parity20", "--ref", str(f_ref), "--cand", str(f_cand), "--image-list", str(f_list), "--raw-tensors", str(f_t19)]) != 0
    # Mismatched candidate image set -> fail
    f_c19 = tmp_path / "c19.json"
    f_c19.write_text(json.dumps({k: v for k, v in cands_20.items() if k != "img19"}))
    assert eval_cli_main(["--mode", "parity20", "--ref", str(f_ref), "--cand", str(f_c19), "--image-list", str(f_list), "--raw-tensors", str(f_tens)]) != 0
    # M09: Per-image empty array and non-numeric arrays (even with valid contract keys) MUST fail!
    f_empty_t = tmp_path / "t_empty.json"
    f_empty_t.write_text(json.dumps({k: {h: ([] if h == "box0" else [0.1]) for h in rk6_heads} for k in ids_20}))
    assert eval_cli_main(["--mode", "parity20", "--ref", str(f_ref), "--cand", str(f_cand), "--image-list", str(f_list), "--raw-tensors", str(f_empty_t)]) != 0
    f_bad_dtype = tmp_path / "t_bool.json"
    f_bad_dtype.write_text(json.dumps({k: {"output0": [True, False]} for k in ids_20}))
    assert eval_cli_main(["--mode", "parity20", "--output-contract", "single_head", "--ref", str(f_ref), "--cand", str(f_cand), "--image-list", str(f_list), "--raw-tensors", str(f_bad_dtype)]) != 0

    # dfire-ap50 without mandatory --baseline-ap50 OR out-of-range baseline/drop -> fail
    assert eval_cli_main(["--mode", "dfire-ap50", "--ref", str(f_ref), "--cand", str(f_cand)]) != 0
    for bad_args in (
        ["--baseline-ap50", "0.0"], ["--baseline-ap50", "1.2"], ["--baseline-ap50", "-0.1"],
        ["--baseline-ap50", "0.8", "--max-ap50-drop-pct", "100.0"], ["--baseline-ap50", "0.8", "--max-ap50-drop-pct", "-1.0"],
    ):
        assert eval_cli_main(["--mode", "dfire-ap50", "--ref", str(f_ref), "--cand", str(f_cand), *bad_args]) != 0


def test_b02_three_boards_decoder_m07_m08_validation_and_real_vb_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ensure_vision_base()
    from vision_base.config import ConfigError, load as vb_load, runtime_config
    from vision_base.types import StreamSpec

    # B02 + M08: All 3 real boards/*/config.yaml render explicit 2-class YOLO11 decoder -> real load() -> runtime_config()
    sha = "a" * 64
    for board_name, expected_backend, expected_dec in (
        ("rk3576", "rknn", {"type": "yolov8_dfl", "num_classes": 2, "reg_max": 16, "strides": [8, 16, 32]}),
        ("rk3588", "rknn", {"type": "yolov8_dfl", "num_classes": 2, "reg_max": 16, "strides": [8, 16, 32]}),
        ("orin-nx", "trt", {"type": "yolov8", "num_classes": 2}),
    ):
        board_cfg = yaml.safe_load((ROOT / "boards" / board_name / "config.yaml").read_text(encoding="utf-8"))
        rendered = render_vb_config(
            board_cfg,
            src={"kind": "sample", "key": "fire_smoke_alert", "url": "file:///app/samples/fire_smoke_alert.mp4", "codec": ""},
            instance_id="iid-b02",
            source_epoch=1,
            device_id=board_cfg["device_id"],
            stream_id=board_cfg["stream_id"],
            vb_backend=BACKEND_MAP[board_cfg["backend"]],
            model_path=board_cfg["model_path"],
            model_sha256=sha,
            use_vb_loader=True,
        )
        cfg_file = tmp_path / f"{board_name}.json"
        cfg_file.write_text(json.dumps(rendered), encoding="utf-8")
        loaded = vb_load(str(cfg_file))
        rt_cfg = runtime_config(loaded, 0)
        assert rt_cfg["backend"]["name"] == expected_backend
        assert rt_cfg["backend"]["decoder"] == expected_dec
        assert rt_cfg["backend"]["input"] == {"color_order": "rgb", "divide": 255.0}
        assert rt_cfg["backend"]["model_sha256"] == sha
        assert loaded.analyzers == {"plugins": []}

        # M08: Rogue key, explicit null, AND debouncer.min_confidence (null/false/"bad"/0.5) MUST be rejected on all 3 boards!
        bad_rogue = {**board_cfg, "debouncer": {**board_cfg["debouncer"], "rogue": 1}}
        with pytest.raises(ValueError, match="disallowed|unknown"):
            validate_board_config(bad_rogue)
        bad_null = {**board_cfg, "debouncer": {**board_cfg["debouncer"], "min_hits": None}}
        with pytest.raises(ValueError, match="null"):
            validate_board_config(bad_null)
        for bad_mc in (None, False, "bad", 0.5):
            bad_mc_cfg = {**board_cfg, "debouncer": {**board_cfg["debouncer"], "min_confidence": bad_mc}}
            with pytest.raises(ValueError, match="min_confidence"):
                validate_board_config(bad_mc_cfg)
            with pytest.raises(ValueError, match="min_confidence"):
                render_vb_config(
                    bad_mc_cfg,
                    src={"kind": "sample", "key": "fire_smoke_alert", "url": "file:///app/samples/fire_smoke_alert.mp4", "codec": ""},
                    instance_id="iid-bad", source_epoch=1, device_id=board_cfg["device_id"],
                    stream_id=board_cfg["stream_id"], vb_backend=BACKEND_MAP[board_cfg["backend"]],
                    model_path=board_cfg["model_path"], use_vb_loader=False,
                )

    # Known-tensor decode contract: 2-class yolov8 single head decodes class 0 (smoke) & 1 (fire) cleanly (not YOLOX 5+nc!)
    head_2cls = np.zeros((1, 6, 2), dtype=np.float32)
    head_2cls[0, :, 0] = [200.0, 200.0, 80.0, 80.0, 0.90, 0.05]  # smoke
    head_2cls[0, :, 1] = [400.0, 300.0, 60.0, 60.0, 0.05, 0.80]  # fire
    dets = decode_yolo_head(head_2cls, {0: "smoke", 1: "fire"}, 640, 640, 1.0, (0.0, 0.0), 0.35)
    assert [(d.label, round(d.confidence, 2)) for d in dets] == [("smoke", 0.90), ("fire", 0.80)]

    # Negative: top-level plugins, missing decoder, yolox decoder, bad debounce configs, nms!=0.45, options.transport
    valid = _make_vb_cfg(0.35)
    bad_top = {k: v for k, v in valid.items() if k != "analyzers"}
    bad_top["plugins"] = []
    bf = tmp_path / "vb_bad_top.json"
    bf.write_text(json.dumps(bad_top), encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown top-level key"):
        vb_load(str(bf))
    with pytest.raises(ValueError, match="decoder"):
        validate_vb_config_object(_make_vb_cfg(decoder={"type": "yolox", "num_classes": 2}), use_vb_loader=False)

    for bad_deb in (
        {"conf_threshold": 0.35}, {"classes": [0, 1]}, {"zones": []}, {"anchor": "center"},
        {"window_size": True, "min_hits": 1}, {"window_size": 8, "min_hits": False},
        {"window_size": 2.5, "min_hits": 1}, {"window_size": 2.0, "min_hits": 1},
        {"window_size": 8, "min_hits": 5.0}, {"window_size": 2}, {"window_size": None},
        {"window_size": 8, "min_hits": 5, "cooldown_s": -1.0},
        {"window_size": 8, "min_hits": 5, "cooldown_s": float("nan")},
        {"window_size": 8, "min_hits": 5, "min_confidence": 0.0},
    ):
        with pytest.raises(ValueError):
            validate_temporal_debounce_config(bad_deb)

    with pytest.raises(ValueError, match="nms_threshold"):
        validate_vb_config_object(_make_vb_cfg(nms=0.5), use_vb_loader=False)
    with pytest.raises(ValueError, match="options.transport"):
        validate_vb_config_object(_make_vb_cfg(extra_opts={"transport": "tcp"}), use_vb_loader=False)

    # M08: use_vb_loader=True MUST raise ImportError if vision_base.config is absent (never silently skip!)
    monkeypatch.setitem(sys.modules, "vision_base.config", None)
    with pytest.raises(ImportError):
        validate_vb_config_object(valid, use_vb_loader=True)

    st0 = valid["streams"][0]
    spec = StreamSpec(st0["stream_id"], st0["url"], transport=st0["transport"], score_threshold=st0["score_threshold"], options=st0["options"])
    assert extract_stream_analyzers(spec) == [
        {"name": "temporal_debounce", "config": {"window_size": 8, "min_hits": 5, "min_confidence": to_f32(0.35), "cooldown_s": 5.0}}
    ]


def test_export_model_hybrid_score_conv_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])
    nodes, inits, outputs = [], [], []
    for i, stride in enumerate((8, 16, 32)):
        hw = 64 // stride
        inits.append(helper.make_tensor(f"wb{i}", TensorProto.FLOAT, [64, 3, 1, 1], [0.0] * 192))
        inits.append(helper.make_tensor(f"ws{i}", TensorProto.FLOAT, [2, 3, 1, 1], [0.0] * 6))
        nodes.append(helper.make_node("Conv", ["images", f"wb{i}"], [f"box{i}"], strides=[stride, stride]))
        nodes.append(helper.make_node("Conv", ["images", f"ws{i}"], [f"score{i}"], strides=[stride, stride]))
        outputs.append(helper.make_tensor_value_info(f"box{i}", TensorProto.FLOAT, [1, 64, hw, hw]))
        outputs.append(helper.make_tensor_value_info(f"score{i}", TensorProto.FLOAT, [1, 2, hw, hw]))
    model = helper.make_model(helper.make_graph(nodes, "dfl6", [inp], outputs, initializer=inits), opset_imports=[helper.make_opsetid("", 17)])
    p = tmp_path / "dfl6.onnx"
    onnx.save(model, str(p))
    expected_pairs = [["images", "score0"], ["images", "score1"], ["images", "score2"]]
    assert find_score_conv_hybrid_pairs(str(p)) == expected_pairs
    assert find_score_conv_output_names(str(p)) == ["score0", "score1", "score2"]
    assert build_hybrid_quantize_config(str(p)) == {"score0": "float16", "score1": "float16", "score2": "float16"}

    # Verify convert_rknn matches exact rknn-toolkit2 2.3.2 RKNN.hybrid_quantization_step1/step2/build signatures
    import types
    calls: list[tuple[str, dict]] = []

    class _StrictRknn232:
        def config(self, mean_values=None, std_values=None, quantized_dtype="w8a8", quantized_algorithm="normal", quantized_method="channel", target_platform=None, optimization_level=3):
            calls.append(("config", {"target_platform": target_platform, "quantized_dtype": quantized_dtype, "quantized_algorithm": quantized_algorithm, "quantized_method": quantized_method}))
            return 0

        def load_onnx(self, model, inputs=None, input_size_list=None, input_initial_val=None, outputs=None):
            calls.append(("load_onnx", {"model": model}))
            return 0

        def hybrid_quantization_step1(self, dataset="dataset.txt", rknn_batch_size=None, proposal=False, proposal_dataset_size=1, custom_hybrid=None):
            calls.append(("step1", {"dataset": dataset, "proposal": proposal, "custom_hybrid": custom_hybrid}))
            stem = Path(p).stem
            Path(f"{stem}.model").write_text("m", encoding="utf-8")
            Path(f"{stem}.data").write_text("d", encoding="utf-8")
            Path(f"{stem}.quantization.cfg").write_text("custom_quantize_layers: {}\n", encoding="utf-8")
            return 0

        def hybrid_quantization_step2(self, model_input, data_input, model_quantization_cfg):
            assert Path(model_input).is_file() and Path(data_input).is_file() and Path(model_quantization_cfg).is_file()
            calls.append(("step2", {"model_input": model_input, "data_input": data_input, "cfg": model_quantization_cfg}))
            return 0

        def build(self, do_quantization=True, dataset=None, rknn_batch_size=None, auto_hybrid=False):
            calls.append(("build", {"do_quantization": do_quantization, "dataset": dataset}))
            return 0

        def export_rknn(self, export_path, **kwargs):
            Path(export_path).write_bytes(b"rknn")
            calls.append(("export", {"export_path": export_path}))
            return 0

        def release(self):
            calls.append(("release", {}))

    rknn_pkg = types.ModuleType("rknn")
    rknn_api = types.ModuleType("rknn.api")
    rknn_api.RKNN = _StrictRknn232  # type: ignore[attr-defined]
    rknn_pkg.api = rknn_api  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rknn", rknn_pkg)
    monkeypatch.setitem(sys.modules, "rknn.api", rknn_api)

    # Verify _StrictRknn232 matches exact rknn-toolkit2 2.3.2 signature (no custom_quantize_layers kwarg)
    import inspect
    s1_params = list(inspect.signature(_StrictRknn232.hybrid_quantization_step1).parameters.keys())
    assert s1_params == ["self", "dataset", "rknn_batch_size", "proposal", "proposal_dataset_size", "custom_hybrid"]
    with pytest.raises(TypeError):
        _StrictRknn232().hybrid_quantization_step1(dataset="d.txt", custom_quantize_layers={})  # type: ignore[call-arg]

    calib = tmp_path / "calib.txt"
    calib.write_text("img0.jpg\n", encoding="utf-8")
    out_hyb = tmp_path / "out_hyb.rknn"
    cwd_before = Path.cwd()
    convert_rknn(str(p), "rk3588", str(out_hyb), quantize="hybrid_score_fp16", calib_list=str(calib))
    assert Path.cwd() == cwd_before and out_hyb.is_file()
    step1 = dict(calls)["step1"]
    assert step1["custom_hybrid"] == expected_pairs and step1["proposal"] is False and step1["dataset"] == str(calib.resolve())
    assert "step2" in dict(calls) and "release" in dict(calls)

    # Route C fp16_dfl6 & Route B int8_dfl6 paths (including one-command CLI --dfl6 --quantize fp16)
    calls.clear()
    out_fp16 = tmp_path / "out_fp16.rknn"
    convert_rknn(str(p), "rk3576", str(out_fp16), quantize="fp16")
    assert out_fp16.is_file() and dict(calls)["build"] == {"do_quantization": False, "dataset": None}

    from tools import export_model as em_mod
    calls.clear()
    out_cli_fp16 = tmp_path / "out_cli_fp16.rknn"
    monkeypatch.setattr(em_mod, "export_dfl6_onnx", lambda pt, out_onnx=None, imgsz=640: str(p))
    monkeypatch.setattr(sys, "argv", ["export_model.py", "--weights", "best.pt", "--platform", "rk3576", "--dfl6", "--quantize", "fp16", "--out", str(out_cli_fp16)])
    em_mod.main()
    assert out_cli_fp16.is_file() and dict(calls)["build"] == {"do_quantization": False, "dataset": None}

    calls.clear()
    out_int8 = tmp_path / "out_int8.rknn"
    convert_rknn(str(p), "rk3588", str(out_int8), quantize="int8", calib_list=str(calib), quant_algo="mmse")
    assert out_int8.is_file() and dict(calls)["build"] == {"do_quantization": True, "dataset": str(calib.resolve())}
    assert dict(calls)["config"]["quantized_algorithm"] == "mmse"


@pytest.mark.parametrize("sample_name", ["fire_smoke_alert.mp4", "normal_scene.mp4"])
def test_h264_samples_faststart_and_every_idr_has_sps_pps_before_idr(sample_name: str) -> None:
    sample_path = ROOT / "samples" / sample_name
    data = sample_path.read_bytes()
    pos, boxes = 0, []
    while pos + 8 <= len(data):
        sz, bt = struct.unpack(">I4s", data[pos : pos + 8])
        sz = struct.unpack(">Q", data[pos + 8 : pos + 16])[0] if sz == 1 else (len(data) - pos if sz == 0 else sz)
        boxes.append(bt.decode("ascii", "replace"))
        pos += sz
    assert "moov" in boxes and "mdat" in boxes and boxes.index("moov") < boxes.index("mdat")

    st = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames,duration",
        "-of", "json", str(sample_path),
    ]))["streams"][0]
    assert (st["codec_name"], st["pix_fmt"], st["width"], st["height"], st["r_frame_rate"], st["nb_frames"]) == (
        "h264", "yuv420p", 1280, 720, "2/1", "32"
    )
    assert abs(float(st["duration"]) - 16.0) < 1e-3

    pkts = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_packets", "-show_data", "-of", "json", str(sample_path),
    ]))["packets"]
    assert len(pkts) == 32
    idr_count = 0
    for idx, pkt in enumerate(pkts):
        raw = bytearray()
        for line in pkt["data"].splitlines():
            if ":" in line:
                for tok in line.split(":", 1)[1][:41].strip().split():
                    raw.extend(bytes.fromhex(tok))
        i, nals = 0, []
        while i + 4 <= len(raw):
            sz = int.from_bytes(raw[i : i + 4], "big")
            i += 4
            assert sz > 0 and i + sz <= len(raw)
            nals.append(raw[i] & 0x1F)
            i += sz
        assert i == len(raw)
        if 5 in nals:
            idr_count += 1
            prefix = nals[: nals.index(5)]
            assert 7 in prefix and 8 in prefix, f"IDR pkt {idx} missing SPS/PPS before 5: {nals}"
    assert idr_count == 8
