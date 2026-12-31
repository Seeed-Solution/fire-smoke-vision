#!/usr/bin/env python3
"""Export static 640x640 ONNX (standard or 6-tensor pre-sigmoid CHW DFL) and RKNN models."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile
from typing import Sequence


def export_static_onnx(pt_path: str, imgsz: int = 640) -> str:
    from ultralytics import YOLO

    return str(YOLO(pt_path).export(format="onnx", imgsz=imgsz, opset=17, simplify=True, dynamic=False))


def export_dfl6_onnx(pt_path: str, out_onnx: str | None = None, imgsz: int = 640) -> str:
    """Export 6-tensor pre-sigmoid CHW DFL ONNX: (box0, score0, box1, score1, box2, score2)."""
    import onnx
    import torch
    from ultralytics import YOLO

    det_model = YOLO(pt_path).model.eval().cpu()
    head = det_model.model[-1]
    if not (hasattr(head, "cv2") and hasattr(head, "cv3") and len(head.cv2) == 3 and len(head.cv3) == 3):
        raise RuntimeError("Expected 3-scale Ultralytics Detect head with cv2/cv3 branches")

    class _Dfl6Wrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
            layers = self.inner.model
            save_idx = set(getattr(self.inner, "save", []))
            y: list[torch.Tensor | None] = []
            for m in layers[:-1]:
                if m.f != -1:
                    x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
                x = m(x)
                y.append(x if m.i in save_idx else None)
            detect = layers[-1]
            inp = [x if j == -1 else y[j] for j in detect.f]
            feats = []
            for i in range(3):
                feats.extend((detect.cv2[i](inp[i]), detect.cv3[i](inp[i])))
            return tuple(feats)

    target = out_onnx or (os.path.splitext(pt_path)[0] + ".dfl6.onnx")
    torch.onnx.export(
        _Dfl6Wrapper(det_model).eval(),
        torch.zeros(1, 3, imgsz, imgsz, dtype=torch.float32),
        target,
        opset_version=17,
        input_names=["images"],
        output_names=["box0", "score0", "box1", "score1", "box2", "score2"],
        do_constant_folding=True,
    )
    onnx.checker.check_model(onnx.load(target))
    return target


def find_score_conv_hybrid_pairs(
    onnx_path: str, score_outputs: Sequence[str] = ("score0", "score1", "score2")
) -> list[list[str]]:
    """Return [[in_tensor, out_tensor], ...] for the 3 Conv nodes feeding score0..2 (rknn-toolkit2 custom_hybrid)."""
    import onnx

    model = onnx.load(onnx_path)
    producers = {out: node for node in model.graph.node for out in node.output}
    graph_outputs = [o.name for o in model.graph.output]
    targets = [name for name in score_outputs if name in graph_outputs]
    if len(targets) != 3:
        raise ValueError(f"Expected 3 score outputs {list(score_outputs)}, found {graph_outputs}")
    pairs: list[list[str]] = []
    for out_name in targets:
        cur, visited, found = out_name, set(), None
        while cur and cur not in visited:
            visited.add(cur)
            node = producers.get(cur)
            if node is None:
                break
            if node.op_type == "Conv":
                if not node.input:
                    raise ValueError(f"Conv producer for {out_name!r} has no input tensor")
                found = [str(node.input[0]), str(node.output[0])]
                break
            cur = node.input[0] if node.input else ""
        if found is None:
            raise ValueError(f"No Conv producer found for score output {out_name!r}")
        pairs.append(found)
    return pairs


def find_score_conv_output_names(
    onnx_path: str, score_outputs: Sequence[str] = ("score0", "score1", "score2")
) -> list[str]:
    """Return the 3 ONNX Conv output tensor names feeding score0..2 for hybrid FP16."""
    return [pair[1] for pair in find_score_conv_hybrid_pairs(onnx_path, score_outputs)]


def build_hybrid_quantize_config(
    onnx_path: str, score_outputs: Sequence[str] = ("score0", "score1", "score2")
) -> dict[str, str]:
    """Map ONLY the 3 score Conv outputs to float16."""
    return {name: "float16" for name in find_score_conv_output_names(onnx_path, score_outputs)}


def _validate_calib_list(calib_list: str | None, quantize: str) -> str:
    if not calib_list:
        raise ValueError(f"--calib-list is required when --quantize={quantize}")
    p = Path(calib_list)
    if not p.is_file():
        raise FileNotFoundError(f"Calibration list not found: {calib_list}")
    if not [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]:
        raise ValueError(f"Calibration list is empty: {calib_list}")
    return str(p)


def convert_rknn(
    onnx_path: str,
    platform: str,
    out_rknn: str,
    *,
    quantize: str = "fp16",
    calib_list: str | None = None,
    quant_algo: str = "normal",
) -> None:
    from rknn.api import RKNN

    if quantize not in {"fp16", "int8", "hybrid_score_fp16"}:
        raise ValueError(f"Unsupported quantize mode: {quantize}")
    if quant_algo not in {"normal", "mmse"}:
        raise ValueError(f"Unsupported quant_algo: {quant_algo}")
    do_quant = quantize in {"int8", "hybrid_score_fp16"}
    onnx_abs = str(Path(onnx_path).resolve())
    out_abs = str(Path(out_rknn).resolve())
    dataset = str(Path(_validate_calib_list(calib_list, quantize)).resolve()) if do_quant else None

    rknn = RKNN()
    try:
        cfg_kwargs: dict[str, object] = {
            "mean_values": [[0, 0, 0]],
            "std_values": [[255, 255, 255]],
            "target_platform": platform,
            "optimization_level": 3,
        }
        if do_quant:
            cfg_kwargs.update({
                "quantized_dtype": "w8a8",
                "quantized_algorithm": quant_algo,
                "quantized_method": "channel",
            })
        if rknn.config(**cfg_kwargs) != 0:
            raise RuntimeError("rknn.config failed")
        if rknn.load_onnx(model=onnx_abs) != 0:
            raise RuntimeError("load_onnx failed")
        if quantize == "hybrid_score_fp16":
            custom_hybrid = find_score_conv_hybrid_pairs(onnx_abs)
            stem = Path(onnx_abs).stem
            orig_cwd = os.getcwd()
            with tempfile.TemporaryDirectory(prefix="rknn-hybrid-") as tmp_dir:
                os.chdir(tmp_dir)
                try:
                    if rknn.hybrid_quantization_step1(
                        dataset=dataset,
                        proposal=False,
                        custom_hybrid=custom_hybrid,
                    ) != 0:
                        raise RuntimeError("hybrid_quantization_step1 failed")
                    cfg_file = Path(tmp_dir) / f"{stem}.quantization.cfg"
                    if not cfg_file.is_file():
                        raise RuntimeError(f"hybrid_quantization_step1 did not generate {cfg_file}")
                    if rknn.hybrid_quantization_step2(
                        model_input=str(Path(tmp_dir) / f"{stem}.model"),
                        data_input=str(Path(tmp_dir) / f"{stem}.data"),
                        model_quantization_cfg=str(cfg_file),
                    ) != 0:
                        raise RuntimeError("hybrid_quantization_step2 failed")
                finally:
                    os.chdir(orig_cwd)
        elif do_quant:
            if rknn.build(do_quantization=True, dataset=dataset) != 0:
                raise RuntimeError("rknn.build failed")
        else:
            if rknn.build(do_quantization=False) != 0:
                raise RuntimeError("rknn.build failed")
        Path(out_abs).parent.mkdir(parents=True, exist_ok=True)
        if rknn.export_rknn(out_abs) != 0:
            raise RuntimeError("export_rknn failed")
    finally:
        rknn.release()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="PyTorch .pt weights or .onnx path")
    ap.add_argument("--platform", choices=["onnx", "rk3576", "rk3588"], default="onnx")
    ap.add_argument("--out", default=None, help="Output .rknn or .onnx path")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--dfl6", action="store_true", help="Export 6-tensor pre-sigmoid CHW DFL ONNX")
    ap.add_argument("--quantize", choices=["fp16", "int8", "hybrid_score_fp16"], default="fp16")
    ap.add_argument("--calib-list", default=None)
    ap.add_argument("--quant-algo", choices=["normal", "mmse"], default="normal")
    args = ap.parse_args()

    onnx_path = args.weights
    if args.weights.endswith(".pt"):
        if args.dfl6 or args.quantize == "hybrid_score_fp16":
            onnx_path = export_dfl6_onnx(args.weights, out_onnx=(args.out if args.platform == "onnx" else None), imgsz=args.imgsz)
        else:
            onnx_path = export_static_onnx(args.weights, imgsz=args.imgsz)
    if args.platform in {"rk3576", "rk3588"}:
        out_rknn = args.out or os.path.splitext(onnx_path)[0] + f".{args.platform}.{args.quantize}.rknn"
        convert_rknn(onnx_path, args.platform, out_rknn, quantize=args.quantize, calib_list=args.calib_list, quant_algo=args.quant_algo)
        print(f"Exported RKNN ({args.quantize}): {out_rknn}")
    else:
        print(f"Exported static ONNX: {onnx_path}")


if __name__ == "__main__":
    main()
