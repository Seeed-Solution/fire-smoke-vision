#!/usr/bin/env python3
"""M9 parity gate (frozen 20-image 1-to-1 greedy matcher) and D-Fire val AP50 evaluator."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import statistics
from typing import Any, Mapping, Sequence

import numpy as np

FROZEN_PARITY_IMAGE_COUNT = 20
DFIRE_VAL_IMAGE_COUNT = 1722
OUTPUT_CONTRACTS: dict[str, tuple[str, ...]] = {
    "rk_dfl6": ("box0", "score0", "box1", "score1", "box2", "score2"),
    "single_head": ("output0",),
}


@dataclass(frozen=True)
class ParityBox:
    label: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class MatchPair:
    ref_idx: int
    cand_idx: int
    label: str
    iou: float
    score_diff: float


def assert_raw_tensors_finite(
    tensors: Mapping[str, Any],
    *,
    required_keys: Sequence[str] | None = None,
) -> None:
    """Require fixed contract keys (if specified) and non-empty numeric finite ndarrays (M09)."""
    if not isinstance(tensors, Mapping) or not tensors:
        raise ValueError("No raw tensors provided")
    if required_keys is not None:
        missing = [k for k in required_keys if k not in tensors]
        if missing:
            raise ValueError(f"missing required output tensor(s): {missing}")
    bad: list[str] = []
    for name, raw in tensors.items():
        a = np.asarray(raw)
        if a.size == 0:
            bad.append(f"{name}: empty tensor (size=0)")
        elif a.dtype == np.bool_ or not np.issubdtype(a.dtype, np.number):
            bad.append(f"{name}: non-numeric dtype {a.dtype}")
        elif not np.all(np.isfinite(a)):
            nf = int(a.size - np.count_nonzero(np.isfinite(a)))
            bad.append(f"{name}: {nf} non-finite")
    if bad:
        raise ValueError("Raw tensor finiteness gate failed: " + "; ".join(bad))


def iou_xyxy(a: ParityBox, b: ParityBox) -> float:
    inter = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1)) * max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    if inter <= 0.0:
        return 0.0
    denom = (
        max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
        + max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
        - inter
    )
    return inter / denom if denom > 0.0 else 0.0


def match_detections_greedy(
    refs: Sequence[ParityBox], cands: Sequence[ParityBox], iou_thresh: float = 0.5
) -> tuple[list[MatchPair], list[int], list[int]]:
    """1-to-1 greedy matcher ordered by (-IoU, |s_dev - s_onnx|, ref_idx, cand_idx)."""
    pairs = [
        (-iou, abs(c.score - r.score), r_idx, c_idx, r.label)
        for r_idx, r in enumerate(refs)
        for c_idx, c in enumerate(cands)
        if r.label == c.label and math.isfinite(r.score) and math.isfinite(c.score)
        for iou in (iou_xyxy(r, c),)
        if iou >= iou_thresh
    ]
    pairs.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    used_ref: set[int] = set()
    used_cand: set[int] = set()
    matched: list[MatchPair] = []
    for neg_iou, sdiff, r_idx, c_idx, label in pairs:
        if r_idx in used_ref or c_idx in used_cand:
            continue
        used_ref.add(r_idx)
        used_cand.add(c_idx)
        matched.append(MatchPair(r_idx, c_idx, label, -neg_iou, sdiff))
    return (
        matched,
        [i for i in range(len(refs)) if i not in used_ref],
        [i for i in range(len(cands)) if i not in used_cand],
    )


def _coerce_box(item: ParityBox | Mapping[str, Any]) -> ParityBox:
    if isinstance(item, ParityBox):
        return item
    if isinstance(item.get("bbox"), Mapping):
        b = item["bbox"]
        x1, y1 = float(b["x"]), float(b["y"])
        x2, y2 = x1 + float(b["w"]), y1 + float(b["h"])
    else:
        x1, y1, x2, y2 = float(item["x1"]), float(item["y1"]), float(item["x2"]), float(item["y2"])
    return ParityBox(str(item["label"]), float(item.get("score", item.get("confidence", 0.0))), x1, y1, x2, y2)


def evaluate_parity_20(
    refs_by_image: Mapping[str, Sequence[ParityBox | Mapping[str, Any]]],
    cands_by_image: Mapping[str, Sequence[ParityBox | Mapping[str, Any]]],
    *,
    iou_thresh: float = 0.5,
    max_mismatch_rate: float = 0.05,
    min_median_iou: float = 0.90,
    max_median_score_diff: float = 0.02,
    max_score_diff: float = 0.05,
    required_classes: Sequence[str] = ("fire", "smoke"),
    raw_tensors: Mapping[str, Any] | None = None,
    expected_image_ids: Sequence[str] | None = None,
    require_per_image_raw_tensors: bool = False,
    required_tensor_keys: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute parity metrics; pass expected_image_ids & require_per_image_raw_tensors for release gate."""
    failures: list[str] = []

    if expected_image_ids is not None:
        exp_set = set(expected_image_ids)
        if len(exp_set) != FROZEN_PARITY_IMAGE_COUNT or len(expected_image_ids) != FROZEN_PARITY_IMAGE_COUNT:
            failures.append(f"frozen image manifest must contain {FROZEN_PARITY_IMAGE_COUNT} unique IDs, got {len(exp_set)}")
        if set(refs_by_image.keys()) != exp_set:
            failures.append("reference image IDs do not match frozen manifest")
        if set(cands_by_image.keys()) != exp_set:
            failures.append("candidate image IDs do not match frozen manifest")
    elif set(refs_by_image.keys()) != set(cands_by_image.keys()):
        failures.append("reference and candidate image ID sets differ")

    if require_per_image_raw_tensors:
        if not isinstance(raw_tensors, Mapping) or not raw_tensors:
            failures.append("missing required per-image raw_tensors")
        else:
            target_ids = set(expected_image_ids) if expected_image_ids is not None else set(refs_by_image.keys())
            missing_t = sorted(target_ids - set(raw_tensors.keys()))
            if missing_t:
                failures.append(f"missing raw_tensors for {len(missing_t)} image(s): {missing_t[:3]}")
            for img_id in sorted(target_ids & set(raw_tensors.keys())):
                entry = raw_tensors[img_id]
                if not isinstance(entry, Mapping) or not entry:
                    failures.append(f"empty raw_tensors for {img_id}")
                else:
                    try:
                        assert_raw_tensors_finite(entry, required_keys=required_tensor_keys)
                    except ValueError as exc:
                        failures.append(f"{img_id}: {exc}")
    elif raw_tensors is not None:
        try:
            assert_raw_tensors_finite(raw_tensors, required_keys=required_tensor_keys)
        except ValueError as exc:
            failures.append(str(exc))

    per_class = {cls: {"tp": 0, "fp": 0, "fn": 0} for cls in required_classes}
    matched_ious: list[float] = []
    score_diffs: list[float] = []
    total_tp = total_fp = total_fn = 0

    for img_id in sorted(set(refs_by_image) | set(cands_by_image)):
        refs = [_coerce_box(b) for b in refs_by_image.get(img_id, ())]
        cands = [_coerce_box(b) for b in cands_by_image.get(img_id, ())]
        for b in (*refs, *cands):
            if not all(math.isfinite(v) for v in (b.score, b.x1, b.y1, b.x2, b.y2)):
                failures.append(f"non-finite detection in {img_id}: {b}")
        matched, fn_i, fp_i = match_detections_greedy(refs, cands, iou_thresh=iou_thresh)
        total_tp += len(matched)
        total_fn += len(fn_i)
        total_fp += len(fp_i)
        for m in matched:
            matched_ious.append(m.iou)
            score_diffs.append(m.score_diff)
            per_class.setdefault(m.label, {"tp": 0, "fp": 0, "fn": 0})["tp"] += 1
        for i in fn_i:
            per_class.setdefault(refs[i].label, {"tp": 0, "fp": 0, "fn": 0})["fn"] += 1
        for i in fp_i:
            per_class.setdefault(cands[i].label, {"tp": 0, "fp": 0, "fn": 0})["fp"] += 1

    for cls in required_classes:
        if per_class.get(cls, {}).get("tp", 0) <= 0:
            failures.append(f"class {cls!r} has TP == 0")

    denom = total_tp + total_fn + total_fp
    mismatch_rate = 1.0 if denom == 0 else (total_fn + total_fp) / denom
    if denom == 0:
        failures.append("empty detection set (TP + FN + FP == 0)")
    elif mismatch_rate > max_mismatch_rate:
        failures.append(f"mismatch_rate {mismatch_rate:.4f} > {max_mismatch_rate:.4f}")

    median_iou = statistics.median(matched_ious) if matched_ious else 0.0
    median_sdiff = statistics.median(score_diffs) if score_diffs else 1.0
    max_sdiff = max(score_diffs) if score_diffs else 1.0
    if not matched_ious or median_iou < min_median_iou:
        failures.append(f"median_iou {median_iou:.4f} < {min_median_iou:.4f}")
    if not score_diffs or median_sdiff > max_median_score_diff:
        failures.append(f"median_score_diff {median_sdiff:.4f} > {max_median_score_diff:.4f}")
    if not score_diffs or max_sdiff > max_score_diff:
        failures.append(f"max_score_diff {max_sdiff:.4f} > {max_score_diff:.4f}")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "mismatch_rate": round(mismatch_rate, 6),
        "median_iou": round(median_iou, 6),
        "median_score_diff": round(median_sdiff, 6),
        "max_score_diff": round(max_sdiff, 6),
        "per_class": per_class,
    }


def evaluate_dfire_ap50(
    gt_coco_json: str,
    predictions: str | Sequence[dict[str, Any]],
    *,
    require_pycocotools_version: str | None = "2.0.8",
    expected_num_images: int | None = None,
) -> dict[str, Any]:
    import importlib.metadata
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    installed = importlib.metadata.version("pycocotools")
    if require_pycocotools_version and installed != require_pycocotools_version:
        raise RuntimeError(f"Expected pycocotools=={require_pycocotools_version}, got {installed}")
    coco_gt = COCO(gt_coco_json)
    num_imgs = len(coco_gt.getImgIds())
    if expected_num_images is not None and num_imgs != expected_num_images:
        raise ValueError(f"D-Fire val release gate requires {expected_num_images} images, got {num_imgs}")
    preds = json.loads(Path(predictions).read_text(encoding="utf-8")) if isinstance(predictions, str) else list(predictions)
    if not preds:
        return {"pycocotools_version": installed, "num_images": num_imgs, "ap50": 0.0, "ap50_95": 0.0}
    ev = COCOeval(coco_gt, coco_gt.loadRes(preds), iouType="bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return {"pycocotools_version": installed, "num_images": num_imgs, "ap50_95": float(ev.stats[0]), "ap50": float(ev.stats[1])}


def _load_image_list(path: str) -> list[str]:
    text = Path(path).read_text(encoding="utf-8").strip()
    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list) or not all(isinstance(x, str) for x in data):
            raise ValueError("--image-list JSON must be a list of image ID strings")
        return data
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def main(argv: list[str] | None = None) -> int:
    """Release-gate CLI: enforces frozen 20-image manifest, per-image raw tensors, 1,722 val, and FP16 baseline."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["parity20", "dfire-ap50"], required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--image-list", default=None, help="Frozen 20-image ID manifest (required for parity20)")
    ap.add_argument("--raw-tensors", default=None, help="Per-image raw tensors JSON (required for parity20)")
    ap.add_argument(
        "--output-contract",
        choices=sorted(OUTPUT_CONTRACTS),
        default="rk_dfl6",
        help="Required per-image raw output tensor contract for parity20 (default: rk_dfl6)",
    )
    ap.add_argument("--baseline-ap50", type=float, default=None, help="FP16 baseline AP50 in (0.0, 1.0] (required for dfire-ap50)")
    ap.add_argument("--max-ap50-drop", type=float, default=0.015, help="Max allowed absolute AP50 drop in [0.0, 1.0)")
    ap.add_argument("--max-ap50-drop-pct", type=float, default=None, help="Optional max allowed AP50 drop percentage in [0.0, 100.0)")
    args = ap.parse_args(argv)

    if args.mode == "parity20":
        if not args.image_list or not args.raw_tensors:
            print(json.dumps({"passed": False, "failures": ["parity20 release gate requires --image-list and --raw-tensors"]}))
            return 2
        expected_ids = _load_image_list(args.image_list)
        raw_t = json.loads(Path(args.raw_tensors).read_text(encoding="utf-8"))
        rep = evaluate_parity_20(
            json.loads(Path(args.ref).read_text(encoding="utf-8")),
            json.loads(Path(args.cand).read_text(encoding="utf-8")),
            raw_tensors=raw_t,
            expected_image_ids=expected_ids,
            require_per_image_raw_tensors=True,
            required_tensor_keys=OUTPUT_CONTRACTS[args.output_contract],
        )
        rep["output_contract"] = args.output_contract
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0 if rep["passed"] else 1

    if args.baseline_ap50 is None or not math.isfinite(args.baseline_ap50) or not (0.0 < args.baseline_ap50 <= 1.0):
        print(json.dumps({"passed": False, "failures": ["dfire-ap50 release gate requires --baseline-ap50 in (0.0, 1.0]"]}))
        return 2
    if args.max_ap50_drop_pct is not None:
        if not math.isfinite(args.max_ap50_drop_pct) or not (0.0 <= args.max_ap50_drop_pct < 100.0):
            print(json.dumps({"passed": False, "failures": ["--max-ap50-drop-pct must be finite in [0.0, 100.0)"]}))
            return 2
        max_drop = args.max_ap50_drop_pct / 100.0
    else:
        if not math.isfinite(args.max_ap50_drop) or not (0.0 <= args.max_ap50_drop < 1.0):
            print(json.dumps({"passed": False, "failures": ["--max-ap50-drop must be finite in [0.0, 1.0)"]}))
            return 2
        max_drop = args.max_ap50_drop
    try:
        rep = evaluate_dfire_ap50(args.ref, args.cand, expected_num_images=DFIRE_VAL_IMAGE_COUNT)
    except Exception as exc:
        print(json.dumps({"passed": False, "failures": [str(exc)]}))
        return 1
    drop = args.baseline_ap50 - rep["ap50"]
    rep.update({"baseline_ap50": args.baseline_ap50, "ap50_drop": round(drop, 6), "passed": drop <= max_drop})
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
