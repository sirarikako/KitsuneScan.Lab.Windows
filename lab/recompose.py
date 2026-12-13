"""Re-use immutable local inference artifacts without launching any model."""
import json
import shutil
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image

from .pipeline_config import CompositionConfig
from .artifact_contract import SCORE_SEMANTICS


def apply_policy(image, restored, score, threshold, mode):
    policy = CompositionConfig(threshold, mode)
    mask = score >= policy.threshold
    if policy.mode == "masked":
        result = image.copy()
        result[mask] = restored[mask]
    elif policy.mode == "full":
        result = restored
    else:
        raise ValueError("Unknown output mode")
    return result, mask.astype(np.uint8) * 255


def cached_inputs(page):
    page = Path(page)
    meta = json.loads((page / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("parameters", {}).get("mask_semantics") != SCORE_SEMANTICS:
        raise ValueError("该结果没有兼容的 AI 识别分数，请重新推理")
    score = np.load(page / "score.npy", allow_pickle=False, mmap_mode="r")
    if score.ndim != 2 or score.dtype != np.float32:
        raise ValueError("Invalid cached score")
    h, w = score.shape
    if not h or not w or h * w > 40_000_000:
        raise ValueError("Invalid cached score dimensions")
    if not all(np.isfinite(score[y:y + 256]).all() for y in range(0, h, 256)):
        raise ValueError("Invalid cached score values")
    color_enabled = bool(meta.get("parameters", {}).get("color_preerase"))
    required = ["original.png", "ai_raw.png"]
    if color_enabled:
        required += ["color_result.png", "color_mask.png"]
    for name in required:
        with Image.open(page / name) as image:
            if image.size != (w, h):
                raise ValueError(f"Cached dimensions mismatch: {name}")
    contract = meta.get("artifact_contract")
    if contract is not None:
        if contract.get("schema_version") != 1 or contract.get("grids", {}).get("INFERENCE") != {"width": w, "height": h}:
            raise ValueError("Invalid cached grid contract")
        expected = "color_result.png" if color_enabled else "original.png"
        if contract.get("composition_base") != expected:
            raise ValueError("Invalid cached composition base")
    return meta, score


def preview_cached(page, threshold, mode, x=50, y=50, zoom=1):
    page = Path(page)
    meta, score = cached_inputs(page)
    h, w = score.shape
    cw, ch = max(1, round(w / zoom)), max(1, round(h / zoom))
    left = max(0, min(w - cw, round(x / 100 * w - cw / 2)))
    top = max(0, min(h - ch, round(y / 100 * h - ch / 2)))
    bounds = (left, top, left + cw, top + ch)
    color_enabled = bool(meta.get("parameters", {}).get("color_preerase"))
    base = "color_result.png" if color_enabled else "original.png"
    with Image.open(page / base) as source, Image.open(page / "ai_raw.png") as raw:
        if source.size != (w, h) or raw.size != (w, h):
            raise ValueError("Cached dimensions mismatch")
        original = np.array(source.convert("RGB").crop(bounds))
        restored = np.array(raw.convert("RGB").crop(bounds))
    result, mask = apply_policy(original, restored, score[top:top + ch, left:left + cw], threshold, mode)
    if color_enabled:
        with Image.open(page / "color_mask.png") as color_mask:
            mask = np.maximum(mask, np.array(color_mask.convert("L").crop(bounds)))
    outputs = [Image.fromarray(result), Image.fromarray(mask)]
    for image, resampling in zip(outputs, (Image.Resampling.LANCZOS, Image.Resampling.NEAREST)):
        image.thumbnail((1600, 1600), resampling)
    return tuple(outputs)


def export_cached(page, root, threshold, mode):
    started = time.perf_counter()
    page = Path(page)
    meta, score = cached_inputs(page)
    color_enabled = bool(meta.get("parameters", {}).get("color_preerase"))
    base = "color_result.png" if color_enabled else "original.png"
    with Image.open(page / base) as source, Image.open(page / "ai_raw.png") as raw:
        original = np.array(source.convert("RGB"))
        restored = np.array(raw.convert("RGB"))
    if original.shape != restored.shape or original.shape[:2] != score.shape:
        raise ValueError("Invalid cached inference artifacts")
    result, mask = apply_policy(original, restored, score, threshold, mode)
    ai_mask = mask.copy()
    if color_enabled:
        with Image.open(page / "color_mask.png") as color_mask:
            mask = np.maximum(mask, np.array(color_mask.convert("L")))
        with Image.open(page / "original.png") as source:
            original = np.array(source.convert("RGB"))
    changed = np.any(original != result, axis=2).astype(np.uint8) * 255
    folder = Path(root) / ("recompose-" + uuid4().hex)
    dest = folder / "page-001"
    folder.mkdir(parents=True)
    archive = folder.with_suffix(".zip")
    try:
        shutil.copytree(page, dest)
        for name, array in (("result", result), ("mask", mask), ("changed", changed)):
            Image.fromarray(array).save(dest / f"{name}.png")
        if color_enabled:
            Image.fromarray(ai_mask).save(dest / "ai_mask.png")
        meta["recomposed_from"] = f"{page.parent.name}/{page.name}"
        meta["original_inference_seconds"] = meta.get("original_inference_seconds", meta.get("seconds"))
        meta["parameters"].update({"threshold": threshold, "mode": mode})
        if "pipeline_config" in meta:
            meta["pipeline_config"]["composition"] = {"threshold": threshold, "mode": mode}
        meta.update({"page": dest.name, "seconds": round(time.perf_counter() - started, 6),
                     "recomposed_without_inference": True, "mask_pixels": int(np.count_nonzero(mask)),
                     "changed_pixels": int(np.count_nonzero(changed))})
        (dest / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        (folder / "summary.json").write_text(json.dumps([meta], ensure_ascii=False, indent=2), encoding="utf-8")
        archive = Path(shutil.make_archive(str(folder), "zip", root_dir=folder))
        return archive
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        archive.unlink(missing_ok=True)
        raise
