"""Re-use immutable local inference artifacts without launching any model."""
import json
from dataclasses import asdict
import shutil
import time
from pathlib import Path
from functools import lru_cache
from uuid import uuid4

import numpy as np
from PIL import Image

from .pipeline_config import CompositionConfig
from .artifact_contract import SCORE_SEMANTICS, SCHEMA_VERSION, REGISTRY
from .postprocess import compose, validate_scores, P1_DIAGNOSTICS


def apply_policy(image, restored, score, threshold, mode, *, policy=None, model_input=None):
    policy = _resolve_policy(threshold, mode, policy)
    evaluated = compose(image, restored, score, policy, model_input=model_input)
    return evaluated.image, evaluated.mask


def _resolve_policy(threshold, mode, policy):
    if policy is None:
        return CompositionConfig(threshold, mode)
    if not isinstance(policy, CompositionConfig) or policy.threshold != threshold or policy.mode != mode:
        raise ValueError("Inconsistent composition parameters")
    return policy


def _score_signature(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=128)
def _validate_finite_score(path, signature):
    # Published pages are immutable. Revalidate when file identity changes;
    # retain only the successful check, not a full array or mmap.
    score = np.load(path, allow_pickle=False, mmap_mode="r")
    validate_scores(score)
    if _score_signature(path) != signature:
        raise ValueError("Cached score changed during validation")


def cached_inputs(page):
    page = Path(page)
    meta = json.loads((page / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("parameters", {}).get("mask_semantics") != SCORE_SEMANTICS:
        raise ValueError("该结果没有兼容的 AI 识别分数，请重新推理")
    score_path = (page / "score.npy").resolve()
    signature = _score_signature(score_path)
    score = np.load(score_path, allow_pickle=False, mmap_mode="r")
    if score.ndim != 2 or score.dtype != np.float32:
        raise ValueError("Invalid cached score")
    h, w = score.shape
    if not h or not w or h * w > 40_000_000:
        raise ValueError("Invalid cached score dimensions")
    _validate_finite_score(score_path, signature)
    if _score_signature(score_path) != signature:
        raise ValueError("Cached score changed during validation")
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
        if contract.get("schema_version") != SCHEMA_VERSION or contract.get("grids", {}).get("INFERENCE") != {"width": w, "height": h}:
            raise ValueError("Invalid cached grid contract")
        expected = "color_result.png" if color_enabled else "original.png"
        if contract.get("composition_base") != expected:
            raise ValueError("Invalid cached composition base")
    snapshot = meta.get("inference_snapshot")
    if snapshot is not None:
        from .pipeline_config import PipelineConfig
        config = PipelineConfig.from_dict(meta["pipeline_config"])
        if (snapshot.get("score_semantics") != SCORE_SEMANTICS
                or snapshot.get("inference_grid") != {"width": w, "height": h}
                or snapshot.get("composition_base") != ("color_result.png" if color_enabled else "original.png")
                or snapshot.get("configuration") != config.inference_identity()
                or snapshot.get("source_sha256") != meta.get("source_sha256")
                or snapshot.get("weight_sha256") != meta["parameters"].get("weight_sha256")
                or snapshot.get("model_revision") != meta["parameters"].get("revision")
                or snapshot.get("model") != meta.get("engine")):
            raise ValueError("Invalid inference snapshot identity")
    _model_input_reference(page, meta, w, h)
    return meta, score


def _model_input_reference(page, meta, width, height):
    """Never invent a model input alias for a transformed or unknown input."""
    parameters = meta.get("parameters", {})
    legacy_base = "color_result.png" if parameters.get("color_preerase") else "original.png"
    contract = meta.get("artifact_contract")
    snapshot = meta.get("inference_snapshot")
    declared = contract.get("model_input") if contract is not None else None
    if snapshot is not None and snapshot.get("model_input") != declared:
        raise ValueError("Inconsistent cached model input source")
    if declared is not None and declared not in ("model_input.png", legacy_base):
        raise ValueError("Invalid cached model input source")
    method = parameters.get("preprocessing")
    if (page / "model_input.png").is_file():
        if declared is not None and declared != "model_input.png":
            raise ValueError("Inconsistent cached model input artifact")
        with Image.open(page / "model_input.png") as image:
            if image.size != (width, height):
                raise ValueError("Cached dimensions mismatch: model_input.png")
        # Old snapshots without a recorded preprocessing method cannot prove provenance.
        return "model_input.png" if method is not None or declared == "model_input.png" else None
    if method == "none" and declared in (None, legacy_base):
        return legacy_base
    return None


def _read_rgb(page, name, bounds=None):
    with Image.open(page / name) as img:
        rgb = img.convert("RGB")
        return np.array(rgb if bounds is None else rgb.crop(bounds))


def preview_cached(page, threshold, mode, x=50, y=50, zoom=1, *, policy=None):
    policy = _resolve_policy(threshold, mode, policy)
    page = Path(page)
    meta, score = cached_inputs(page)
    h, w = score.shape
    cw, ch = max(1, round(w / zoom)), max(1, round(h / zoom))
    left = max(0, min(w - cw, round(x / 100 * w - cw / 2)))
    top = max(0, min(h - ch, round(y / 100 * h - ch / 2)))
    bounds = (left, top, left + cw, top + ch)
    color_enabled = bool(meta.get("parameters", {}).get("color_preerase"))
    base = "color_result.png" if color_enabled else "original.png"
    model_name = _model_input_reference(page, meta, w, h)
    # Spatial operations must see outside the visible viewport.
    crop = None if policy.effective_radius else bounds
    original = _read_rgb(page, base, crop)
    restored = _read_rgb(page, "ai_raw.png", crop)
    model_input = (original if model_name == base else _read_rgb(page, model_name, crop)) if model_name else None
    evaluated = compose(original, restored, score if crop is None else score[top:top + ch, left:left + cw],
                        policy, model_input=model_input)
    result, mask = evaluated.image, evaluated.mask
    if crop is None:
        result = result[top:top + ch, left:left + cw]
        mask = mask[top:top + ch, left:left + cw]
    if color_enabled:
        with Image.open(page / "color_mask.png") as color_mask:
            mask = np.maximum(mask, np.array(color_mask.convert("L").crop(bounds)))
    outputs = [Image.fromarray(result), Image.fromarray(mask)]
    for image, resampling in zip(outputs, (Image.Resampling.LANCZOS, Image.Resampling.NEAREST)):
        image.thumbnail((1600, 1600), resampling)
    return tuple(outputs)


def export_cached(page, root, threshold, mode, *, policy=None):
    policy = _resolve_policy(threshold, mode, policy)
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
    model_name = _model_input_reference(page, meta, score.shape[1], score.shape[0])
    model_input = (original if model_name == base else _read_rgb(page, model_name)) if model_name else None
    evaluated = compose(original, restored, score, policy, model_input=model_input, diagnostics=True)
    result, mask = evaluated.image, evaluated.mask
    ai_mask = evaluated.diagnostics["ai_threshold_mask"]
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
        for name in P1_DIAGNOSTICS:
            target = dest / f"{name}.png"
            if name in evaluated.diagnostics:
                Image.fromarray(evaluated.diagnostics[name]).save(target)
            else:
                target.unlink(missing_ok=True)
        meta["parameters"].update({"threshold": threshold, "mode": mode, "composition": asdict(policy)})
        if "pipeline_config" in meta:
            meta["pipeline_config"]["composition"] = asdict(policy)
        meta["performance"] = {**(meta.get("performance") or {}), "quality_composition": evaluated.statistics}
        if "artifact_contract" in meta:
            contract = meta["artifact_contract"]
            contract["artifacts"] = [item for item in contract["artifacts"] if item["id"] not in P1_DIAGNOSTICS]
            contract["artifacts"].extend(REGISTRY[name].describe(name in evaluated.diagnostics) for name in P1_DIAGNOSTICS)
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
