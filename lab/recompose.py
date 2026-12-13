"""Re-use immutable local inference artifacts without launching any model."""
import json
from dataclasses import asdict
import shutil
import time
from pathlib import Path
from functools import lru_cache
from collections import OrderedDict
from threading import RLock
from uuid import uuid4

import numpy as np
from PIL import Image

from .pipeline_config import CompositionConfig
from .artifact_contract import SCORE_SEMANTICS, SCHEMA_VERSION, REGISTRY
from .postprocess import compose, validate_scores, COMPOSITION_DIAGNOSTICS
from .grid import resize_rgb, resize_mask, plan_inference

_SPATIAL_CACHE_LIMIT = 512 * 1024 * 1024
_spatial_cache = OrderedDict()
_spatial_lock = RLock()
_spatial_bytes = 0
_spatial_hits = 0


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
    with Image.open(page / "original.png") as image:
        bw, bh = image.size
    contract = meta.get("artifact_contract")
    scaled = (bw, bh) != (w, h)
    if scaled and (contract is None or contract.get("schema_version") != 2):
        raise ValueError("Scaled cache requires grid contract v2")
    paper_changed = bool((meta.get("performance") or {}).get("paper_analysis", {}).get("changed"))
    expected = "color_result.png" if color_enabled else ("paper_inference.png" if paper_changed else ("inference_original.png" if scaled else "original.png"))
    required = ["ai_raw.png", expected]
    if scaled:
        required.append("inference_original.png")
    if color_enabled:
        required += ["color_result.png", "color_mask.png"]
    for name in required:
        with Image.open(page / name) as image:
            if image.size != (w, h):
                raise ValueError(f"Cached dimensions mismatch: {name}")
    contract = meta.get("artifact_contract")
    if contract is not None:
        if (contract.get("schema_version") not in (1, SCHEMA_VERSION)
                or contract.get("grids", {}).get("INFERENCE") != {"width": w, "height": h}
                or contract.get("grids", {}).get("BASE") != {"width": bw, "height": bh}):
            raise ValueError("Invalid cached grid contract")
        if contract.get("composition_base") != expected:
            raise ValueError("Invalid cached composition base")
    snapshot = meta.get("inference_snapshot")
    if snapshot is not None:
        from .pipeline_config import PipelineConfig
        config = PipelineConfig.from_dict(meta["pipeline_config"])
        plan = plan_inference(bw, bh, config.inference)
        if (plan.width, plan.height) != (w, h):
            raise ValueError("Inconsistent cached inference scale")
        if (snapshot.get("score_semantics") != SCORE_SEMANTICS
                or snapshot.get("inference_grid") != {"width": w, "height": h}
                or snapshot.get("composition_base") != expected
                or not config.matches_inference_identity(snapshot.get("configuration"))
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
    legacy_base = _composition_base(meta)
    contract = meta.get("artifact_contract")
    snapshot = meta.get("inference_snapshot")
    declared = contract.get("model_input") if contract is not None else None
    if snapshot is not None and snapshot.get("model_input") != declared:
        raise ValueError("Inconsistent cached model input source")
    if declared is not None and declared not in ("model_input.png", legacy_base):
        raise ValueError("Invalid cached model input source")
    method = (meta.get("performance") or {}).get("actual_model_input_method", parameters.get("preprocessing"))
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
    if snapshot is not None and parameters.get("composition") is not None:
        raise ValueError("Missing or inconsistent actual model input for current snapshot")
    return None


def _composition_base(meta):
    contract = meta.get("artifact_contract") or {}
    return contract.get("composition_base", "color_result.png" if meta.get("parameters", {}).get("color_preerase") else "original.png")


def _base_size(page, meta):
    grid = (meta.get("artifact_contract") or {}).get("grids", {}).get("BASE")
    if grid:
        return grid["width"], grid["height"]
    with Image.open(page / "original.png") as image:
        return image.size


def _output_arrays(page, meta, evaluated):
    mask = evaluated.mask
    if meta.get("parameters", {}).get("color_preerase"):
        with Image.open(page / "color_mask.png") as color:
            mask = np.maximum(mask, np.array(color.convert("L")))
    bw, bh = _base_size(page, meta)
    interpolation = meta.get("parameters", {}).get("inference_options", {}).get("interpolation", "bicubic")
    return resize_rgb(evaluated.image, bw, bh, interpolation), resize_mask(mask, bw, bh), mask


def _bounds(w, h, x, y, zoom):
    cw, ch = max(1, round(w / zoom)), max(1, round(h / zoom))
    left = max(0, min(w - cw, round(x / 100 * w - cw / 2)))
    top = max(0, min(h - ch, round(y / 100 * h - ch / 2)))
    return left, top, left + cw, top + ch


def _read_rgb(page, name, bounds=None):
    with Image.open(page / name) as img:
        rgb = img.convert("RGB")
        return np.array(rgb if bounds is None else rgb.crop(bounds))


def clear_spatial_cache():
    global _spatial_bytes, _spatial_hits
    with _spatial_lock:
        _spatial_cache.clear()
        _spatial_bytes = _spatial_hits = 0


def spatial_cache_info():
    with _spatial_lock:
        return {"entries": len(_spatial_cache), "bytes": _spatial_bytes, "hits": _spatial_hits}


def _spatial_identity(page, base, model_name):
    names = {"metadata.json", "score.npy", base, "ai_raw.png", "original.png"}
    if model_name:
        names.add(model_name)
    if (page / "color_mask.png").is_file():
        names.add("color_mask.png")
    return tuple((name, _score_signature(page / name)) for name in sorted(names))


def _full_evaluation(page, score, policy, base, model_name):
    global _spatial_bytes, _spatial_hits
    identity = _spatial_identity(page, base, model_name)
    key = (str(page.resolve()), identity, policy)
    with _spatial_lock:
        if key in _spatial_cache:
            _spatial_hits += 1
            _spatial_cache.move_to_end(key)
            return _spatial_cache[key][0], True
        for old in list(_spatial_cache):
            if old[0] == key[0] and old[1] != identity:
                _spatial_bytes -= _spatial_cache.pop(old)[1]
        original = _read_rgb(page, base)
        restored = _read_rgb(page, "ai_raw.png")
        model = (original if model_name == base else _read_rgb(page, model_name)) if model_name else None
        evaluated = compose(original, restored, score, policy, model_input=model, diagnostics=True)
        if _spatial_identity(page, base, model_name) != identity:
            raise ValueError("Cached artifacts changed during composition")
        arrays = {id(a): a for a in (evaluated.image, evaluated.mask, *evaluated.diagnostics.values())}
        size = sum(a.nbytes for a in arrays.values())
        if size > _SPATIAL_CACHE_LIMIT:
            # The cache bound is not an image-size limit. Avoid retaining a
            # large entry rather than rejecting a valid processed page.
            return evaluated, False
        while _spatial_cache and _spatial_bytes + size > _SPATIAL_CACHE_LIMIT:
            _spatial_bytes -= _spatial_cache.popitem(last=False)[1][1]
        for array in arrays.values():
            array.flags.writeable = False
        _spatial_cache[key] = (evaluated, size)
        _spatial_bytes += size
        return evaluated, False


def preview_cached(page, threshold, mode, x=50, y=50, zoom=1, *, policy=None, diagnostic=None):
    policy = _resolve_policy(threshold, mode, policy)
    page = Path(page)
    meta, score = cached_inputs(page)
    h, w = score.shape
    cw, ch = max(1, round(w / zoom)), max(1, round(h / zoom))
    left = max(0, min(w - cw, round(x / 100 * w - cw / 2)))
    top = max(0, min(h - ch, round(y / 100 * h - ch / 2)))
    bounds = (left, top, left + cw, top + ch)
    color_enabled = bool(meta.get("parameters", {}).get("color_preerase"))
    base = _composition_base(meta)
    model_name = _model_input_reference(page, meta, w, h)
    bw, bh = _base_size(page, meta)
    scaled = (bw, bh) != (w, h)
    if diagnostic is not None and diagnostic not in COMPOSITION_DIAGNOSTICS:
        raise ValueError("Unknown live composition diagnostic")
    if policy.has_spatial or scaled:
        evaluated, _ = _full_evaluation(page, score, policy, base, model_name)
        def view(array):
            return array[top:top + ch, left:left + cw]
    else:
        original = _read_rgb(page, base, bounds)
        restored = _read_rgb(page, "ai_raw.png", bounds)
        model_input = (original if model_name == base else _read_rgb(page, model_name, bounds)) if model_name else None
        evaluated = compose(original, restored, score[top:top + ch, left:left + cw],
                            policy, model_input=model_input, diagnostics=diagnostic is not None)
        def view(array):
            return array
    if scaled:
        full_result, full_mask, _ = _output_arrays(page, meta, evaluated)
        l, t, rr, bb = _bounds(bw, bh, x, y, zoom)
        result, mask = full_result[t:bb, l:rr], full_mask[t:bb, l:rr]
    else:
        result, mask = view(evaluated.image), view(evaluated.mask)
    if color_enabled and not scaled:
        with Image.open(page / "color_mask.png") as color_mask:
            mask = np.maximum(mask, np.array(color_mask.convert("L").crop(bounds)))
    outputs = [Image.fromarray(result), Image.fromarray(mask)]
    for image, resampling in zip(outputs, (Image.Resampling.LANCZOS, Image.Resampling.NEAREST)):
        image.thumbnail((1600, 1600), resampling)
    if diagnostic is not None:
        array = evaluated.diagnostics.get(diagnostic)
        image = None if array is None else Image.fromarray(view(array))
        if image is not None:
            image.thumbnail((1600, 1600), Image.Resampling.NEAREST if REGISTRY[diagnostic].nearest else Image.Resampling.LANCZOS)
        outputs.append(image)
    return tuple(outputs)


def export_cached(page, root, threshold, mode, *, policy=None):
    policy = _resolve_policy(threshold, mode, policy)
    started = time.perf_counter()
    page = Path(page)
    meta, score = cached_inputs(page)
    color_enabled = bool(meta.get("parameters", {}).get("color_preerase"))
    base = _composition_base(meta)
    model_name = _model_input_reference(page, meta, score.shape[1], score.shape[0])
    scaled = _base_size(page, meta) != (score.shape[1], score.shape[0])
    cache_hit = False
    original = _read_rgb(page, base)
    if policy.has_spatial or scaled:
        evaluated, cache_hit = _full_evaluation(page, score, policy, base, model_name)
    else:
        restored = _read_rgb(page, "ai_raw.png")
        model_input = (original if model_name == base else _read_rgb(page, model_name)) if model_name else None
        evaluated = compose(original, restored, score, policy, model_input=model_input, diagnostics=True)
    result, mask, inference_mask = _output_arrays(page, meta, evaluated)
    ai_mask = evaluated.diagnostics["ai_threshold_mask"]
    original = _read_rgb(page, "original.png")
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
        if scaled:
            Image.fromarray(inference_mask).save(dest / "combined_inference_mask.png")
        meta["recomposed_from"] = f"{page.parent.name}/{page.name}"
        meta["original_inference_seconds"] = meta.get("original_inference_seconds", meta.get("seconds"))
        for name in COMPOSITION_DIAGNOSTICS:
            target = dest / f"{name}.png"
            if name in evaluated.diagnostics:
                Image.fromarray(evaluated.diagnostics[name]).save(target)
            else:
                target.unlink(missing_ok=True)
        meta["parameters"].update({"threshold": threshold, "mode": mode, "composition": asdict(policy)})
        if "pipeline_config" in meta:
            meta["pipeline_config"]["composition"] = asdict(policy)
        meta["performance"] = {**(meta.get("performance") or {}), "quality_composition": evaluated.statistics,
                               "composition_cache_hit": cache_hit}
        if "artifact_contract" in meta:
            contract = meta["artifact_contract"]
            contract["artifacts"] = [item for item in contract["artifacts"] if item["id"] not in COMPOSITION_DIAGNOSTICS]
            contract["artifacts"].extend(REGISTRY[name].describe(name in evaluated.diagnostics) for name in COMPOSITION_DIAGNOSTICS)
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
