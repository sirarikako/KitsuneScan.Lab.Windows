import hashlib
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, ImageOps, __version__ as pillow_version

from .engines import Engine, difference_mask, run_pipeline, validate_image
from .baidu import BaiduEngine
from dataclasses import asdict
from .pipeline_config import InputConfig, PipelineConfig
from .artifact_contract import GridSize, artifact_metadata, DIAGNOSTIC_IMAGES, MASK_IMAGES
from .ai_engine import StraidrEngine
from .cancellation import ProcessingCancelled, check_cancel
from .preprocess import resize_for_processing

MAX_PIXELS = 40_000_000
MAX_FILES = 20


def load_image(path: Path) -> np.ndarray:
    with Image.open(path) as source:
        if source.width * source.height > MAX_PIXELS:
            raise ValueError("Image exceeds 40 million pixels")
        if source.format not in {"PNG", "JPEG", "WEBP"}:
            raise ValueError("Unsupported image format")
        source = ImageOps.exif_transpose(source)
        rgba = source.convert("RGBA")
        white = Image.new("RGBA", rgba.size, "white")
        return np.array(Image.alpha_composite(white, rgba).convert("RGB"))


def run_batch(paths: list[Path], engine: Engine, root: Path, progress=None, max_edge=0, cancel=None, comparison_engines=None) -> tuple[Path, list[dict], Path]:
    if not 1 <= len(paths) <= MAX_FILES:
        raise ValueError("Choose 1–20 images")
    if comparison_engines is not None and len(comparison_engines) != len(paths):
        raise ValueError("Comparison engine count mismatch")
    InputConfig(max_edge)
    root.mkdir(parents=True, exist_ok=True)
    folder = root / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    folder.mkdir()
    rows = []
    for i, path in enumerate(paths, 1):
        if comparison_engines is not None:
            engine = comparison_engines[i - 1]
        page = folder / f"page-{i:03d}"
        def notify(stage, done=0, total=0):
            if progress:
                progress(i, len(paths), stage, done, total)

        try:
            check_cancel(cancel)
            notify("reading")
            source_image = load_image(path)
            image = source_image
            original_height, original_width = image.shape[:2]
            image = resize_for_processing(image, max_edge)
            check_cancel(cancel)
            started = time.perf_counter()
            notify("processing")
            check_cancel(cancel)
            cloud = isinstance(engine, BaiduEngine)
            if cloud:
                result = engine.run_with_progress(image, notify if progress else None, cancel=cancel)
                validate_image(result.image)
            else:
                result = run_pipeline(image, [engine], notify if progress else None, cancel=cancel)
            # The workspace closes its cancellation gate on the last page's
            # exporting event. Deliver it before the final cancellation check:
            # an earlier accepted request is still honored, a later one cannot
            # slip into the gap between the check and the irreversible writes.
            final_page = i == len(paths)
            if final_page:
                elapsed = time.perf_counter() - started
                notify("exporting")
                check_cancel(cancel)
            else:
                # Keep the existing earlier-page rule: finish writing this page,
                # then honor cancellation at the next page's entry check.
                check_cancel(cancel)
                elapsed = time.perf_counter() - started
                notify("exporting")
            changed = None if cloud else difference_mask(image, result.image)
            page.mkdir()
            for name, array in (("original", image), ("result", result.image), ("mask", result.mask), ("changed", changed)):
                if array is not None:
                    Image.fromarray(array).save(page / f"{name}.png")
            for name, array in (result.diagnostics or {}).items():
                if name == "score":
                    np.save(page / "score.npy", array, allow_pickle=False)
                    Image.fromarray(np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8)).save(page / "score.png")
                else:
                    Image.fromarray(array).save(page / f"{name}.png")
            if image.shape != source_image.shape:
                Image.fromarray(source_image).save(page / "source_original.png")
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            info = {
                "page": page.name, "source_name": path.name, "source_sha256": digest,
                "engine": engine.name, "parameters": json.loads(json.dumps(engine.metadata() if hasattr(engine, "metadata") else asdict(engine), allow_nan=False)),
                "width": image.shape[1], "height": image.shape[0],
                "output_width": result.image.shape[1], "output_height": result.image.shape[0],
                "source_width": original_width, "source_height": original_height, "max_edge": max_edge,
                "performance": result.performance,
                "seconds": round(elapsed, 6), "mask_pixels": int(np.count_nonzero(result.mask)) if result.mask is not None else None,
                "changed_pixels": int(np.count_nonzero(changed)) if changed is not None else None, "opencv": cv2.__version__,
                "numpy": np.__version__, "pillow": pillow_version, "status": "ok",
            }
            info["artifact_contract"] = artifact_metadata(
                page, GridSize.from_array(source_image), GridSize.from_array(image),
                GridSize.from_array(result.image), cloud=cloud,
                color_enabled=bool(info["parameters"].get("color_preerase")),
                inference=GridSize.from_array(result.diagnostics["score"]) if isinstance(engine, StraidrEngine) else None,
                interpolation=engine.interpolation if isinstance(engine, StraidrEngine) else "bicubic")
            if isinstance(engine, StraidrEngine):
                config = PipelineConfig.from_effective_metadata(info["parameters"], max_edge)
                info["pipeline_config"] = config.to_dict()
                info["requested_runtime"] = {"device": engine.requested_device,
                                             "threads": engine.requested_threads}
                info["inference_snapshot"] = {
                    "source_sha256": digest,
                    "model": engine.name,
                    "model_revision": info["parameters"]["revision"],
                    "weight_sha256": info["parameters"]["weight_sha256"],
                    "configuration": config.inference_identity(),
                    "inference_grid": info["artifact_contract"]["grids"]["INFERENCE"],
                    "composition_base": info["artifact_contract"]["composition_base"],
                    "model_input": info["artifact_contract"]["model_input"],
                    "score_semantics": info["parameters"]["mask_semantics"],
                    "score_file": "score.npy",
                    "restored_file": "ai_raw.png",
                }
            (page / "metadata.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        except ProcessingCancelled as exc:
            if page.exists():
                shutil.rmtree(page)
            rows.append({"page": page.name, "source_name": path.name, "status": "cancelled", "error": str(exc)})
            for j, pending in enumerate(paths[i:], i + 1):
                rows.append({"page": f"page-{j:03d}", "source_name": pending.name, "status": "skipped", "error": "用户取消处理"})
            notify("cancelled")
            break
        except Exception as exc:
            if page.exists():
                shutil.rmtree(page)
            info = {"page": page.name, "source_name": path.name, "status": "error", "error": str(exc)}
        rows.append(info)
        notify("page_done" if info["status"] == "ok" else "page_error")
    if progress:
        progress(len(paths), len(paths), "archive", 0, 0)
    (folder / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    archive = Path(shutil.make_archive(str(folder), "zip", root_dir=folder))
    if progress:
        progress(len(paths), len(paths), "cancelled" if any(r["status"] in ("cancelled", "skipped") for r in rows) else "complete", 0, 0)
    return folder, rows, archive


def preview_image(page: Path, name: str, x: float, y: float, zoom: float):
    """Read just one permitted artifact; missing optional diagnostics stay absent."""
    if name not in DIAGNOSTIC_IMAGES | {"original", "result"}:
        raise ValueError("Unknown image")
    path = page / f"{name}.png"
    if not path.exists() and name in DIAGNOSTIC_IMAGES:
        if name == "model_input":
            meta = json.loads((page / "metadata.json").read_text(encoding="utf-8")) if (page / "metadata.json").is_file() else {}
            alias = (meta.get("artifact_contract") or {}).get("model_input")
            if alias in ("inference_original.png", "color_result.png") and (page / alias).is_file():
                path = page / alias
            else:
                return None
        else:
            return None
    with Image.open(path) as source:
        width, height = source.size
        cw, ch = max(1, round(width / zoom)), max(1, round(height / zoom))
        left = max(0, min(width - cw, round(x / 100 * width - cw / 2)))
        top = max(0, min(height - ch, round(y / 100 * height - ch / 2)))
        cropped = source.crop((left, top, left + cw, top + ch))
        cropped.thumbnail((1600, 1600), Image.Resampling.NEAREST if name in MASK_IMAGES else Image.Resampling.LANCZOS)
        return cropped.copy()


def preview(page: Path, x: float, y: float, zoom: float, mask_kind: str):
    if mask_kind not in DIAGNOSTIC_IMAGES:
        raise ValueError("Unknown mask")
    return tuple(preview_image(page, name, x, y, zoom) for name in ("original", "result", mask_kind))
