from dataclasses import dataclass, asdict, field, replace
import json
import os
from pathlib import Path
import subprocess
import tempfile
import queue
import threading
import time
from collections import deque
from contextlib import contextmanager

import psutil

import cv2
import numpy as np
from PIL import Image

from .ai_config import ROOT, SOURCE, WEIGHT, MANIFEST, REVISION, GPU_READY, GPU_VERSION, STR_WEIGHT, STR_MANIFEST, STR_GPU_READY, TILE_SIZES, tile_halo
from .engines import ColorEngine, ErasureResult, validate_image
from .lifecycle import kill_worker_tree
from .cancellation import check_cancel
from .preprocess import normalize_illumination, preprocess, METHODS
from .pipeline_config import CompositionConfig, InferenceConfig, ModelInputConfig
from .artifact_contract import SCORE_SEMANTICS
from .postprocess import compose
from .grid import plan_inference, effective_window, resize_rgb, resize_mask
from .paper import PaperConfig, prepare_document
from .grid import MAX_ESTIMATED_BYTES

_worker_lock = threading.Lock()
_active_workers = {}
_stopping = False


def environment_python(device):
    folder = ".venv-ai-gpu" if device == "gpu" else ".venv-ai"
    return ROOT / folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def gpu_validated(model="straidr"):
    try:
        marker, manifest_path = (STR_GPU_READY, STR_MANIFEST) if model == "strnet2" else (GPU_READY, MANIFEST)
        ready = json.loads(marker.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return (environment_python("gpu").exists() and ready["revision"] == REVISION
                and ready["paddle"] == GPU_VERSION and ready["smoke_tile"] == 512
                and ready["weight_sha256"] == manifest["weight_sha256"])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def cpu_thread_count(requested):
    return requested or min(8, psutil.cpu_count(logical=False) or os.cpu_count() or 1)


@dataclass(frozen=True)
class StraidrEngine:
    threshold: float = 0.5
    mode: str = "masked"
    tile: int = 512
    name: str = "straidr"
    device: str = "cpu"
    threads: int = 0
    preset: str = "fast"
    illumination: bool = False
    preprocessing: str = "none"
    window: int = 51
    offset: int = 10
    sauvola_k: float = 0.2
    stitch: str = "blend"
    color: ColorEngine | None = None
    composition: CompositionConfig | None = None
    scale: float = 1.0
    interpolation: str = "bicubic"
    scale_window: bool = False
    halo_override: int | None = None
    mirror: str = "preset"
    padding: str = "preset"
    paper: PaperConfig = PaperConfig()
    requested_device: str = field(init=False, repr=False, compare=False)
    requested_threads: int = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if self.composition is not None:
            if not isinstance(self.composition, CompositionConfig):
                raise ValueError("Invalid composition")
            object.__setattr__(self, "threshold", self.composition.threshold)
            object.__setattr__(self, "mode", self.composition.mode)
        if self.composition is None:
            CompositionConfig(self.threshold, self.mode)
        self.inference_config
        if not isinstance(self.paper, PaperConfig):
            raise ValueError("Invalid paper config")
        ModelInputConfig(self.preprocessing, self.window, self.offset, self.sauvola_k)
        object.__setattr__(self, "requested_device", self.device)
        object.__setattr__(self, "requested_threads", self.threads)
        if self.illumination and self.preprocessing == "none":
            object.__setattr__(self, "preprocessing", "normalize")
        if self.device == "auto":
            ready = gpu_validated() if self.name == "straidr" else gpu_validated(self.name)
            object.__setattr__(self, "device", "gpu" if ready else "cpu")
        object.__setattr__(self, "threads", cpu_thread_count(self.threads))

    def with_preprocessing(self, method):
        # Keep the resolved device/thread count fixed across a comparison batch.
        candidate = replace(self, preprocessing=method)
        object.__setattr__(candidate, "requested_device", self.requested_device)
        object.__setattr__(candidate, "requested_threads", self.requested_threads)
        return candidate

    def python(self):
        if self.device == "gpu" and not (gpu_validated() if self.name == "straidr" else gpu_validated(self.name)):
            raise RuntimeError("GPU 环境未通过真实推理验证，请先验证对应模型 GPU 环境")
        executable = environment_python(self.device)
        weight, manifest = (STR_WEIGHT, STR_MANIFEST) if self.name == "strnet2" else (WEIGHT, MANIFEST)
        if not all(p.exists() for p in (executable, SOURCE, weight, manifest)):
            if self.name == "strnet2":
                raise RuntimeError("STRnet2 未安装，请先运行 setup_strnet2.bat")
            raise RuntimeError("AI 未安装，请先运行 setup_ai.bat 或 python setup_ai.py")
        return executable

    @property
    def policy(self):
        return self.composition if self.composition is not None else CompositionConfig(self.threshold, self.mode)

    @property
    def inference_config(self):
        return InferenceConfig(self.name, self.device, self.threads, self.tile, self.preset, self.stitch,
                               self.scale, self.interpolation, self.scale_window, self.halo_override,
                               self.mirror, self.padding)

    def metadata(self):
        manifest = json.loads((STR_MANIFEST if self.name == "strnet2" else MANIFEST).read_text(encoding="utf-8"))
        return {"engine": self.name, "threshold": self.threshold, "mode": self.mode,
                "composition": asdict(self.policy), "paper": asdict(self.paper),
                "tile": self.tile, "halo": self.inference_config.halo,
                "inference_options": self.inference_config.options(),
                "effective_mirror": self.inference_config.effective_mirror,
                "effective_padding": self.inference_config.effective_padding,
                "preset": self.preset, "illumination": self.preprocessing == "normalize",
                "preprocessing": self.preprocessing, "window": self.window, "offset": self.offset,
                "sauvola_k": self.sauvola_k, "stitch": self.stitch,
                "color_preerase": asdict(self.color) if self.color is not None else None,
                "mask_semantics": SCORE_SEMANTICS, "revision": REVISION,
                "weight_sha256": manifest["weight_sha256"], "device": self.device, "cpu_threads_requested": self.threads if self.device == "cpu" else None}

    def run(self, image):
        return self.run_with_progress(image, None)

    def run_with_progress(self, image, progress, cancel=None):
        check_cancel(cancel)
        validate_image(image)
        config = self.inference_config
        plan = plan_inference(image.shape[1], image.shape[0], config)
        python = self.python()
        original_base = image
        estimated_peak_host_bytes = plan.estimated_peak_bytes + (50*plan.base_width*plan.base_height if self.paper.border.enabled else 0)
        if estimated_peak_host_bytes > MAX_ESTIMATED_BYTES:
            raise ValueError("边缘诊断与推理的估算主机内存超过6 GiB，请降低尺寸")
        paper_started = time.perf_counter()
        prepared, actual_method, paper_report, border_diagnostics = prepare_document(image, self.paper, self.preprocessing, lambda: check_cancel(cancel))
        paper_seconds = time.perf_counter() - paper_started
        scale_started = time.perf_counter()
        image = resize_rgb(prepared, plan.width, plan.height, config.interpolation)
        scale_seconds = time.perf_counter() - scale_started
        inference_original = image
        scaled = (plan.width, plan.height) != (plan.base_width, plan.base_height)
        color_result = None
        if self.color is not None:
            if progress:
                progress("color")
            if self.paper.android_color_guard:
                detected = self.color.detect(image)
                if int(np.count_nonzero(detected))*5 > detected.size*2:
                    raise ValueError("彩笔掩膜覆盖超过40%")
                color_result = self.color.repair(image, detected)
            else:
                color_result = self.color.run(image)
            image = color_result.image
            check_cancel(cancel)
        with tempfile.TemporaryDirectory(prefix="kitsunescan-ai-") as temp:
            source, output, mask = (Path(temp) / name for name in ("input.png", "output.png", "mask.png"))
            metrics = Path(temp) / "performance.json"
            raw = Path(temp) / "ai_raw.png"
            score_path = Path(temp) / "score.npy"
            window = effective_window(self.window, config.scale, config.scale_window)
            model_input = preprocess(image, actual_method, self.window, self.offset, self.sauvola_k,
                                     effective_window=window) if actual_method != "none" else None
            Image.fromarray(image).save(source)
            check_cancel(cancel)
            command = [str(python), "-B", "-u", str(ROOT / "ai_worker.py"), "--input", str(source),
                       "--output", str(output), "--mask", str(mask), "--threshold", str(self.threshold),
                       "--mode", self.mode if self.mode in ("masked", "full") else "full", "--tile", str(self.tile), "--device", self.device,
                       "--threads", str(self.threads), "--metrics", str(metrics),
                       "--raw-output", str(raw), "--score-output", str(score_path), "--preset", self.preset, "--model", self.name, "--stitch", self.stitch]
            command += ["--halo", str(config.halo), "--mirror", config.effective_mirror,
                        "--padding", config.effective_padding]
            if model_input is not None:
                model_path = Path(temp) / "model_input.png"
                Image.fromarray(model_input).save(model_path)
                command += ["--model-input", str(model_path)]
            env = os.environ.copy()
            if self.device == "cpu":
                for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "FLAGS_paddle_num_threads"):
                    env[key] = str(self.threads)
            run_worker(command, progress, cancel=cancel, env=env)
            check_cancel(cancel)
            performance = json.loads(metrics.read_text(encoding="utf-8"))
            with Image.open(raw) as raw_image:
                diagnostics = {"ai_raw": np.array(raw_image.convert("RGB")),
                               "score": np.load(score_path, allow_pickle=False)}
            if model_input is not None:
                diagnostics["model_input"] = model_input
            elif paper_report is not None:
                diagnostics["model_input"] = image
            # The main environment owns composition, including OpenCV spatial
            # operations. The Paddle worker continues to support its old CLI.
            evaluated = compose(image, diagnostics["ai_raw"], diagnostics["score"], self.policy,
                                model_input=image if model_input is None else model_input,
                                diagnostics=True, check_cancel=lambda: check_cancel(cancel))
            diagnostics.update(evaluated.diagnostics)
            diagnostics.update(border_diagnostics)
            performance["quality_composition"] = evaluated.statistics
            combined = evaluated.mask
            if color_result is not None:
                diagnostics.update({"color_result": color_result.image, "color_mask": color_result.mask,
                                    "ai_mask": evaluated.diagnostics["ai_threshold_mask"]})
                combined = np.maximum(combined, color_result.mask)
                performance["color_mask_pixels"] = int(np.count_nonzero(color_result.mask))
            if paper_report is not None:
                performance["paper_analysis"] = paper_report
                performance["paper_seconds"] = paper_seconds
                performance["actual_model_input_method"] = actual_method
                if paper_report["changed"]:
                    diagnostics["paper_preprocessed"] = prepared
                    diagnostics["paper_inference"] = inference_original
            if scaled:
                diagnostics["inference_original"] = resize_rgb(original_base, plan.width, plan.height, config.interpolation) if prepared is not original_base else inference_original
                diagnostics["combined_inference_mask"] = combined
            restore_started = time.perf_counter()
            result = resize_rgb(evaluated.image, plan.base_width, plan.base_height, config.interpolation)
            mask = resize_mask(combined, plan.base_width, plan.base_height)
            performance.update({"scale_seconds": scale_seconds,
                                "restore_seconds": time.perf_counter() - restore_started,
                                "effective_window": window, "estimated_peak_host_bytes": estimated_peak_host_bytes,
                                "base_width": plan.base_width, "base_height": plan.base_height,
                                "inference_width": plan.width, "inference_height": plan.height})
            return ErasureResult(result, mask, performance, diagnostics)


def run_worker(command, progress=None, timeout=1800, cancel=None, env=None):
    """Stream real worker events, keep diagnostic output, enforce the existing timeout."""
    messages = queue.Queue()
    tail = deque(maxlen=40)
    prefix = "KITSUNESCAN_PROGRESS "
    deadline = time.monotonic() + timeout
    check_cancel(cancel)
    with managed_worker(command, env=env) as process:
        def read_lines():
            try:
                for line in process.stdout:
                    messages.put(line)
            finally:
                messages.put(None)

        reader = threading.Thread(target=read_lines, daemon=True)
        reader.start()
        try:
            while True:
                check_cancel(cancel)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout)
                try:
                    line = messages.get(timeout=min(remaining, 0.25))
                except queue.Empty:
                    continue
                if line is None:
                    break
                if line.startswith(prefix):
                    event = json.loads(line[len(prefix):])
                    if progress:
                        progress(event["stage"], event["done"], event["total"])
                else:
                    tail.append(line)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, timeout)
            while process.poll() is None:
                check_cancel(cancel)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout)
                try:
                    process.wait(timeout=min(remaining, 0.25))
                except subprocess.TimeoutExpired:
                    continue
            check_cancel(cancel)
            if process.returncode:
                raise RuntimeError("AI inference failed: " + "".join(tail)[-3000:])
        finally:
            try:
                stop_worker(process)
            finally:
                reader.join(timeout=2)



def stop_worker(process):
    # Popen owns the process handle; psutil additionally covers venv children.
    with _worker_lock:
        identity = _active_workers.get(process)
        if process.poll() is None:
            kill_worker_tree(identity)
            if process.poll() is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
    process.wait(timeout=5)


@contextmanager
def managed_worker(command, env=None):
    with _worker_lock:
        if _stopping:
            raise RuntimeError("Application is shutting down")
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, errors="replace",
                                   bufsize=1)
        try:
            identity = psutil.Process(process.pid)
        except psutil.NoSuchProcess:
            identity = None
        _active_workers[process] = identity
    try:
        yield process
    finally:
        try:
            stop_worker(process)
        finally:
            with _worker_lock:
                _active_workers.pop(process, None)
            process.stdout.close()


def stop_active_workers():
    global _stopping
    with _worker_lock:
        _stopping = True
        active = list(_active_workers)
    for process in active:
        try:
            stop_worker(process)
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"Could not stop AI worker {process.pid}: {exc}", flush=True)
