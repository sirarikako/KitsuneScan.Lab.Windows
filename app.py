import os
import json
import math
import time
import threading
from dataclasses import replace, asdict
from copy import deepcopy
from PIL import Image
from pathlib import Path

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
import gradio as gr
import numpy as np

from lab.engines import ColorEngine
from lab.baidu import BaiduEngine
from lab.ai_engine import StraidrEngine, stop_active_workers, gpu_validated
from lab.lifecycle import cleanup_instances
from lab.experiment import preview, preview_image, run_batch, load_image
from lab.preprocess import preprocess, resize_for_processing, METHODS
from lab.recompose import preview_cached, export_cached
from lab.preferences import LabPreferences, DEFAULTS, ADVANCED_DEFAULTS, valid_value
from lab.pipeline_config import CompositionConfig, InferenceConfig
from lab.grid import plan_inference, resize_rgb, effective_window
from lab.paper import PaperConfig, EnhancementConfig, prepare_document
from lab.border_options import BorderConfig
from lab.artifact_contract import REGISTRY, BORDER_DIAGNOSTICS
from lab.preferences import BORDER_DEFAULTS
from lab.grid import MAX_ESTIMATED_BYTES

PAPER_KEYS = ("paper_mode", "android_color_guard", *asdict(EnhancementConfig()).keys())
BORDER_KEYS = tuple(BORDER_DEFAULTS)
DOCUMENT_KEYS = (*PAPER_KEYS,*BORDER_KEYS)

def paper_config(values):
    if len(values) not in (len(PAPER_KEYS),len(DOCUMENT_KEYS)):
        raise ValueError("Invalid paper parameter count")
    options = dict(zip(PAPER_KEYS[2:], values[2:len(PAPER_KEYS)]))
    for key in ("background_edge","closing_kernel","smoothing_kernel","sigma_divisor"):
        if int(options[key]) != options[key]:
            raise ValueError("Expected integer "+key)
        options[key] = int(options[key])
    edge = dict(zip((k[7:] for k in BORDER_KEYS),values[len(PAPER_KEYS):]))
    for key in ("dark_threshold","transition_pixels","max_gap","max_inset","smoothing_radius","minimum_confidence"):
        if key in edge:
            if int(edge[key]) != edge[key]:raise ValueError("Expected integer "+key)
            edge[key] = int(edge[key])
    if edge.get("minimum_confidence")==0:edge["minimum_confidence"]=None
    return PaperConfig(values[0], EnhancementConfig(**options), values[1], BorderConfig(**edge))
from lab.postprocess import COMPOSITION_DIAGNOSTICS

ADVANCED_CONTROL_COUNT = len(ADVANCED_DEFAULTS) + 1
from lab.run_progress import RunProgress, progress_html, duration

ROOT = Path(__file__).resolve().parent / "results"
BATCH_SCOPE = "__batch__"
_job_lock = threading.Lock()
_active_cancel = None


def cancel_current():
    with _job_lock:
        if _active_cancel is None:
            return "当前没有运行中的任务"
        _active_cancel.set()
    return "正在取消，已完成的页面会保留…"


def show_page(state, selected, x, y, zoom, kind):
    if not state or selected not in state["pages"]:
        return None, None, None
    return preview(Path(state["folder"]) / selected, x, y, zoom, kind)


PREPROCESS_CHOICES = [("不处理", "none"), ("光照均衡", "normalize"), ("灰度化", "gray"),
                      ("局部对比度 CLAHE", "clahe"), ("Otsu 二值化", "otsu"),
                      ("高斯自适应二值化", "adaptive"), ("Sauvola 二值化", "sauvola")]


def preview_input(files, max_edge, method, window, offset, k):
    if not files:
        return None
    try:
        image = resize_for_processing(load_image(Path(files[0])), int(max_edge))
        out = Image.fromarray(preprocess(image, method, int(window), int(offset), float(k)))
        out.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        return out
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


COLOR_METHODS = [("综合（推荐实验）", "combined"), ("HSV（旧算法）", "hsv"),
                 ("RGB 通道差值", "rgb"), ("Lab 色彩", "lab"), ("局部背景颜色校正", "local")]


def make_color_engine(colors, strength, dilation, color_method):
    if not colors:
        raise ValueError("请至少选择一种颜色")
    return ColorEngine(tuple(colors), int(strength), int(dilation), method=color_method)


def effective_methods(methods):
    if isinstance(methods, str):
        methods = [methods]
    methods = methods or ["none"]
    if any(method not in METHODS for method in methods):
        raise ValueError("请至少选择一种预处理方式")
    return [method for method in METHODS if method in methods]


def preview_stages(files, max_edge, engine_name, use_color, colors, strength, dilation,
                   color_method, methods, window, offset, k, inference_scale='1',
                   inference_interpolation='bicubic', inference_scale_window=False,
                   halo_override=0, mirror='preset', padding='preset', tile=512, preset='fast', stitch='blend', *paper_values):
    if not files or engine_name == "baidu-v2":
        return None, None, [], ""
    try:
        image = resize_for_processing(load_image(Path(files[0])), int(max_edge))
        color_mask, color_image = None, None
        status = ""
        adjusted_window = int(window)
        previews = []
        if engine_name in ("straidr", "strnet2"):
            cfg = InferenceConfig(model=engine_name, tile=int(tile), preset=preset, stitch=stitch,
                                  scale=float(inference_scale), interpolation=inference_interpolation,
                                  scale_window=inference_scale_window, halo_override=int(halo_override) or None,
                                  mirror=mirror, padding=padding)
            plan = plan_inference(image.shape[1], image.shape[0], cfg)
            paper = paper_config(paper_values) if paper_values else PaperConfig()
            estimated_peak_host_bytes = plan.estimated_peak_bytes + (50*plan.base_width*plan.base_height if paper.border.enabled else 0)
            status = f"BASE {plan.base_width}×{plan.base_height} → INFERENCE {plan.width}×{plan.height} · 主机图像内存估算 {estimated_peak_host_bytes / 1024**2:.1f} MiB（不含模型）"
            if paper.mode != "legacy" and len(effective_methods(methods))>1:
                raise ValueError("Android 纸张模式覆盖旧模型输入算法；多算法对比请选择历史模式")
            if estimated_peak_host_bytes > MAX_ESTIMATED_BYTES:
                raise ValueError("边缘诊断与推理的估算主机内存超过6 GiB，请降低尺寸")
            image, actual_method, report, edge_images = prepare_document(image, paper, effective_methods(methods)[0])
            for name, array in edge_images.items():
                raster = Image.fromarray(array)
                raster.thumbnail((1200,1200), Image.Resampling.NEAREST if REGISTRY[name].nearest else Image.Resampling.LANCZOS)
                previews.append((raster,REGISTRY[name].label+" (BASE)"))
            if report is not None:
                analysis = report["analysis"]
                status += " · " + analysis["state"] + " / " + report["actual"] + " · " + ", ".join(analysis["reasons"])
                if paper.mode != "legacy":
                    methods = actual_method
                if "border" in report:
                    edge = report["border"]
                    status += f" · 边缘清理 {edge['removed']:,} px / 保护 {edge['protected']:,} px / 阴影 {edge['shadowPixels']:,} px"
                    status += " · " + ", ".join(str(edge[k]) for k in ("borderSkip","shadowSkip") if edge.get(k))
            image = resize_rgb(image, plan.width, plan.height, cfg.interpolation)
            adjusted_window = effective_window(int(window), cfg.scale, cfg.scale_window)
        if engine_name == "opencv" or use_color:
            color = make_color_engine(colors, strength, dilation, color_method)
            detected = color.detect(image)
            if engine_name != "opencv" and paper_values and paper.android_color_guard and int(np.count_nonzero(detected))*5 > detected.size*2:
                raise ValueError("彩笔掩膜覆盖超过40%")
            count = int(np.count_nonzero(detected))
            color_mask = Image.fromarray(detected)
            color_mask.thumbnail((1600, 1600), Image.Resampling.NEAREST)
            status += f" · 彩笔候选像素：{count:,}（{count / detected.size:.3%}）"
            if count == 0:
                status += " · 未识别到彩笔，可调整灵敏度或算法"
            try:
                image = color.repair(image, detected).image
                color_image = Image.fromarray(image)
                color_image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
            except ValueError as exc:
                return color_mask, None, previews, status + " · " + str(exc)
        if engine_name != "opencv":
            labels = {value: label for label, value in PREPROCESS_CHOICES}
            for method in effective_methods(methods):
                result = Image.fromarray(preprocess(image, method, int(window), int(offset), float(k), effective_window=adjusted_window))
                result.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                previews.append((result, labels[method]))
        return color_mask, color_image, previews, status
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


def visible_settings(engine_name, use_color, device, methods, experiment_methods=None, paper_mode="legacy"):
    ai = engine_name in ("straidr", "strnet2")
    methods = set(effective_methods(methods)) | set(experiment_methods or [])
    return (gr.update(visible=ai), gr.update(visible=ai),
            gr.update(visible=engine_name == "opencv" or (ai and use_color)), gr.update(visible=ai),
            gr.update(visible=ai and device != "gpu"),
            gr.update(visible=ai and (paper_mode=="gaussian_binary" or paper_mode=="legacy" and bool(methods & {"adaptive","sauvola"}))),
            gr.update(visible=ai and (paper_mode=="gaussian_binary" or paper_mode=="legacy" and "adaptive" in methods)),
            gr.update(visible=ai and paper_mode=="legacy" and "sauvola" in methods))


def cloud_visibility(engine_name):
    return gr.update(visible=engine_name == "baidu-v2")


def selected_page(state, selected):
    if not state or selected not in state["pages"]:
        raise gr.Error("请先选择已完成的 AI 结果页")
    return Path(state["folder"]) / selected


def preview_variant(state, selected, threshold, mode, x, y, zoom):
    try:
        return preview_cached(selected_page(state, selected), float(threshold), mode, x, y, zoom)
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


def save_variant(state, selected, threshold, mode):
    try:
        return str(export_cached(selected_page(state, selected), ROOT, float(threshold), mode))
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


def progress_reporter(progress, notify=None):
    started = time.monotonic()
    tile_started = started

    def report(page, pages, stage, done, total):
        nonlocal tile_started
        if notify is not None:
            notify(page, pages, stage, done, total)
        now = time.monotonic()
        elapsed = int(now - started)
        label = f"第 {page}/{pages} 张 · "
        fraction = (page - 1) / pages
        labels = {"reading": "读取图片", "processing": "准备处理", "color": "彩笔预擦除", "cloud_encode": "准备百度上传图片", "cloud_auth": "百度鉴权",
                  "cloud_request": "百度云端处理（已提交后可能计费）", "loading": "加载 AI 模型",
                  "saving": "写入 AI 输出", "exporting": "保存图片及 Mask",
                  "page_done": "本页完成", "page_error": "本页失败",
                  "archive": "生成 ZIP", "complete": "处理结束", "cancelled": "已取消"}
        if stage == "tiles":
            if done == 0:
                tile_started = now
            fraction = (page - 1 + 0.95 * done / total) / pages
            label += f"分块 {done}/{total} ({done / total:.0%})"
            if 0 < done < total:
                remaining = int((now - tile_started) / done * (total - done))
                label += f" · 本页剩余推理约 {remaining // 60:02d}:{remaining % 60:02d}"
        else:
            label += labels.get(stage, stage)
            if stage in ("saving", "exporting"):
                fraction = (page - 1 + 0.95) / pages
            elif stage in ("page_done", "page_error"):
                fraction = min(0.99, page / pages)
            elif stage == "archive":
                fraction = 0.99
            elif stage == "complete":
                fraction = 1.0
            elif stage == "cancelled":
                fraction = min(0.99, (page - 1) / pages)
        progress(fraction, desc=f"{label} · 已耗时 {elapsed // 60:02d}:{elapsed % 60:02d}")

    return report


def process(files, engine_name, use_color, colors, strength, dilation, color_method, threshold, mode, tile, device, threads, max_edge, preset, methods, window, offset, k, stitch, x, y, zoom, kind, api_key, secret_key, cloud_edges, cloud_orient, cloud_consent, progress=gr.Progress(), *, run_progress=None, run_token=None, run_cancel=None, composition=None, inference_options=None, paper=None):
    global _active_cancel
    if not files:
        raise gr.Error("请选择图片")
    with _job_lock:
        if _active_cancel is not None:
            raise gr.Error("已有处理任务运行中")
        cancel = run_cancel if run_cancel is not None else threading.Event()
        _active_cancel = cancel
    try:
        comparison_engines = None
        paths = [Path(f) for f in files]
        if engine_name in ("straidr", "strnet2"):
            chosen = effective_methods(methods)
            if paper is not None and paper.mode != "legacy" and len(chosen)>1:
                raise ValueError("Android 纸张模式覆盖旧模型输入算法；多算法对比请选择历史模式")
            if len(paths) * len(chosen) > 20:
                raise ValueError("图片数 × 预处理方案数不能超过20")
            color = make_color_engine(colors, strength, dilation, color_method) if use_color else None
            engine = StraidrEngine(float(threshold), mode, int(tile), name=engine_name, device=device, threads=int(threads), preset=preset,
                                   preprocessing=chosen[0], window=int(window), offset=int(offset), sauvola_k=float(k), stitch=stitch, color=color, composition=composition, paper=paper or PaperConfig(), **(inference_options or {}))
            engine.python()
            pairs = [(path, engine.with_preprocessing(method)) for path in paths for method in chosen]
            paths = [path for path, _ in pairs]
            comparison_engines = [candidate for _, candidate in pairs]
        elif engine_name == "opencv":
            engine = make_color_engine(colors, strength, dilation, color_method)
        elif engine_name == "baidu-v2":
            engine = BaiduEngine(api_key or os.environ.get("BAIDU_OCR_API_KEY", ""),
                                 secret_key or os.environ.get("BAIDU_OCR_SECRET_KEY", ""),
                                 detect_edges=bool(cloud_edges), orient=bool(cloud_orient), consent=bool(cloud_consent))
        else:
            raise ValueError("Unknown engine")
        if run_progress is not None:
            items = [f"图片 {i // len(chosen) + 1}/{len(files)} · {path.name} · {dict((v, k) for k, v in PREPROCESS_CHOICES).get(candidate.preprocessing, candidate.preprocessing)}"
                     for i, (path, candidate) in enumerate(pairs)] if comparison_engines is not None else [f"图片 {i}/{len(paths)} · {path.name}" for i, path in enumerate(paths, 1)]
            run_progress.set_items(run_token, items)
        notify = (lambda *event: run_progress.report(run_token, *event)) if run_progress is not None else None
        folder, rows, archive = run_batch(paths, engine, ROOT, progress=progress_reporter(progress, notify),
                                          max_edge=int(max_edge), cancel=cancel, comparison_engines=comparison_engines)
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
    finally:
        with _job_lock:
            _active_cancel = None
    pages = [r["page"] for r in rows if r["status"] == "ok"]
    state = {"folder": str(folder), "pages": pages, "policies": {
        r["page"]: (float(r["parameters"]["threshold"]), r["parameters"]["mode"])
        for r in rows if r["status"] == "ok" and r.get("parameters", {}).get("mask_semantics") == "handwriting_mean_direct_v2"
    }}
    state["advanced_policies"] = {
        r["page"]: {k: v for k, v in asdict(CompositionConfig.from_parameters(r["parameters"])).items()
                    if k in ADVANCED_DEFAULTS}
        for r in rows if r["page"] in state["policies"]
    }
    table = [[r["page"], r["source_name"], r["status"], (r.get("performance") or {}).get("device", r.get("engine", "")),
              (r.get("parameters") or {}).get("preprocessing", ""),
              "开启" if (r.get("parameters") or {}).get("color_preerase") else "—", r.get("seconds"), (r.get("performance") or {}).get("model_load_seconds"), (r.get("performance") or {}).get("inference_seconds"),
              (r.get("performance") or {}).get("tiles"), r.get("mask_pixels"), r.get("changed_pixels"), (r.get("performance") or {}).get("api_seconds"),
              (r.get("performance") or {}).get("log_id"),
              (f"{r.get('output_width')}×{r.get('output_height')}" if r.get("output_width") else ""), r.get("error", "")] for r in rows]
    status = f"{'已取消' if any(r['status'] in ('cancelled', 'skipped') for r in rows) else '处理结束'} · 成功 {len(pages)}/{len(rows)} 页"
    if run_progress is not None:
        run_progress.mark_ready(run_token, rows)
    return state, str(archive), table, status


def process_experiment(files, engine_name, use_color, colors, strength, dilation, color_method, threshold, mode, tile, device, threads, max_edge, preset, methods, window, offset, k, stitch, x, y, zoom, kind, api_key, secret_key, cloud_edges, cloud_orient, cloud_consent, progress=gr.Progress()):
    if engine_name not in ("straidr", "strnet2"):
        raise gr.Error("多方案对比仅支持本地 AI 引擎")
    return process(files, engine_name, use_color, colors, strength, dilation, color_method, threshold, mode, tile, device, threads, max_edge, preset, methods, window, offset, k, stitch, x, y, zoom, kind, api_key, secret_key, cloud_edges, cloud_orient, cloud_consent, progress=progress)


def preview_experiment(*args):
    _, _, gallery, status = preview_stages(*args)
    return gallery, status


def workspace_policy(state, selected):
    return (state or {}).get("policies", {}).get(selected)


def page_composition(state, selected, batch_threshold=None, batch_mode=None, batch_advanced=None):
    if selected == BATCH_SCOPE or not selected:
        return CompositionConfig(batch_threshold, batch_mode, **(batch_advanced or {}))
    current = workspace_policy(state, selected)
    if current is None:
        return None
    return CompositionConfig(*current, **(state.get("advanced_policies", {}).get(selected) or {}))


def advanced_controls(policy, editable):
    values = asdict(policy or CompositionConfig())
    spatial = editable and values["mode"] != "full"
    connected = spatial and values["expansion_mode"] == "hysteresis_connected"
    residual = editable and values["residual_enabled"]
    noise = editable and values["noise_enabled"]
    def active(name):
        if name == "hard_erase_threshold":
            return editable and values["mode"] == "hybrid"
        if name == "expansion_mode":
            return spatial
        if name == "dilation_radius":
            return spatial and values["expansion_mode"] == "morphological"
        if name == "expansion_target":
            return spatial and values["mode"] == "hybrid" and values["expansion_mode"] != "none"
        if name.startswith("connected_"):
            return connected
        if name == "residual_enabled" or name == "noise_enabled" or name == "base":
            return editable
        if name.startswith("residual_"):
            return residual
        if name == "noise_max_neighbor_distance":
            return noise and values["noise_require_near_ai_erased"]
        if name.startswith("noise_"):
            return noise
        return editable
    return (*[gr.update(value=values[key], interactive=active(key)) for key in ADVANCED_DEFAULTS],
            gr.update(interactive=editable))


def comparison_pair(left, right):
    """Never overlay different grids or silently resize diagnostic pixels."""
    if left is None or right is None:
        return None, ""
    if left.size != right.size:
        return None, "两图尺寸不同，请使用并排比较（不进行强制拉伸）。"
    return (left.convert("RGB"), right.convert("RGB")), ""


def workspace_render(state, selected, reference, x, y, zoom, kind):
    if not state or selected not in state["pages"]:
        return None, None, None, None, None, ""
    path = selected_page(state, selected)
    # Reuse a displayed artifact if the same image is selected as both reference and diagnostic.
    decoded = {}

    def read(name):
        if name not in decoded:
            decoded[name] = preview_image(path, name, x, y, zoom)
        return decoded[name]

    policy = workspace_policy(state, selected)
    current_mask = None
    live_diagnostic = None
    notice = ""
    if policy is not None:
        original = read(reference)
        if original is None:
            original = read("original")
            notice = "所选基准未生成，当前显示处理前原图。"
        if kind in COMPOSITION_DIAGNOSTICS:
            result, current_mask, live_diagnostic = preview_cached(path, policy[0], policy[1], x, y, zoom,
                                                                    policy=page_composition(state, selected), diagnostic=kind)
            if live_diagnostic is None:
                notice += " 当前参数未启用该诊断。"
        elif selected in state.get("advanced_policies", {}):
            result, current_mask = preview_cached(path, policy[0], policy[1], x, y, zoom,
                                                  policy=page_composition(state, selected))
        else:
            result, current_mask = preview_cached(path, policy[0], policy[1], x, y, zoom)
    else:
        original, result = read("original"), read("result")
        if reference != "original":
            notice = "当前引擎没有本地 AI 模型输入，显示处理前原图。"
    diagnostic = live_diagnostic if policy is not None and kind in COMPOSITION_DIAGNOSTICS else read(kind)
    pair, mismatch = comparison_pair(original, result)
    if policy is not None:
        meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        grids = (meta.get("artifact_contract") or {}).get("grids", {})
        if reference in ("ai_raw", "model_input") and read(reference) is not None and grids.get("INFERENCE") != grids.get("BASE"):
            pair, mismatch = None, "推理网格与 BASE 不同；保持各自网格，仅并排比较。"
    if policy is None:
        meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        if meta.get("engine") == "baidu-v2":
            pair, mismatch = None, "云端结果可能改变文档几何，仅支持并排比较。"
    return original, result, diagnostic, current_mask, pair, " ".join(filter(None, (notice, mismatch)))

def workspace_select(state, selected, batch_threshold, batch_mode, reference, x, y, zoom, kind):
    policy = workspace_policy(state, selected)
    is_batch = selected == BATCH_SCOPE or not selected
    editable = is_batch or policy is not None
    threshold, mode = policy if policy is not None else (batch_threshold, batch_mode)
    label = ("合成参数将用于下次批量执行。" if is_batch else
             f"正在调整 {selected}（免重新推理；仅当前页）" if policy is not None else
             f"{selected} 不支持 AI 重新合成。请选择下次批量执行以编辑默认参数。")
    return (gr.update(value=mode, interactive=editable), gr.update(value=threshold, interactive=editable),
            label, gr.update(interactive=policy is not None),
            *workspace_render(state, selected, reference, x, y, zoom, kind), None)


def workspace_adjust(state, selected, batch_threshold, batch_mode, mode, threshold, reference, x, y, zoom, kind):
    if selected == BATCH_SCOPE or not selected:
        return (state, float(threshold), mode, "合成参数将用于下次批量执行。",
                None, None, None, None, None, "", None)
    if workspace_policy(state, selected) is None:
        return (state, batch_threshold, batch_mode, f"{selected} 不支持重新合成。",
                *workspace_render(state, selected, reference, x, y, zoom, kind), None)
    updated = {**state, "policies": {**state["policies"], selected: (float(threshold), mode)}}
    images = workspace_render(updated, selected, reference, x, y, zoom, kind)
    return (updated, batch_threshold, batch_mode, f"正在调整 {selected}（免重新推理；仅当前页）",
            *images, None)


def workspace_save(state, selected):
    policy = workspace_policy(state, selected)
    if policy is None:
        raise gr.Error("请选择支持重新合成的 AI 结果页")
    if selected in state.get("advanced_policies", {}):
        try:
            return str(export_cached(selected_page(state, selected), ROOT, *policy,
                                     policy=page_composition(state, selected)))
        except Exception as exc:
            raise gr.Error(str(exc)) from exc
    return save_variant(state, selected, policy[0], policy[1])


def page_key(state, page):
    if page == BATCH_SCOPE:
        return BATCH_SCOPE
    return f"{Path(state['folder']).name}/{page}"


def decode_page(state, selection):
    if selection == BATCH_SCOPE:
        return BATCH_SCOPE
    if state:
        for page in state["pages"]:
            if selection == page_key(state, page):
                return page
    return None


def scope_key(state, selected):
    return json.dumps([(state or {}).get("folder"), selected], ensure_ascii=False)


def scope_matches(state, selection, recalled):
    selected = decode_page(state, selection)
    return selected is not None and recalled == scope_key(state, selected)


def skipped(count):
    return tuple(gr.skip() for _ in range(count))


def workspace_select_ui(state, selection, batch_threshold, batch_mode, reference, x, y, zoom, kind, batch_advanced=None):
    selected = decode_page(state, selection)
    if selected is None:
        return skipped(12 if batch_advanced is None else 12 + ADVANCED_CONTROL_COUNT)
    outputs = workspace_select(state, selected, batch_threshold, batch_mode, reference, x, y, zoom, kind)
    if batch_advanced is not None:
        policy = page_composition(state, selected, batch_threshold, batch_mode, batch_advanced)
        outputs = (*outputs, *advanced_controls(policy, policy is not None))
    return (*outputs, scope_key(state, selected))


def commit_batch(pending, archive, table, status, batch_threshold, batch_mode, reference, x, y, zoom, kind, batch_advanced=None):
    pages = pending["pages"]
    selected = pages[0] if pages else BATCH_SCOPE
    key = page_key(pending, selected)
    choices = [("下次批量执行", BATCH_SCOPE)] + [(p, page_key(pending, p)) for p in pages]
    return (pending, gr.update(choices=choices, value=key), archive, table, status,
            *workspace_select_ui(pending, key, batch_threshold, batch_mode, reference, x, y, zoom, kind, batch_advanced))


def adjust_field(state, selection, recalled, batch_threshold, batch_mode, value, field, reference, x, y, zoom, kind):
    if not scope_matches(state, selection, recalled):
        return skipped(11)
    selected = decode_page(state, selection)
    current = (batch_threshold, batch_mode) if selected == BATCH_SCOPE else workspace_policy(state, selected)
    if current is None:
        return skipped(11)
    threshold, mode = current
    if field == "mode":
        if value not in ("masked", "full", "hard_erase", "hybrid"):
            return skipped(11)
        mode = value
    elif field == "threshold":
        if value is None or not 0 <= float(value) <= 1:
            return skipped(11)
        threshold = float(value)
    if (threshold, mode) == current:
        return skipped(11)
    if selected != BATCH_SCOPE:
        try:
            replace(page_composition(state, selected), threshold=threshold, mode=mode)
        except ValueError:
            return skipped(11)
    return workspace_adjust(state, selected, batch_threshold, batch_mode, mode, threshold, reference, x, y, zoom, kind)


def adjust_mode(state, selection, recalled, batch_threshold, batch_mode, value, reference, x, y, zoom, kind):
    return adjust_field(state, selection, recalled, batch_threshold, batch_mode, value, "mode", reference, x, y, zoom, kind)


def adjust_threshold(state, selection, recalled, batch_threshold, batch_mode, value, reference, x, y, zoom, kind):
    return adjust_field(state, selection, recalled, batch_threshold, batch_mode, value, "threshold", reference, x, y, zoom, kind)


def render_scoped(state, selection, recalled, reference, x, y, zoom, kind):
    if not scope_matches(state, selection, recalled):
        return skipped(6)
    return workspace_render(state, decode_page(state, selection), reference, x, y, zoom, kind)


def save_scoped(state, selection, recalled):
    if not scope_matches(state, selection, recalled):
        raise gr.Error("结果页已切换，请等待参数回显后重试")
    return workspace_save(state, decode_page(state, selection))


# Gradio 5.49.1 releases range controls on pointerup and number inputs on blur.
# Enter explicitly blurs a numeric input; range keyboard changes dispatch the same
# release event on keyup. No .change() server calls during a pointer drag.
SLIDER_KEYBOARD_JS = """
() => {
  if (window.__kitsuneSliderKeyboardInstalled) return;
  window.__kitsuneSliderKeyboardInstalled = true;
  document.addEventListener('keydown', (e) => {
    const el = e.target;
    if (e.key === 'Enter' && el instanceof HTMLInputElement &&
        el.type === 'number' && el.closest('.lab-commit-slider')) {
      e.preventDefault();
      el.blur();
    }
  });
  document.addEventListener('keyup', (e) => {
    const el = e.target;
    if (el instanceof HTMLInputElement && el.type === 'range' &&
        el.closest('.lab-commit-slider') &&
        ['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','Home','End','PageUp','PageDown'].includes(e.key)) {
      el.dispatchEvent(new PointerEvent('pointerup', {bubbles:true}));
    }
  });
}
"""


# This order also defines the UI callback output contract; batch defaults
# are server-side state, not the values currently shown for a result page.
PREFERENCE_CONTROLS = tuple(key for key in DEFAULTS if key not in ("batch_mode", "batch_threshold", "batch_advanced"))


def environment_warning(engine_name, device):
    if engine_name not in ("straidr", "strnet2"):
        return ""
    label = "STRnet2" if engine_name == "strnet2" else "STRAIDR"
    if device == "gpu" and not gpu_validated(engine_name):
        return f"⚠ {label} 的 GPU 环境未通过验证；不会自动降级，请先验证或明确选择其他设备。"
    try:
        # python() checks the installed environment, source, weight and manifest.
        # It does not run inference or download anything.
        StraidrEngine(name=engine_name, device=device).python()
    except (OSError, RuntimeError, ValueError):
        return f"⚠ {label} 模型或运行环境不可用；请先完成对应模型安装，或明确选择其他引擎/设备。"
    return ""


def preference_ui_values(values, state, selection, recalled, x, y, zoom):
    """Reset/load UI defaults without writing a result policy or clearing a batch."""
    controls = tuple(values[key] for key in PREFERENCE_CONTROLS)
    selected = decode_page(state, selection)
    if selected == BATCH_SCOPE and scope_matches(state, selection, recalled):
        mode, threshold = values["batch_mode"], values["batch_threshold"]
    else:
        mode, threshold = gr.skip(), gr.skip()
    # Change visual defaults on the current page, but keep its independent policy.
    if scope_matches(state, selection, recalled) and selected != BATCH_SCOPE:
        views = workspace_render(state, selected, values["reference"], x, y, zoom, values["kind"])
    else:
        views = skipped(6)
    return (*controls, values["batch_threshold"], values["batch_mode"], mode, threshold,
            False, *views)


def persist_preference(store, key, value):
    try:
        store.update({key: value})
        return "本地参数已自动保存"
    except (OSError, ValueError):
        return "本地参数保存失败；当前设置仍可使用，重启后可能恢复上次值。"


def adjust_with_preferences(store, field, state, selection, recalled,
                            batch_threshold, batch_mode, value, reference, x, y, zoom, kind,
                            batch_advanced=None):
    # Canonicalize number-box input with the same strict range/step rule as the store.
    if field == "mode":
        key = "batch_mode"
        if type(value) is not str or value not in ("full", "masked", "hard_erase", "hybrid"):
            return (*skipped(11), gr.skip())
        canonical = valid_value(key, value)
    elif field == "threshold":
        key = "batch_threshold"
        # Check type and bounds before normalization (valid_value falls back on invalid input).
        if type(value) not in (int, float) or not 0 <= value <= 1:
            return (*skipped(11), gr.skip())
        canonical = valid_value(key, value)
        if not math.isclose(value, canonical, abs_tol=1e-8, rel_tol=0):
            return (*skipped(11), gr.skip())
    else:
        return (*skipped(11), gr.skip())
    if scope_matches(state, selection, recalled):
        current = page_composition(state, decode_page(state, selection), batch_threshold, batch_mode, batch_advanced)
        if current is not None:
            try:
                replace(current, **{field: canonical})
            except ValueError:
                return (*skipped(11), "双阈值必须满足低阈值 ≤ 高阈值；当前参数未改变。")
    result = adjust_field(state, selection, recalled, batch_threshold, batch_mode, canonical,
                          field, reference, x, y, zoom, kind)
    # Only a successfully accepted edit of the next-batch defaults persists.
    # Current-page policy edits never modify the saved defaults.
    if selection == BATCH_SCOPE and scope_matches(state, selection, recalled):
        changed = result[2] if field == "mode" else result[1]
        if not isinstance(changed, dict):
            return (*result, persist_preference(store, key, changed))
    return (*result, gr.skip())


WORKSPACE_CSS = """
#lab-run-progress { position: sticky; top: 0; z-index: 5; background: var(--block-background-fill); }
.lab-progress-content { min-height: 120px; display: grid; gap: 3px; font-variant-numeric: tabular-nums; }
.lab-progress-content progress { width: 100%; height: 10px; }
.lab-progress-item { overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }
#lab-zoom-toolbar { overflow: visible; }
"""


def apply_advanced(store, state, selection, recalled, batch_threshold, batch_mode,
                   batch_advanced, hard, expansion, radius, target, base, reference, x, y, zoom, kind, extra=None):
    """Validate and apply one complete advanced form to its original scope."""
    if not scope_matches(state, selection, recalled):
        return skipped(9)
    selected = decode_page(state, selection)
    current = page_composition(state, selected, batch_threshold, batch_mode, batch_advanced)
    if current is None:
        return skipped(9)
    try:
        if type(radius) not in (int, float) or not math.isfinite(radius) or int(radius) != radius:
            raise ValueError("扩张半径必须是整数")
        extra = dict(extra or {})
        for key in ("connected_max_distance", "residual_max_neighbor_distance", "residual_max_component_area",
                    "noise_max_area", "noise_max_neighbor_distance"):
            if key in extra:
                value = extra[key]
                if type(value) not in (int, float) or not math.isfinite(value) or int(value) != value:
                    raise ValueError(f"{key} 必须是整数")
                extra[key] = int(value)
        candidate = replace(current, hard_erase_threshold=hard, expansion_mode=expansion,
                            dilation_radius=int(radius), expansion_target=target, base=base, **extra)
        advanced = {k: v for k, v in asdict(candidate).items() if k in ADVANCED_DEFAULTS}
        if selected == BATCH_SCOPE:
            return (state, advanced, *skipped(6), persist_preference(store, "batch_advanced", advanced))
        updated = {**state, "advanced_policies": {**state.get("advanced_policies", {}), selected: advanced}}
        images = workspace_render(updated, selected, reference, x, y, zoom, kind)
        return (updated, batch_advanced, *images, "已应用当前页高级合成参数（未重新推理）")
    except (ValueError, OSError, TypeError) as exc:
        return (*skipped(8), f"高级参数未应用：{exc}")


def reset_view(state, selection, recalled, reference, kind):
    if not scope_matches(state, selection, recalled):
        return skipped(9)
    return (1, 50, 50, *render_scoped(state, selection, recalled, reference, 50, 50, 1, kind))


class WorkspaceBlocks(gr.Blocks):
    """Finalize a publication only after Gradio 5.49.1 process_api succeeds.

    process_api awaits component postprocess_data (including file cache moves)
    after the callback returns. A browser-side success/failure chain would
    require another request and could be lost on disconnect.
    """

    def __init__(self, runs, **kwargs):
        self.runs = runs
        self.publish_callback = None
        super().__init__(**kwargs)

    @staticmethod
    def _publication_snapshot(state, outputs):
        """Gradio 5.49.1 mutates these four per-session maps during postprocessing.

        Snapshot only publication outputs, not pending data or unrelated controls.
        Component objects are replaced (not mutated) by property updates; keep
        their references. Config values are updated in place, so copy them.
        """
        ids = {block._id for block in outputs}
        return [
            (mapping, {key: clone(mapping[key]) for key in ids if key in mapping}, ids)
            for mapping, clone in (
                (state.state_data, deepcopy),
                (state._state_ttl, deepcopy),
                (state.blocks_config.blocks, lambda value: value),
                (state.config_values, deepcopy),
            )
        ]

    @staticmethod
    def _restore_publication(snapshot):
        for mapping, previous, ids in snapshot:
            for key in ids:
                if key in previous:
                    mapping[key] = previous[key]
                else:
                    mapping.pop(key, None)

    async def process_api(self, block_fn, inputs, state=None, *args, **kwargs):
        fn = self.fns[block_fn] if isinstance(block_fn, int) else block_fn
        if self.publish_callback is None or fn.fn is not self.publish_callback:
            return await super().process_api(block_fn, inputs, state, *args, **kwargs)
        token = inputs[0] if inputs else None
        if not self.runs.begin_publish(token):
            # Reject before touching session state or claiming another run.
            raise gr.Error("结果发布任务已失效或已执行")
        snapshot = []
        try:
            if state is not None:
                snapshot = self._publication_snapshot(state, fn.outputs)
            response = await super().process_api(block_fn, inputs, state, *args, **kwargs)
        except BaseException:
            try:
                self._restore_publication(snapshot)
            finally:
                self.runs.finish(token, failed=True)
            raise
        self.runs.finish(token)
        return response


def build_app(preferences_path=None):
    store = LabPreferences(preferences_path if preferences_path is not None else ROOT / "lab_preferences.json")
    defaults = store.load()
    runs = RunProgress()
    with WorkspaceBlocks(runs, analytics_enabled=False, title="KitsuneScan Lab", js=SLIDER_KEYBOARD_JS, css=WORKSPACE_CSS) as demo:
        gr.Markdown("# KitsuneScan Lab\n本地去手写验证 · AI 适用于黑笔等手写，结果必须与原图核对。")
        state = gr.State()
        pending = gr.State()
        pending_archive = gr.State()
        pending_table = gr.State()
        pending_status = gr.State()
        run_token = gr.Textbox(visible=False)
        recalled_scope = gr.Textbox(value=scope_key(None, BATCH_SCOPE), visible=False)
        batch_threshold = gr.State(defaults["batch_threshold"])
        batch_mode = gr.State(defaults["batch_mode"])
        batch_advanced = gr.State(defaults["batch_advanced"])
        with gr.Sidebar(open=True, width=380):
            with gr.Accordion("01 图片与模型", open=True):
                files = gr.File(label="选择图片（最多 20 张）", file_count="multiple", file_types=["image"], type="filepath")
                engine_name = gr.Radio([("AI STRAIDR", "straidr"), ("AI STRnet2（需安装第二模型）", "strnet2"), ("OpenCV 红蓝笔", "opencv"), ("百度文档去手写 V2（联网）", "baidu-v2")], value=defaults["engine_name"], label="处理引擎")
            with gr.Accordion("02 图像尺寸", open=False):
                max_edge = gr.Radio([("原始分辨率", 0), ("高清 2400", 2400), ("标准 1600", 1600), ("快速 1200", 1200)],
                                    value=defaults["max_edge"], label="处理最长边（缩小会降低输出分辨率）")
            with gr.Column(visible=defaults["engine_name"] == "baidu-v2") as cloud_settings:
                gr.Markdown("百度云端处理：每页一次请求，可能消耗额度或产生费用。仅点击执行且确认授权后上传；不使用本地 AI / OpenCV 参数。")
                with gr.Row():
                    api_key = gr.Textbox(label="百度 OCR 应用 API Key（可用环境变量）", type="password")
                    secret_key = gr.Textbox(label="百度 OCR 应用 Secret Key（可用环境变量）", type="password")
                with gr.Row():
                    cloud_edges = gr.Checkbox(value=defaults["cloud_edges"], label="百度自动去除文档边缘（可能改变尺寸）")
                    cloud_orient = gr.Checkbox(value=defaults["cloud_orient"], label="百度方向转正")
                cloud_consent = gr.Checkbox(value=False, label="确认将所选图片上传百度，了解可能扣费")
                gr.Markdown("图片超过接口限制时自动压缩或缩小，保留实际上传图和原生返回尺寸。百度不返回手写 Mask。取消不会撤销已发送的请求或费用。")
            with gr.Accordion("03 图像预处理", open=True, visible=defaults["engine_name"] != "baidu-v2") as preprocess_group:
                with gr.Column(visible=defaults["engine_name"] in ("straidr", "strnet2")) as pipeline_settings:
                    use_color = gr.Checkbox(value=defaults["use_color"], label="AI 前先使用 OpenCV 擦除红蓝笔（可选）")
                    gr.Markdown("历史模式保留原流程；Android 纸张模式在缩放前分析/增强，随后彩笔擦除、可选高斯二值化。")
                    with gr.Accordion("Android 纸张预处理", open=False):
                        paper_fields = [
                            gr.Radio([("Windows 历史模式","legacy"),("自动判断","auto"),("不处理","none"),("保色白底","color_enhancement"),("高斯二值化","gaussian_binary")],value=defaults["paper_mode"],label="纸张模式"),
                            gr.Checkbox(value=defaults["android_color_guard"],label="Android 彩笔安全限制（所有方法最多40%）")]
                        gr.Markdown("非历史模式覆盖下方旧模型输入算法。高斯模式使用共享窗口、偏移；自动判断不确定时跳过增强。")
                        for key,lo,hi,step,label in (
                            ("background_edge",160,640,1,"背景估计最长边"),
                            ("closing_kernel",3,41,2,"闭运算核"),
                            ("smoothing_kernel",3,51,2,"背景平滑核")):
                            paper_fields.append(gr.Slider(lo,hi,step=step,value=defaults[key],label=label,elem_classes=["lab-commit-slider"]))
                        paper_fields.append(gr.Checkbox(value=defaults["sharpen"],label="锐化"))
                        for key,lo,hi,step,label in (
                            ("minimum_sigma",.3,2,.01,"最小 sigma"),("sigma_divisor",800,3200,1,"sigma 分母"),
                            ("amount",0,1.5,.01,"锐化量"),("black_clip",0,.4,.01,"黑点"),
                            ("white_clip",.7,1,.01,"白点"),("gamma",.5,3,.01,"Gamma")):
                            paper_fields.append(gr.Slider(lo,hi,step=step,value=defaults[key],label=label,elem_classes=["lab-commit-slider"]))
                    with gr.Accordion("W5 边缘清理与阴影补偿", open=False):
                        border_fields = {}
                        edge_labels = {
                            "remove_border":"去除边缘背景/黑边", "compensate_shadow":"阴影补偿", "strength":"清理强度",
                            "search_percent":"V1/V2 搜索宽度 (%)","dark_threshold":"暗边阈值","transition_pixels":"过渡像素（千像素短边）",
                            "protect_strokes":"保护笔画","protect_color":"保护彩色内容","connected":"V1 连通边缘",
                            "profile_enabled":"V2 边缘轮廓","adaptive_luma":"V2 自适应亮度","max_gap":"V2 最大间隙",
                            "max_inset":"V2 最大内移","smoothing_radius":"V2 平滑半径","minimum_confidence":"V2 最低置信度（0=随强度）",
                            "boundary_enabled":"V3 动态纸边","max_search_percent":"V3 最大搜索宽度 (%)",
                            "cleanup_residual":"V3 白底残留清理","diagnose_noise":"边缘噪点诊断（不实际擦除）"}
                        for key,value in BORDER_DEFAULTS.items():
                            field=key[7:]
                            label=edge_labels[field]
                            if type(value) is bool:
                                component=gr.Checkbox(value=defaults[key],label=label)
                            elif field=="strength":
                                component=gr.Radio([("保守","conservative"),("平衡","balanced"),("强","strong")],value=defaults[key],label=label)
                            elif field=="minimum_confidence":
                                component=gr.Dropdown([("跟随强度",0),*[(str(i),i) for i in range(55,96)]],value=defaults[key],label=label)
                            else:
                                limits={"search_percent":(.5,5,.1),"max_search_percent":(2,8,.1),"dark_threshold":(30,200,1),
                                        "transition_pixels":(1,10,1),"max_gap":(0,16,1),"max_inset":(0,8,1),"smoothing_radius":(1,12,1)}
                                lo,hi,step=limits[field]
                                component=gr.Number(value=defaults[key],minimum=lo,maximum=hi,step=step,label=label)
                            border_fields[key]=component
                        gr.Markdown("V1/V2/V3 可独立组合。先在预览观察保护掩膜、候选与实际清理；噪点仅诊断。")
                    document_fields = [*paper_fields,*border_fields.values()]
                with gr.Column(visible=defaults["engine_name"] == "opencv" or (defaults["engine_name"] in ("straidr", "strnet2") and defaults["use_color"])) as color_settings:
                    with gr.Row():
                        colors = gr.CheckboxGroup([("红笔", "red"), ("蓝笔", "blue")], value=defaults["colors"], label="擦除颜色")
                        color_method = gr.Radio(COLOR_METHODS, value=defaults["color_method"], label="颜色识别方式")
                    with gr.Row():
                        strength = gr.Slider(0, 100, value=defaults["strength"], step=1, label="识别灵敏度", elem_classes=["lab-commit-slider"])
                        dilation = gr.Slider(0, 3, value=defaults["dilation"], step=1, label="Mask 扩张（像素）", elem_classes=["lab-commit-slider"])
                with gr.Accordion("文档预处理", open=True, visible=defaults["engine_name"] in ("straidr", "strnet2")) as preprocess_settings:
                    methods = gr.Dropdown(PREPROCESS_CHOICES, value=defaults["methods"], label="普通处理的预处理算法")
                    gr.Markdown("多算法对照请使用实验测试；两者共享窗口、偏移和 k。")
                    with gr.Row():
                        window = gr.Slider(11, 151, step=2, value=defaults["window"], label="局部窗口（自适应 / Sauvola）", visible=defaults['engine_name'] in ('straidr', 'strnet2') and (defaults["paper_mode"] == "gaussian_binary" or any(m in (defaults['methods'], *defaults['experiment_methods']) for m in ('adaptive', 'sauvola'))), elem_classes=["lab-commit-slider"])
                        offset = gr.Slider(0, 30, step=1, value=defaults["offset"], label="自适应阈值偏移", visible=defaults['engine_name'] in ('straidr', 'strnet2') and (defaults["paper_mode"] == "gaussian_binary" or 'adaptive' in (defaults['methods'], *defaults['experiment_methods'])), elem_classes=["lab-commit-slider"])
                        k = gr.Slider(0, 0.5, step=0.05, value=defaults["k"], label="Sauvola k", visible=defaults['engine_name'] in ('straidr', 'strnet2') and ('sauvola' in (defaults['methods'], *defaults['experiment_methods'])), elem_classes=["lab-commit-slider"])
            with gr.Accordion("04 AI 推理", open=False, visible=defaults["engine_name"] in ("straidr", "strnet2")) as ai_settings:
                tile = gr.Radio([("256（低内存）", 256), ("512", 512), ("768（实验）", 768), ("1024（实验）", 1024)], value=defaults["tile"], label="AI 分块")
                preset = gr.Radio([("快速（单次推理）", "fast"), ("上游风格（镜像填充＋水平翻转）", "upstream")],
                                  value=defaults["preset"], label="AI 推理方式")
                stitch = gr.Radio([("加权融合（默认）", "blend"), ("中心直接拼接", "crop"), ("Android rc5 固定边缘融合", "android_blend"), ("浮点后量化实验", "float_blend")], value=defaults["stitch"], label="分块拼接")
                inference_scale = gr.Radio(["1", "1.5", "2", "2.5"], value=defaults["inference_scale"], label="推理倍率（输出仍回到 BASE）")
                inference_interpolation = gr.Radio(["bicubic", "lanczos4"], value=defaults["inference_interpolation"], label="推理缩放及输出恢复插值")
                inference_scale_window = gr.Checkbox(value=defaults["inference_scale_window"], label="随倍率放大二值化窗口")
                halo_override = gr.Dropdown([("跟随预设", 0), 64, 96, 106, 128, 192], value=defaults["halo_override"], label="Halo（必须小于 tile / 2）")
                mirror = gr.Radio([("跟随预设", "preset"), ("关闭", "none"), ("水平翻转", "horizontal_flip")], value=defaults["mirror"], label="镜像增强")
                padding = gr.Radio([("跟随预设", "preset"), ("边缘复制", "edge"), ("镜像", "reflect")], value=defaults["padding"], label="边缘填充")
            with gr.Accordion("05 运行环境", open=False, visible=defaults["engine_name"] in ("straidr", "strnet2")) as runtime_settings:
                device = gr.Radio([("自动（已验证 GPU 优先）", "auto"), ("CPU", "cpu"), ("CUDA GPU", "gpu")],
                                  value=defaults["device"], label="AI 推理设备")
                threads = gr.Dropdown([("自动（最多 8 物理核心）", 0)] + [(str(n), n) for n in (1, 2, 4, 6, 8, 12, 16, 20)],
                                      value=defaults["threads"], label="CPU 计算线程（GPU 忽略）", visible=defaults["device"] != "gpu")
            preference_notice = gr.Markdown("本地参数自动记忆；不保存凭证、授权或图片路径。")
            environment_notice = gr.Markdown(environment_warning(defaults["engine_name"], defaults["device"]))
            reset_preferences = gr.Button("恢复默认参数")
            with gr.Row():
                execute = gr.Button("执行处理", variant="primary", elem_id="lab-execute")
                cancel_button = gr.Button("取消当前处理", variant="stop", interactive=False, elem_id="lab-cancel")
        status = gr.Textbox(label="上次发布结果", interactive=False)
        live_progress = gr.HTML(progress_html(runs.snapshot()), elem_id="lab-run-progress")
        ticker = gr.Timer(0.4)
        with gr.Tabs():
            with gr.Tab("结果比较"):
                page = gr.Dropdown(choices=[("下次批量执行", BATCH_SCOPE)], value=BATCH_SCOPE, label="合成作用对象", interactive=True)
                with gr.Group(elem_id="lab-zoom-toolbar"):
                    gr.Markdown("### 结果比较工具栏 · 查看倍率（不改变输出尺寸）")
                    with gr.Row():
                        zoom = gr.Slider(1, 8, value=1, step=1, label="同步缩放倍率（倍）", elem_id="lab-view-zoom", elem_classes=["lab-commit-slider"], min_width=200)
                        reset_zoom = gr.Button("恢复全图", min_width=100, scale=0, elem_id="lab-reset-zoom")
                    with gr.Row():
                        x = gr.Slider(0, 100, value=50, label="中心 X (%)", elem_id="lab-view-x", elem_classes=["lab-commit-slider"], min_width=160)
                        y = gr.Slider(0, 100, value=50, label="中心 Y (%)", elem_id="lab-view-y", elem_classes=["lab-commit-slider"], min_width=160)
                reference = gr.Radio([("模型输入（如有）", "model_input"), ("处理前原图", "original"), ("AI 原始输出（如有）", "ai_raw")], value=defaults["reference"], label="比较基准")
                comparison_mode = gr.Radio([("并排比较", "side"), ("滑杆比较", "wipe")], value=defaults["comparison_mode"], label="查看方式")
                with gr.Row(visible=defaults["comparison_mode"] == "side") as side_views:
                    original = gr.Image(label="比较基准", interactive=False, format="png", height=560)
                    result = gr.Image(label="当前合成结果 / 处理结果", interactive=False, format="png", height=560)
                wipe = gr.ImageSlider(label="比较基准 / 当前结果", interactive=False, format="png", visible=defaults["comparison_mode"] == "wipe", max_height=700)
                comparison_notice = gr.Markdown("")
                with gr.Group():
                    scope_label = gr.Markdown("合成参数将用于下次批量执行。")
                    mode = gr.Radio([("仅模型识别区域（保护模式）", "masked"), ("完整模型输出", "full"), ("强制擦白", "hard_erase"), ("混合双阈值", "hybrid")], value=defaults["batch_mode"], label="AI 输出模式")
                    threshold = gr.Slider(0, 1, value=defaults["batch_threshold"], step=0.05, label="手写分数阈值（非概率；FULL 仅影响诊断 Mask）", elem_classes=["lab-commit-slider"])
                    with gr.Accordion("高级合成参数（应用到当前作用对象）", open=False):
                        advanced = defaults["batch_advanced"]
                        hard = gr.Number(value=advanced["hard_erase_threshold"], minimum=0, maximum=1,
                                         label="强制擦白高阈值（HYBRID）", interactive=defaults["batch_mode"] == "hybrid")
                        expansion = gr.Radio([("无", "none"), ("椭圆核扩张", "morphological"), ("连通迟滞扩张", "hysteresis_connected")],
                                             value=advanced["expansion_mode"], label="AI 掩膜扩张",
                                             interactive=defaults["batch_mode"] != "full")
                        radius = gr.Number(value=advanced["dilation_radius"], precision=0, minimum=0, maximum=8,
                                           label="扩张半径（推理像素；椭圆模式）", interactive=defaults["batch_mode"] != "full")
                        target = gr.Radio([("仅修复", "replacement_only"), ("仅擦白", "hard_erase_only"), ("两者", "both")],
                                          value=advanced["expansion_target"], label="混合模式扩张目标",
                                          interactive=defaults["batch_mode"] == "hybrid")
                        base = gr.Radio([("Windows 历史底图", "legacy"), ("实际模型输入（Android 等价底图）", "model_input")],
                                        value=advanced["base"], label="合成底图")
                        p2_fields = {}
                        def number(key, label, low, high, integer=False):
                            return gr.Number(value=advanced[key], minimum=low, maximum=high,
                                             precision=0 if integer else None, label=label)
                        with gr.Accordion("P2 连通扩张", open=False):
                            p2_fields["connected_seed_threshold"] = number("connected_seed_threshold", "种子阈值", 0, 1)
                            p2_fields["connected_candidate_threshold"] = number("connected_candidate_threshold", "候选阈值", 0, 1)
                            p2_fields["connected_max_distance"] = number("connected_max_distance", "最大路径距离（推理像素）", 1, 12, True)
                            p2_fields["connected_restrict_near_original_ink"] = gr.Checkbox(value=advanced["connected_restrict_near_original_ink"], label="限制于原始模型输入墨迹邻域")
                        with gr.Accordion("P2 残留笔画清理", open=False):
                            p2_fields["residual_enabled"] = gr.Checkbox(value=advanced["residual_enabled"], label="启用残留清理")
                            p2_fields["residual_min_candidate_score"] = number("residual_min_candidate_score", "残留候选分数", 0, 1)
                            p2_fields["residual_max_neighbor_distance"] = number("residual_max_neighbor_distance", "AI 擦除邻域距离", 1, 12, True)
                            p2_fields["residual_max_component_area"] = number("residual_max_component_area", "残留最大连通域面积", 1, 5000, True)
                            p2_fields["residual_min_score_pixel_ratio"] = number("residual_min_score_pixel_ratio", "最小候选分数像素比例", 0, 1)
                        with gr.Accordion("P2 孤立噪点清理", open=False):
                            p2_fields["noise_enabled"] = gr.Checkbox(value=advanced["noise_enabled"], label="启用噪点清理")
                            p2_fields["noise_max_area"] = number("noise_max_area", "噪点最大面积", 1, 200, True)
                            p2_fields["noise_min_score_evidence"] = number("noise_min_score_evidence", "最小平均分数证据", 0, 1)
                            p2_fields["noise_require_near_ai_erased"] = gr.Checkbox(value=advanced["noise_require_near_ai_erased"], label="必须邻近 AI 原始擦除")
                            p2_fields["noise_max_neighbor_distance"] = number("noise_max_neighbor_distance", "噪点邻域距离", 1, 12, True)
                        advanced_apply = gr.Button("应用高级参数")
                        gr.Markdown("先选择输出模式；高级参数点击应用后生效。FULL 忽略底图和扩张，但可独立执行 P2 残留/噪点清理；单一修复/擦白模式忽略扩张目标。")
                    variant_save = gr.Button("另存当前页 ZIP（不覆盖旧结果）", interactive=False)
                    variant_zip = gr.File(label="重新合成 ZIP", interactive=False)
                archive = gr.File(label="下载初始批量结果 ZIP（不含后续单页合成）", interactive=False)
                with gr.Accordion("诊断图与掩膜", open=False):
                    kind = gr.Radio([("合计识别 Mask", "mask"), ("实际修改 Mask", "changed"), ("识别分数灰度图", "score"), ("完整 AI 原始输出", "ai_raw"), ("推理网格原图", "inference_original"), ("纸张增强 BASE", "paper_preprocessed"), ("纸张增强 INFERENCE", "paper_inference"), ("推理网格合计 Mask", "combined_inference_mask"), ("预处理后的模型输入", "model_input"), ("彩笔 Mask", "color_mask"), ("彩笔擦除结果", "color_result"), ("AI 独立 Mask", "ai_mask"), ("百度实际上传图", "api_input"),
                                     ("P1 阈值掩膜", "ai_threshold_mask"), ("有效修复掩膜", "ai_replacement_mask"),
                                     ("有效擦白掩膜", "ai_hard_erase_mask"), ("扩张掩膜", "ai_expanded_mask"),
                                     ("实际擦除墨迹", "actual_erased_mask"), ("新增墨迹", "added_ink_mask"),
                                     ("当前推理网格合成", "composed_inference"), ("当前残留清理掩膜", "residual_cleanup_mask"),
                                     ("当前噪点清理掩膜", "noise_cleanup_mask"), *[(REGISTRY[name].label,name) for name in BORDER_DIAGNOSTICS]], value=defaults["kind"], label="运行诊断（P1/P2 随当前合成改变，其余为初始结果）")
                    with gr.Row():
                        mask = gr.Image(label="所选诊断图", interactive=False, format="png")
                        current_mask = gr.Image(label="当前合成 Mask（合计识别）", interactive=False, format="png")
            with gr.Tab("预处理预览"):
                preview_btn = gr.Button("刷新预览（无需 AI）")
                color_status = gr.Textbox(label="颜色识别统计", interactive=False)
                with gr.Row():
                    color_preview = gr.Image(label="彩笔擦除预览", interactive=False, format="png")
                    color_mask = gr.Image(label="彩笔 Mask 预览", interactive=False, format="png")
                input_preview = gr.Gallery(label="首张图片各方案模型输入预览", columns=3, object_fit="contain", format="png")
            with gr.Tab("实验测试"):
                with gr.Group(visible=defaults["engine_name"] in ("straidr", "strnet2")) as experiment_settings:
                    gr.Markdown("### 多预处理方案对比\n每张图片按所选算法分别推理；图片数 × 方案数不超过20。使用下次批量执行的合成参数及侧栏共享配置。")
                    experiment_methods = gr.CheckboxGroup(PREPROCESS_CHOICES, value=defaults["experiment_methods"], label="实验预处理方案")
                    with gr.Row():
                        experiment_preview = gr.Button("预览各方案（无需 AI）")
                        experiment_execute = gr.Button("开始多方案对比", variant="primary", elem_id="lab-experiment-execute")
                    experiment_gallery = gr.Gallery(label="首张图片各实验方案模型输入", columns=3, object_fit="contain", format="png")
                    experiment_status = gr.Textbox(label="实验预览状态", interactive=False)
                table = gr.Dataframe(headers=["页", "文件名", "状态", "设备", "预处理", "彩笔预擦除", "总耗时(s)", "加载(s)", "分块推理(s)", "分块数", "识别像素", "修改像素", "云端请求(s)", "百度 log_id", "输出尺寸", "错误"], interactive=False)
            with gr.Tab("运行诊断"):
                gr.Markdown("GPU 环境：" + ("已通过安装验证" if gpu_validated() else "未验证，请运行 setup_ai_gpu.bat；自动模式使用 CPU"))
                gr.Markdown("STRnet2 GPU：" + ("已验证" if gpu_validated("strnet2") else "未验证，运行 setup_strnet2.bat"))
        process_inputs = [files, engine_name, use_color, colors, strength, dilation, color_method, batch_threshold, batch_mode, tile, device, threads, max_edge, preset, methods, window, offset, k, stitch, x, y, zoom, kind, api_key, secret_key, cloud_edges, cloud_orient, cloud_consent, batch_advanced, inference_scale, inference_interpolation, inference_scale_window, halo_override, mirror, padding, *document_fields]
        process_outputs = [pending, pending_archive, pending_table, pending_status]
        def progress_view():
            snapshot = runs.snapshot()
            return (progress_html(snapshot), gr.update(interactive=not snapshot["active"]),
                    gr.update(interactive=not snapshot["active"]),
                    gr.update(interactive=snapshot["cancelable"]))

        progress_outputs = [live_progress, execute, experiment_execute, cancel_button]

        def reserve_run():
            try:
                return runs.reserve()
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc

        def execute_run(token, *args):
            # A duplicate or stale chained event must not finish the legitimate run.
            try:
                cancel = runs.claim(token)
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            try:
                paper = paper_config(args[-len(DOCUMENT_KEYS):])
                args = args[:-len(DOCUMENT_KEYS)]
                options = args[-7]
                policy = CompositionConfig(args[7], args[8], **options) if args[1] in ("straidr", "strnet2") else None
                scale, interpolation, scale_window, halo, mirror_value, padding_value = args[-6:]
                inference_options = dict(scale=float(scale), interpolation=interpolation,
                                         scale_window=scale_window, halo_override=int(halo) or None,
                                         mirror=mirror_value, padding=padding_value)
                return process(*args[:-7], progress=lambda *a, **kw: None,
                               run_progress=runs, run_token=token, run_cancel=cancel, composition=policy,
                               inference_options=inference_options, paper=paper)
            except Exception:
                runs.finish(token, failed=True)
                raise

        def execute_experiment(token, *args):
            if args[1] not in ("straidr", "strnet2"):
                try:
                    runs.claim(token)
                except ValueError as exc:
                    raise gr.Error(str(exc)) from exc
                runs.finish(token, failed=True)
                raise gr.Error("多方案对比仅支持本地 AI 引擎")
            return execute_run(token, *args)

        def request_cancel():
            runs.request_cancel()

        ticker.tick(progress_view, outputs=progress_outputs, queue=False, show_progress="hidden")
        demo.load(progress_view, outputs=progress_outputs, queue=False, show_progress="hidden")
        start = execute.click(reserve_run, outputs=run_token, queue=False, show_progress="hidden")
        experiment_start = experiment_execute.click(reserve_run, outputs=run_token, queue=False, show_progress="hidden")
        execution = start.success(execute_run, [run_token, *process_inputs], process_outputs,
                                  concurrency_limit=1, show_progress="hidden", concurrency_id="process")
        experiment_inputs = [experiment_methods if control is methods else control for control in process_inputs]
        experiment_execution = experiment_start.success(execute_experiment, [run_token, *experiment_inputs], process_outputs,
                                                        concurrency_limit=1, show_progress="hidden", concurrency_id="process")
        engine_name.change(cloud_visibility, engine_name, cloud_settings, queue=False)
        engine_name.change(lambda name: gr.update(visible=name != "baidu-v2"), engine_name, preprocess_group, queue=False)
        engine_name.change(lambda: False, None, cloud_consent, queue=False)
        settings_inputs = [engine_name, use_color, device, methods, experiment_methods, paper_fields[0]]
        settings_outputs = [ai_settings, pipeline_settings, color_settings, preprocess_settings, threads, window, offset, k]
        for control in settings_inputs:
            control.change(visible_settings, settings_inputs, settings_outputs, queue=False)
        engine_name.change(lambda name: gr.update(visible=name in ("straidr", "strnet2")), engine_name, runtime_settings, queue=False)
        engine_name.change(lambda name: gr.update(visible=name in ("straidr", "strnet2")), engine_name, experiment_settings, queue=False)
        # Empty experiment selection resets to the explicit no-preprocessing baseline.
        experiment_methods.input(lambda chosen: chosen or ["none"], experiment_methods, experiment_methods, queue=False)
        inputs = [files, max_edge, engine_name, use_color, colors, strength, dilation, color_method, methods, window, offset, k, inference_scale, inference_interpolation, inference_scale_window, halo_override, mirror, padding, tile, preset, stitch, *document_fields]
        outputs = [color_mask, color_preview, input_preview, color_status]
        preview_btn.click(preview_stages, inputs, outputs, queue=False)
        experiment_preview.click(preview_experiment, [experiment_methods if control is methods else control for control in inputs], [experiment_gallery, experiment_status], queue=False)
        for control in (files, max_edge, engine_name, use_color, colors, color_method, methods, inference_scale, inference_interpolation, inference_scale_window, halo_override, mirror, padding, tile, preset, stitch, paper_fields[0], paper_fields[1], paper_fields[5], *border_fields.values()):
            control.change(preview_stages, inputs, outputs, queue=False)
        for control in (window, offset, k, strength, dilation, *[c for i,c in enumerate(paper_fields) if i not in (0,1,5)]):
            control.release(preview_stages, inputs, outputs, queue=False)
        comparison_mode.change(lambda value: (gr.update(visible=value == "side"), gr.update(visible=value == "wipe")),
                              comparison_mode, [side_views, wipe], concurrency_id="workspace", show_progress="hidden")
        advanced_outputs = [hard, expansion, radius, target, base, *p2_fields.values(), advanced_apply]
        workspace_inputs = [state, page, batch_threshold, batch_mode, reference, x, y, zoom, kind, batch_advanced]
        workspace_outputs = [mode, threshold, scope_label, variant_save, original, result, mask, current_mask, wipe, comparison_notice, variant_zip, *advanced_outputs, recalled_scope]
        # Heavy inference produces pending data; only the serial workspace queue publishes a new batch.
        commit_inputs = [pending, pending_archive, pending_table, pending_status, batch_threshold, batch_mode, reference, x, y, zoom, kind, batch_advanced]
        commit_outputs = [state, page, archive, table, status, *workspace_outputs]
        def publish_run(token, *args):
            return commit_batch(*args)

        demo.publish_callback = publish_run
        execution.success(publish_run, [run_token, *commit_inputs], commit_outputs, concurrency_id="workspace")
        experiment_execution.success(publish_run, [run_token, *commit_inputs], commit_outputs, concurrency_id="workspace")
        page.input(workspace_select_ui, workspace_inputs, workspace_outputs, concurrency_id="workspace", trigger_mode="multiple")
        # The hidden textbox travels with the browser event, unlike server-side gr.State.
        policy_prefix = [state, page, recalled_scope, batch_threshold, batch_mode]
        view_inputs = [reference, x, y, zoom, kind]
        policy_outputs = [state, batch_threshold, batch_mode, scope_label, original, result, mask, current_mask, wipe, comparison_notice, variant_zip]
        def persisted(field, *args):
            output = adjust_with_preferences(store, field, *args)
            state_value, selection, recalled, low, output_mode, value, *rest = args
            options = rest[-1]
            if not scope_matches(state_value, selection, recalled):
                return (*output, *skipped(2 + ADVANCED_CONTROL_COUNT))
            selected = decode_page(state_value, selection)
            if isinstance(output[0], dict) and "__type__" not in output[0]:
                state_value = output[0]
            if not isinstance(output[1], dict):
                low = output[1]
            if not isinstance(output[2], dict):
                output_mode = output[2]
            policy = page_composition(state_value, selected, low, output_mode, options)
            if policy is None:
                return (*output, *skipped(2 + ADVANCED_CONTROL_COUNT))
            return (*output, gr.update(value=policy.mode), gr.update(value=policy.threshold),
                    *advanced_controls(policy, True))

        def persisted_mode(*args):
            return persisted("mode", *args)

        def persisted_threshold(*args):
            return persisted("threshold", *args)

        mode.input(persisted_mode, [*policy_prefix, mode, *view_inputs, batch_advanced],
                   [*policy_outputs, preference_notice, mode, threshold, *advanced_outputs], concurrency_id="workspace", trigger_mode="multiple")
        threshold.release(persisted_threshold, [*policy_prefix, threshold, *view_inputs, batch_advanced],
                          [*policy_outputs, preference_notice, mode, threshold, *advanced_outputs], concurrency_id="workspace", trigger_mode="multiple")
        def apply_scoped_advanced(*args):
            standard, extra = args[:11], args[11:11 + len(p2_fields)]
            views = args[11 + len(p2_fields):]
            values = apply_advanced(store, *standard, *views, extra=dict(zip(p2_fields, extra)))
            return (*values, gr.skip() if isinstance(values[0], dict) and "__type__" in values[0] else None)

        conditional = [radius, target, *[c for k, c in p2_fields.items()
                       if k.startswith("connected_") or k.startswith("residual_") and k != "residual_enabled"
                       or k.startswith("noise_") and k != "noise_enabled"]]
        def draft_interactivity(state, selection, recalled, mode_value, exp, res, noise, require_near):
            if not scope_matches(state, selection, recalled):
                return skipped(len(conditional))
            selected = decode_page(state, selection)
            editable = selected == BATCH_SCOPE or workspace_policy(state, selected) is not None
            spatial = editable and mode_value != "full"
            return (gr.update(interactive=spatial and exp == "morphological"),
                    gr.update(interactive=spatial and mode_value == "hybrid" and exp != "none"),
                    *[gr.update(interactive=spatial and exp == "hysteresis_connected") for _ in range(4)],
                    *[gr.update(interactive=editable and res) for _ in range(4)],
                    *[gr.update(interactive=editable and noise) for _ in range(3)],
                    gr.update(interactive=editable and noise and require_near))
        for control in (expansion, p2_fields["residual_enabled"], p2_fields["noise_enabled"], p2_fields["noise_require_near_ai_erased"]):
            control.input(draft_interactivity, [state, page, recalled_scope, mode, expansion, p2_fields["residual_enabled"],
                                                p2_fields["noise_enabled"], p2_fields["noise_require_near_ai_erased"]],
                          conditional, concurrency_id="workspace", trigger_mode="multiple")
        advanced_apply.click(apply_scoped_advanced, [*policy_prefix, batch_advanced, hard, expansion, radius, target, base, *p2_fields.values(), *view_inputs],
                             [state, batch_advanced, original, result, mask, current_mask, wipe, comparison_notice, preference_notice, variant_zip],
                             concurrency_id="workspace", trigger_mode="multiple")
        variant_save.click(save_scoped, [state, page, recalled_scope], variant_zip, concurrency_id="workspace")
        cancel_button.click(request_cancel, queue=False, show_progress="hidden")
        reset_zoom.click(reset_view, [state, page, recalled_scope, reference, kind],
                         [zoom, x, y, original, result, mask, current_mask, wipe, comparison_notice],
                         concurrency_id="workspace", show_progress="hidden")
        for control in (reference, kind):
            control.input(render_scoped, [state, page, recalled_scope, *view_inputs], [original, result, mask, current_mask, wipe, comparison_notice], concurrency_id="workspace")
        for control in (x, y, zoom):
            control.release(render_scoped, [state, page, recalled_scope, *view_inputs], [original, result, mask, current_mask, wipe, comparison_notice], concurrency_id="workspace", trigger_mode="always_last")
        preference_components = dict(zip(PREFERENCE_CONTROLS, [
            engine_name, max_edge, use_color, colors, color_method, strength, dilation, methods, experiment_methods, window, offset, k, tile, preset, stitch, inference_scale, inference_interpolation, inference_scale_window, halo_override, mirror, padding, device, threads, cloud_edges, cloud_orient, *document_fields, reference, comparison_mode, kind
        ]))
        def save_field(key):
            def save(value):
                return persist_preference(store, key, value)
            return save

        for key, component in preference_components.items():
            event = component.release if key in ("strength", "dilation", "window", "offset", "k") or key in PAPER_KEYS[2:] and key != "sharpen" else component.input
            event(save_field(key), component, preference_notice, concurrency_id="workspace", trigger_mode="multiple")
        for control in (engine_name, device):
            control.change(environment_warning, [engine_name, device], environment_notice, queue=False)

        # Browser reload also reads the latest disk preferences (not the values
        # captured when the Gradio server first built its components).
        pref_inputs = [state, page, recalled_scope, x, y, zoom]
        pref_outputs = [*preference_components.values(), batch_threshold, batch_mode,
                        mode, threshold, cloud_consent, original, result, mask,
                        current_mask, wipe, comparison_notice, preference_notice, batch_advanced, *advanced_outputs]

        def pref_advanced(values, state, selection, recalled, x, y, zoom):
            selected = decode_page(state, selection)
            if not scope_matches(state, selection, recalled) or selected != BATCH_SCOPE:
                return (values["batch_advanced"], *skipped(ADVANCED_CONTROL_COUNT))
            policy = page_composition(state, selected, values["batch_threshold"], values["batch_mode"], values["batch_advanced"])
            return (values["batch_advanced"], *advanced_controls(policy, True))

        def load_preferences(*args):
            values = store.load()
            return (*preference_ui_values(values, *args), "已读取本地参数；云端上传授权未保存。", *pref_advanced(values, *args))

        def reset_all_preferences(*args):
            try:
                values = store.reset()
                message = "已恢复默认参数；历史结果和当前页策略保留。"
            except (OSError, ValueError):
                values = DEFAULTS
                message = "已恢复界面默认参数，但本地文件写入失败；请检查存储权限。"
            return (*preference_ui_values(values, *args), message, *pref_advanced(values, *args))

        demo.load(load_preferences, pref_inputs, pref_outputs, concurrency_id="workspace")
        reset_preferences.click(reset_all_preferences, pref_inputs, pref_outputs, concurrency_id="workspace")
    return demo.queue()


def main():
    cleanup_instances()
    try:
        # Let Gradio search for a free port instead of forcing 7860.
        build_app().launch(server_name="127.0.0.1", share=False, inbrowser=True, max_file_size="40mb")
    finally:
        stop_active_workers()


if __name__ == "__main__":
    main()
