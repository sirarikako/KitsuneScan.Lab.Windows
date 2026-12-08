import os
import time
import threading
from dataclasses import replace
from PIL import Image
from pathlib import Path

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
import gradio as gr
import numpy as np

from lab.engines import ColorEngine
from lab.baidu import BaiduEngine
from lab.ai_engine import StraidrEngine, stop_active_workers, gpu_validated
from lab.lifecycle import cleanup_instances
from lab.experiment import preview, run_batch, load_image
from lab.preprocess import preprocess, resize_for_processing, METHODS
from lab.recompose import preview_cached, export_cached

ROOT = Path(__file__).resolve().parent / "results"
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
    methods = methods or ["none"]
    if any(method not in METHODS for method in methods):
        raise ValueError("请至少选择一种预处理方式")
    return [method for method in METHODS if method in methods]


def preview_stages(files, max_edge, engine_name, use_color, colors, strength, dilation,
                   color_method, methods, window, offset, k):
    if not files or engine_name == "baidu-v2":
        return None, None, [], ""
    try:
        image = resize_for_processing(load_image(Path(files[0])), int(max_edge))
        color_mask, color_image = None, None
        status = ""
        if engine_name == "opencv" or use_color:
            color = make_color_engine(colors, strength, dilation, color_method)
            detected = color.detect(image)
            count = int(np.count_nonzero(detected))
            color_mask = Image.fromarray(detected)
            color_mask.thumbnail((1600, 1600), Image.Resampling.NEAREST)
            status = f"彩笔候选像素：{count:,}（{count / detected.size:.3%}）"
            if count == 0:
                status += " · 未识别到彩笔，可调整灵敏度或算法"
            try:
                image = color.repair(image, detected).image
                color_image = Image.fromarray(image)
                color_image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
            except ValueError as exc:
                return color_mask, None, [], status + " · " + str(exc)
        previews = []
        if engine_name != "opencv":
            labels = {value: label for label, value in PREPROCESS_CHOICES}
            for method in effective_methods(methods):
                result = Image.fromarray(preprocess(image, method, int(window), int(offset), float(k)))
                result.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                previews.append((result, labels[method]))
        return color_mask, color_image, previews, status
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


def visible_settings(engine_name, use_color, device, methods):
    ai = engine_name in ("straidr", "strnet2")
    return (gr.update(visible=ai), gr.update(visible=ai),
            gr.update(visible=engine_name == "opencv" or (ai and use_color)), gr.update(visible=ai),
            gr.update(visible=ai and device != "gpu"),
            gr.update(visible=ai and any(m in (methods or []) for m in ("adaptive", "sauvola"))),
            gr.update(visible=ai and "adaptive" in (methods or [])),
            gr.update(visible=ai and "sauvola" in (methods or [])))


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


def progress_reporter(progress):
    started = time.monotonic()
    tile_started = started

    def report(page, pages, stage, done, total):
        nonlocal tile_started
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


def process(files, engine_name, use_color, colors, strength, dilation, color_method, threshold, mode, tile, device, threads, max_edge, preset, methods, window, offset, k, stitch, x, y, zoom, kind, api_key, secret_key, cloud_edges, cloud_orient, cloud_consent, progress=gr.Progress()):
    global _active_cancel
    if not files:
        raise gr.Error("请选择图片")
    with _job_lock:
        if _active_cancel is not None:
            raise gr.Error("已有处理任务运行中")
        cancel = threading.Event()
        _active_cancel = cancel
    try:
        comparison_engines = None
        paths = [Path(f) for f in files]
        if engine_name in ("straidr", "strnet2"):
            chosen = effective_methods(methods)
            if len(paths) * len(chosen) > 20:
                raise ValueError("图片数 × 预处理方案数不能超过20")
            color = make_color_engine(colors, strength, dilation, color_method) if use_color else None
            engine = StraidrEngine(float(threshold), mode, int(tile), name=engine_name, device=device, threads=int(threads), preset=preset,
                                   preprocessing=chosen[0], window=int(window), offset=int(offset), sauvola_k=float(k), stitch=stitch, color=color)
            engine.python()
            pairs = [(path, replace(engine, preprocessing=method)) for path in paths for method in chosen]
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
        folder, rows, archive = run_batch(paths, engine, ROOT, progress=progress_reporter(progress),
                                          max_edge=int(max_edge), cancel=cancel, comparison_engines=comparison_engines)
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
    finally:
        with _job_lock:
            _active_cancel = None
    pages = [r["page"] for r in rows if r["status"] == "ok"]
    state = {"folder": str(folder), "pages": pages}
    selected = pages[0] if pages else None
    table = [[r["page"], r["source_name"], r["status"], (r.get("performance") or {}).get("device", r.get("engine", "")),
              (r.get("parameters") or {}).get("preprocessing", ""),
              "开启" if (r.get("parameters") or {}).get("color_preerase") else "—", r.get("seconds"), (r.get("performance") or {}).get("model_load_seconds"), (r.get("performance") or {}).get("inference_seconds"),
              (r.get("performance") or {}).get("tiles"), r.get("mask_pixels"), r.get("changed_pixels"), (r.get("performance") or {}).get("api_seconds"),
              (r.get("performance") or {}).get("log_id"),
              (f"{r.get('output_width')}×{r.get('output_height')}" if r.get("output_width") else ""), r.get("error", "")] for r in rows]
    status = f"{'已取消' if any(r['status'] in ('cancelled', 'skipped') for r in rows) else '处理结束'} · 成功 {len(pages)}/{len(rows)} 页"
    return state, gr.update(choices=pages, value=selected), str(archive), table, *show_page(state, selected, x, y, zoom, kind), status


def build_app():
    with gr.Blocks(analytics_enabled=False, title="KitsuneScan Lab") as demo:
        gr.Markdown("# KitsuneScan Lab\n本地去手写验证 · AI 适用于黑笔等手写，结果必须与原图核对。")
        state = gr.State()
        files = gr.File(label="选择图片（最多 20 张）", file_count="multiple", file_types=["image"], type="filepath")
        engine_name = gr.Radio([("AI STRAIDR", "straidr"), ("AI STRnet2（需安装第二模型）", "strnet2"), ("OpenCV 红蓝笔", "opencv"), ("百度文档去手写 V2（联网）", "baidu-v2")], value="straidr", label="处理引擎")
        max_edge = gr.Radio([("原始分辨率", 0), ("高清 2400", 2400), ("标准 1600", 1600), ("快速 1200", 1200)],
                            value=0, label="处理最长边（缩小会降低输出分辨率）")
        with gr.Column(visible=False) as cloud_settings:
            gr.Markdown("百度云端处理：每页一次请求，可能消耗额度或产生费用。仅点击执行且确认授权后上传；不使用本地 AI / OpenCV 参数。")
            with gr.Row():
                api_key = gr.Textbox(label="百度 OCR 应用 API Key（可用环境变量）", type="password")
                secret_key = gr.Textbox(label="百度 OCR 应用 Secret Key（可用环境变量）", type="password")
            with gr.Row():
                cloud_edges = gr.Checkbox(value=False, label="百度自动去除文档边缘（可能改变尺寸）")
                cloud_orient = gr.Checkbox(value=False, label="百度方向转正")
            cloud_consent = gr.Checkbox(value=False, label="确认将所选图片上传百度，了解可能扣费")
            gr.Markdown("图片超过接口限制时自动压缩或缩小，保留实际上传图和原生返回尺寸。百度不返回手写 Mask。取消不会撤销已发送的请求或费用。")
        with gr.Column() as ai_settings:
            with gr.Row():
                threshold = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="AI 手写识别分数阈值（非概率）")
                mode = gr.Radio([("仅模型识别区域（保护模式）", "masked"), ("完整模型输出", "full")], value="full", label="AI 输出模式")
                tile = gr.Radio([("256（低内存）", 256), ("512", 512), ("768（实验）", 768), ("1024（实验）", 1024)], value=512, label="AI 分块")
            with gr.Row():
                device = gr.Radio([("自动（已验证 GPU 优先）", "auto"), ("CPU", "cpu"), ("CUDA GPU", "gpu")],
                                  value="auto", label="AI 推理设备")
                threads = gr.Dropdown([("自动（最多 8 物理核心）", 0)] + [(str(n), n) for n in (1, 2, 4, 6, 8, 12, 16, 20)],
                                      value=0, label="CPU 计算线程（GPU 忽略）")
            with gr.Row():
                preset = gr.Radio([("快速（单次推理）", "fast"), ("上游风格（镜像填充＋水平翻转）", "upstream")],
                                  value="fast", label="AI 推理方式")
                stitch = gr.Radio([("加权融合（默认）", "blend"), ("中心直接拼接", "crop")], value="blend", label="分块拼接")
            gr.Markdown("GPU 环境：" + ("已通过安装验证" if gpu_validated() else "未验证，请运行 setup_ai_gpu.bat；自动模式使用 CPU"))
            gr.Markdown("STRnet2 GPU：" + ("已验证" if gpu_validated("strnet2") else "未验证，运行 setup_strnet2.bat"))
        with gr.Column() as pipeline_settings:
            use_color = gr.Checkbox(value=False, label="AI 前先使用 OpenCV 擦除红蓝笔（可选）")
            gr.Markdown("开启：彩笔擦除 → 文档预处理 → AI。关闭：文档预处理 → AI。")
        with gr.Column(visible=False) as color_settings:
            with gr.Row():
                colors = gr.CheckboxGroup([("红笔", "red"), ("蓝笔", "blue")], value=["red", "blue"], label="擦除颜色")
                color_method = gr.Radio(COLOR_METHODS, value="combined", label="颜色识别方式")
            with gr.Row():
                strength = gr.Slider(0, 100, value=50, step=1, label="识别灵敏度")
                dilation = gr.Slider(0, 3, value=0, step=1, label="Mask 扩张（像素）")
            color_status = gr.Textbox(label="颜色识别统计", interactive=False)
            with gr.Row():
                color_preview = gr.Image(label="彩笔擦除预览", interactive=False, format="png")
                color_mask = gr.Image(label="彩笔 Mask 预览", interactive=False, format="png")
        with gr.Accordion("文档预处理与方案对比", open=True) as preprocess_settings:
            methods = gr.CheckboxGroup(PREPROCESS_CHOICES, value=["none"], label="选择预处理（单项执行，多项分别对比；总任务最多20）")
            with gr.Row():
                window = gr.Slider(11, 151, step=2, value=51, label="局部窗口（自适应 / Sauvola）", visible=False)
                offset = gr.Slider(0, 30, step=1, value=10, label="自适应阈值偏移", visible=False)
                k = gr.Slider(0, 0.5, step=0.05, value=0.2, label="Sauvola k", visible=False)
            input_preview = gr.Gallery(label="首张图片各方案模型输入预览", columns=3, object_fit="contain", format="png")
        preview_btn = gr.Button("刷新预览（无需 AI）")
        with gr.Row():
            execute = gr.Button("执行处理", variant="primary")
            cancel_button = gr.Button("取消当前处理", variant="stop")
        status = gr.Textbox(label="处理状态", interactive=False)
        with gr.Row():
            page = gr.Dropdown(choices=[], label="结果页", interactive=True)
            zoom = gr.Slider(1, 8, value=1, step=1, label="同步缩放倍率")
            x = gr.Slider(0, 100, value=50, label="中心 X (%)")
            y = gr.Slider(0, 100, value=50, label="中心 Y (%)")
            kind = gr.Radio([("合计识别 Mask", "mask"), ("实际修改 Mask", "changed"), ("识别分数灰度图", "score"), ("完整 AI 原始输出", "ai_raw"), ("预处理后的模型输入", "model_input"), ("彩笔 Mask", "color_mask"), ("彩笔擦除结果", "color_result"), ("AI 独立 Mask", "ai_mask"), ("百度实际上传图", "api_input")], value="mask", label="诊断图类型")
        with gr.Row():
            original = gr.Image(label="处理前图片", interactive=False, format="png")
            result = gr.Image(label="处理结果", interactive=False, format="png")
            mask = gr.Image(label="诊断图", interactive=False, format="png")
        archive = gr.File(label="下载处理结果 ZIP", interactive=False)
        table = gr.Dataframe(headers=["页", "文件名", "状态", "设备", "预处理", "彩笔预擦除", "总耗时(s)", "加载(s)", "分块推理(s)", "分块数", "识别像素", "修改像素", "云端请求(s)", "百度 log_id", "输出尺寸", "错误"], interactive=False)
        execute.click(process, [files, engine_name, use_color, colors, strength, dilation, color_method, threshold, mode, tile, device, threads, max_edge, preset, methods, window, offset, k, stitch, x, y, zoom, kind, api_key, secret_key, cloud_edges, cloud_orient, cloud_consent], [state, page, archive, table, original, result, mask, status], concurrency_limit=1, show_progress="full")
        with gr.Accordion("免重新推理：当前结果页重新合成", open=False):
            variant_mode = gr.Radio([("保护模式", "masked"), ("完整模型输出", "full")], value="masked", label="合成方式")
            variant_threshold = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="重新合成阈值")
            variant_preview = gr.Button("预览重新合成")
            with gr.Row():
                variant_result = gr.Image(label="重新合成结果", interactive=False, format="png")
                variant_mask = gr.Image(label="重新合成 Mask", interactive=False, format="png")
            variant_save = gr.Button("另存当前页 ZIP（不覆盖旧结果）")
            variant_zip = gr.File(label="重新合成 ZIP", interactive=False)
        engine_name.change(cloud_visibility, engine_name, cloud_settings, queue=False)
        engine_name.change(lambda: False, None, cloud_consent, queue=False)
        settings_inputs = [engine_name, use_color, device, methods]
        settings_outputs = [ai_settings, pipeline_settings, color_settings, preprocess_settings, threads, window, offset, k]
        for control in settings_inputs:
            control.change(visible_settings, settings_inputs, settings_outputs, queue=False)
        # Empty selection resets to the explicit no-preprocessing baseline.
        methods.input(lambda chosen: chosen or ["none"], methods, methods, queue=False)
        inputs = [files, max_edge, engine_name, use_color, colors, strength, dilation, color_method, methods, window, offset, k]
        outputs = [color_mask, color_preview, input_preview, color_status]
        preview_btn.click(preview_stages, inputs, outputs, queue=False)
        for control in (files, max_edge, engine_name, use_color, colors, color_method, methods):
            control.change(preview_stages, inputs, outputs, queue=False)
        for control in (window, offset, k, strength, dilation):
            control.release(preview_stages, inputs, outputs, queue=False)
        variant_preview.click(preview_variant, [state, page, variant_threshold, variant_mode, x, y, zoom], [variant_result, variant_mask], queue=False)
        variant_save.click(save_variant, [state, page, variant_threshold, variant_mode], variant_zip)
        cancel_button.click(cancel_current, outputs=status, queue=False, show_progress="hidden")
        for control in (page, x, y, zoom, kind):
            control.change(show_page, [state, page, x, y, zoom, kind], [original, result, mask], queue=False)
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
