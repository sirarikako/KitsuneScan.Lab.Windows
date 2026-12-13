"""Versioned artifact semantics for the current processing grids."""
from dataclasses import dataclass
from pathlib import Path


SCHEMA_VERSION = 2
SCORE_SEMANTICS = "handwriting_mean_direct_v2"


@dataclass(frozen=True)
class GridSize:
    width: int
    height: int

    def __post_init__(self):
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Invalid grid size")

    @classmethod
    def from_array(cls, array):
        return cls(array.shape[1], array.shape[0])

    def to_dict(self):
        return {"width": self.width, "height": self.height}

    def mapping_from(self, source):
        return {"scale_x": self.width / source.width,
                "scale_y": self.height / source.height,
                "pixel_center": "half_pixel"}


@dataclass(frozen=True)
class Diagnostic:
    identifier: str
    label: str
    stage: str
    grid: str
    semantics: str
    is_mask: bool = False
    nearest: bool = False
    optional: bool = True
    data_type: str = "rgb8"

    @property
    def filename(self):
        return self.identifier + ".png"

    def describe(self, available, grid=None):
        return {"id": self.identifier, "label": self.label, "filename": self.filename,
                "stage": self.stage, "grid": grid or self.grid,
                "data_type": self.data_type, "semantics": self.semantics,
                "is_mask": self.is_mask, "optional": self.optional,
                "available": available, "interpolation": "nearest" if self.nearest else "lanczos"}


REGISTRY = {
    item.identifier: item for item in (
        Diagnostic("source_original", "原始解码图", "decode", "SOURCE", "decoded_rgb"),
        Diagnostic("original", "处理前原图", "resize", "BASE", "processing_rgb", optional=False),
        Diagnostic("result", "最终结果", "output", "BASE", "result_rgb", optional=False),
        Diagnostic("mask", "识别掩膜", "composition", "BASE", "engine_selected_pixels", True, True, data_type="gray8"),
        Diagnostic("changed", "像素变化", "output", "BASE", "actual_rgb_difference", True, True, data_type="gray8"),
        Diagnostic("score", "手写分数显示", "inference", "INFERENCE", "uncalibrated_score_visualization", nearest=True, data_type="gray8"),
        Diagnostic("enhanced_before_border_cleanup", "边缘处理前", "border", "BASE", "enhanced_before_border_cleanup", False, False, data_type="rgb8"),
        Diagnostic("enhanced_after_border_cleanup", "边缘处理后", "border", "BASE", "enhanced_after_border_cleanup", False, False, data_type="rgb8"),
        Diagnostic("edge_shadow_compensated", "阴影补偿结果", "border", "BASE", "edge_shadow_compensated", False, False, data_type="rgb8"),
        Diagnostic("border_candidate_mask", "边缘候选", "border", "BASE", "border_candidate_mask", True, True, data_type="gray8"),
        Diagnostic("border_connected_candidate_mask", "V1 连通候选", "border", "BASE", "border_connected_candidate_mask", True, True, data_type="gray8"),
        Diagnostic("border_profile_candidate_mask", "V2 轮廓候选", "border", "BASE", "border_profile_candidate_mask", True, True, data_type="gray8"),
        Diagnostic("border_rejected_mask", "边缘拒绝", "border", "BASE", "border_rejected_mask", True, True, data_type="gray8"),
        Diagnostic("border_protected_mask", "笔画保护", "border", "BASE", "border_protected_mask", True, True, data_type="gray8"),
        Diagnostic("border_cleanup_mask", "实际边缘清理", "border", "BASE", "border_cleanup_mask", True, True, data_type="gray8"),
        Diagnostic("border_profile_overlay", "V2 轮廓观察", "border", "BASE", "border_profile_overlay", False, False, data_type="rgb8"),
        Diagnostic("border_profile_confidence", "V2 置信度", "border", "BASE", "border_profile_confidence", False, True, data_type="gray8"),
        Diagnostic("paper_boundary_overlay", "V3 动态纸边", "border", "BASE", "paper_boundary_overlay", False, False, data_type="rgb8"),
        Diagnostic("paper_boundary_confidence", "V3 置信度", "border", "BASE", "paper_boundary_confidence", False, True, data_type="gray8"),
        Diagnostic("exterior_background_mask", "V3 外部背景", "border", "BASE", "exterior_background_mask", True, True, data_type="gray8"),
        Diagnostic("content_protection_mask", "V3 内容保护", "border", "BASE", "content_protection_mask", True, True, data_type="gray8"),
        Diagnostic("edge_residual_cleanup_mask", "V3 残留清理", "border", "BASE", "edge_residual_cleanup_mask", True, True, data_type="gray8"),
        Diagnostic("edge_noise_candidate_mask", "边缘噪点候选（只诊断）", "border", "BASE", "edge_noise_candidate_mask", True, True, data_type="gray8"),
        Diagnostic("edge_noise_removed_mask", "边缘噪点删除（未启用）", "border", "BASE", "edge_noise_removed_mask", True, True, data_type="gray8"),
        Diagnostic("background_estimation", "阴影背景估计", "border", "BASE", "background_estimation", False, True, data_type="gray8"),
        Diagnostic("edge_shadow_gain_map", "阴影补偿增益图", "border", "BASE", "edge_shadow_gain_map", False, True, data_type="gray8"),
        Diagnostic("paper_preprocessed", "纸张预处理 BASE", "paper", "BASE", "paper_preprocessed_rgb"),
        Diagnostic("paper_inference", "纸张处理推理底图", "scale", "INFERENCE", "scaled_paper_rgb"),
        Diagnostic("inference_original", "推理网格原图", "scale", "INFERENCE", "scaled_base_rgb"),
        Diagnostic("combined_inference_mask", "推理网格合并掩膜", "composition", "INFERENCE", "engine_selected_pixels", True, True, data_type="gray8"),
        Diagnostic("ai_raw", "AI 原始输出", "inference", "INFERENCE", "model_restored_rgb"),
        Diagnostic("model_input", "实际模型输入", "model_input", "INFERENCE", "model_input_rgb"),
        Diagnostic("color_result", "彩笔预擦除结果", "color_preerase", "INFERENCE", "color_preerase_rgb"),
        Diagnostic("color_mask", "彩笔掩膜", "color_preerase", "INFERENCE", "color_selected_pixels", True, True, data_type="gray8"),
        Diagnostic("ai_mask", "AI 阈值掩膜", "composition", "INFERENCE", "score_threshold_pixels", True, True, data_type="gray8"),
        Diagnostic("ai_threshold_mask", "AI 阈值掩膜", "composition", "INFERENCE", "score_threshold_pixels", True, True, data_type="gray8"),
        Diagnostic("ai_replacement_mask", "AI 有效修复掩膜", "composition", "INFERENCE", "effective_replacement", True, True, data_type="gray8"),
        Diagnostic("ai_hard_erase_mask", "AI 有效擦白掩膜", "composition", "INFERENCE", "effective_hard_erase", True, True, data_type="gray8"),
        Diagnostic("ai_expanded_mask", "AI 扩张掩膜（含种子）", "composition", "INFERENCE", "expanded_targets_including_seeds", True, True, data_type="gray8"),
        Diagnostic("actual_erased_mask", "实际擦除墨迹", "composition", "INFERENCE", "input_ink_to_nonink", True, True, data_type="gray8"),
        Diagnostic("added_ink_mask", "新增墨迹", "composition", "INFERENCE", "input_nonink_to_ink", True, True, data_type="gray8"),
        Diagnostic("residual_cleanup_mask", "残留笔画清理掩膜", "composition", "INFERENCE", "residual_removed_components", True, True, data_type="gray8"),
        Diagnostic("noise_cleanup_mask", "孤立噪点清理掩膜", "composition", "INFERENCE", "noise_removed_components", True, True, data_type="gray8"),
        Diagnostic("composed_inference", "推理网格合成结果", "composition", "INFERENCE", "composed_rgb"),
        Diagnostic("api_input", "API 输入", "cloud", "CLOUD_INPUT", "uploaded_image"),
    )
}
BORDER_DIAGNOSTICS = tuple(name for name, item in REGISTRY.items() if item.stage == "border")
# Preserve the historical preview whitelist and score visualization interpolation.
DIAGNOSTIC_IMAGES = set(REGISTRY) - {"source_original", "original", "result"}
MASK_IMAGES = {name for name in DIAGNOSTIC_IMAGES if REGISTRY[name].nearest}


def artifact_metadata(page, source, base, output, cloud=False, color_enabled=False, *, inference=None, interpolation='bicubic'):
    page = Path(page)
    local_ai = not cloud and (page / "score.npy").is_file()
    grids = {"SOURCE": source.to_dict(), "BASE": base.to_dict()}
    mappings = {"SOURCE_to_BASE": base.mapping_from(source)}
    output_grid = "BASE"
    if cloud:
        grids["CLOUD_OUTPUT"] = output.to_dict()
        output_grid = "CLOUD_OUTPUT"
        if (page / "api_input.png").is_file():
            from PIL import Image
            with Image.open(page / "api_input.png") as image:
                grids["CLOUD_INPUT"] = GridSize(*image.size).to_dict()
    elif local_ai:
        inference = inference or base
        grids["INFERENCE"] = inference.to_dict()
        mappings["BASE_to_INFERENCE"] = inference.mapping_from(base)
        mappings["INFERENCE_to_BASE"] = base.mapping_from(inference)
        mappings["INFERENCE_to_BASE"].update({"rgb_interpolation": interpolation, "mask_interpolation": "nearest_exact"})

    artifacts = []
    for name, item in REGISTRY.items():
        grid = output_grid if name == "result" else item.grid
        if grid not in grids:
            continue
        available = (page / item.filename).is_file()
        artifacts.append(item.describe(available, grid))
    result = {"schema_version": SCHEMA_VERSION, "grids": grids, "mappings": mappings,
              "output_grid": output_grid, "artifacts": artifacts}
    if local_ai:
        artifacts.append({"id": "score_f32", "label": "原始手写分数", "filename": "score.npy",
                          "stage": "inference", "grid": "INFERENCE", "data_type": "float32",
                          "semantics": SCORE_SEMANTICS, "is_mask": False, "optional": False,
                          "available": True, "interpolation": None})
        base_file = "color_result.png" if color_enabled else ("paper_inference.png" if (page / "paper_inference.png").is_file() else ("inference_original.png" if inference != base else "original.png"))
        result["composition_base"] = base_file
        result["model_input"] = "model_input.png" if (page / "model_input.png").is_file() else base_file
    # The source is recoverable from original.png only if no resizing occurred.
    if source == base and not (page / "source_original.png").is_file():
        result["source_original_alias"] = "original.png"
    return result
