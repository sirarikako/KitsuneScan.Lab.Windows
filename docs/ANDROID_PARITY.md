# Android 功能回迁与 Windows 实验契约

## 基线与范围

- Android Lab 参考：`4e08038e794ebd4a0a8c3ccf407dbc439ad7bac5`（engine-v1.0.0-rc5）。
- Windows Lab 基线：`50df0b7165e0a6538683214f88e142840995db76`（PR #9）。
- Windows 为通用算法实验平台；Android 为移动端引擎与性能验证；主 App 只接入成熟功能。
- W0 仅改 Windows；保持原有默认值、图像结果、模型安装/运行方式、工作台与归档生命周期。后续阶段分别开 PR。

状态：NOT_STARTED / IN_PROGRESS / IMPLEMENTED / PARITY_TESTED / ACCEPTED / NOT_APPLICABLE。
IMPLEMENTED 只表示有代码，不代表 CI、跨端或实际画质已通过。以下 Android 文件简称均以参考 SHA 为准；引擎文件位于 engine-android/src/main/java/com/kitsunescan/restoration/，诊断及性能工具位于 lab-tools。

| 阶段 | Android 参考/版本 | Windows 现状及目标 | 移植状态 | 算法/跨端/性能验证 |
|---|---|---|---|---|
| W0 配置、网格、快照及诊断 | QualityTuning.kt、OutputGrid.kt、ENGINE_DELIVERY.md rc5 | lab/pipeline_config.py、artifact_contract.py、experiment.py、recompose.py | IMPLEMENTED | 待本 PR CI；跨端、真实性能未测 |
| W1 FULL/MASKED/HARD_ERASE/HYBRID、双阈值、椭圆扩张、墨迹统计 | QualityTuning.kt、QualityPostProcessor.kt，PR #24/#26/#29 | FULL/MASKED 已有；其余未移植，统一 apply_policy() 为扩展入口 | IMPLEMENTED | W1 CI 49089870206: all five jobs passed at 0a84be1d; Android runtime comparison not performed |
| W2 连接扩张、残留笔画、孤立噪点 | QualityPostProcessor.kt，PR #25 | 后处理完整推理网格；8邻域扩张、残留/噪点清理及有界缓存 | IMPLEMENTED | W2 stage CI 49090405346 passed all five jobs; no independent Android runtime execution |
| W3 1/1.5/2/2.5×、插值、镜像、halo、padding、融合、输出还原 | InferenceScaleAdapter.kt、OutputGrid.kt、Tiles.kt、TileBlend.kt，rc5 | ai_worker.py 已有 fast/upstream、256/512/768/1024、crop/blend；保留历史融合，新增 rc5 权重融合及真实浮点实验 | IMPLEMENTED | W3 CI 49091122191 all five jobs passed at 258fbb75; Android runtime parity pending |
| W4 保色增强及状态分析 | ExperimentalImagePreprocessing.kt、ImageStateAnalyzer.kt、Preprocessing.kt，PR #31/#33/#35 | lab/paper.py adds rc5 analyzer v2 and enhancement before scaling; historical methods retained | IMPLEMENTED | W4 CI 49096490297 all five jobs passed at f1edbcfe; cross-platform comparison pending |
| W5 V1/V2/V3 边缘清理、阴影补偿及诊断 | DocumentBorderCleanup.kt、BorderCleanupOptions.kt、BorderPaper.kt、BorderProfile.kt、BorderDiagnosticRaster.kt，PR #34/#35 | V1 connected, V2 profiles, V3 boundary, paper estimates, shadow and diagnostics source port | IMPLEMENTED | W5 core CI 49096801717 all five jobs passed at 68ac401b; full integration CI tracked on PR #11; Android runtime parity pending |
| W6 Android ZIP 导入及多参数扫描 | DiagnosticExport.kt、QualityTuning.kt | 已有 Windows ZIP 和 score.npy；增 score_f32le.bin 导入、完整性/安全限制、按推理身份去重 | NOT_STARTED | 未测 |
| W7 ONNX CPU/CUDA | AndroidRestorationEngine、ENGINE_DELIVERY.md rc5 | 保留 Paddle STRAIDR/STRNet2，新增同 ONNX 模型对照、明确 EP | NOT_STARTED | 未测 |
| W8 常驻 worker、session 复用、冷/热基准 | SessionCache.kt、RepeatBenchmark.kt | 保留独立子进程，新增可释放复用、分阶段耗时/内存/显存 | NOT_STARTED | 未测 |
| 平台专有实现 | QNN/HTP、JNI、R8、APK 签名/私有交付、KBR1 | 不直接移植 Android 容器、封装或构建；通用模型复用/网格对齐仍需实现 | NOT_APPLICABLE | 不适用 |

可选二值化：Windows 现有 none/adaptive 等输入实验并非 Android 二值化及墨迹证据的逐像素复现。W1 应先明确 RGB <192 证据和 Android 合成底图，W3/W4 完成对应输入/尺度语义。ColorPreerase.kt 的 Android 彩笔预擦除也需在 W4/W5 后按实际流水线顺序复现；现有 Windows ColorEngine 保留为独立方法。W6 导入仅支持已具备必要数据的快照。若发现遗漏应在相关阶段补入对照表，不自行宣称等价。

## W0 运行时契约

- 配置：InputConfig、ModelInputConfig、ColorPreeraseConfig、InferenceConfig、CompositionConfig 独立于 UI；PipelineConfig 支持 JSON 往返。现有平铺参数作为兼容适配层。旧 preferences 继续使用原白名单、默认回退和原子更新，不引入空配置或新 UI。StraidrEngine 保留调用签名与默认值（注意 UI 默认 full 而引擎默认 masked），自动设备与线程解析仍按既有逻辑，批量比较沿用同一解析结果。新增 requested_runtime 表明用户所请求的 device/threads，pipeline_config 为实际配置（GPU 的 CPU 线程字段为 0，表示不适用）；实际执行设备仍以 performance 为准。
- 网格：SOURCE 为 EXIF 校正后的解码尺寸，BASE 为实际最长边限制后的处理尺寸，INFERENCE 当前等于 BASE，只针对本地 AI。记录整数宽高、实际 X/Y 比例和 half_pixel 中心约定，坐标转换 x_target=(x_source+0.5)*scale_x-0.5。最终为 BASE。云端 CLOUD_INPUT/CLOUD_OUTPUT 独立记录原生尺寸，不声明与本地网格对齐，不伪造掩膜。独立 OpenCV 只需 SOURCE/BASE。
- 当前 Windows 流程：decode → resize → 可选 Windows 彩笔预擦除 → 可选现有模型输入预处理 → Paddle → FULL/MASKED → 输出 BASE。model_input 文件缺失时实际模型输入为合成底图；不生成虚假的阶段图。Windows MASKED 的底图为 original.png 或 color_result.png，绝非必然 model_input.png。未来 Android 等价模式另加，不覆盖历史路径。
- metadata 保持旧字段；artifact_contract.schema_version=1 是诊断契约版本，不是算法版本。REGISTRY 统一已有 PNG 名称、标签、网格、语义和预览插值。score.png 是未校准分数的可视化（保留历史 nearest），score.npy 才是 Float32 分数；changed.png 是 RGB 像素变化，并非实际擦除墨迹。
- inference_snapshot 关联输入文件 SHA256、模型/权重/版本、实际配置（不含合成）、网格、原始修复图、分数和底图。不以 mutable UI 参数改写快照；修改推理、输入、预处理、模型、倍率/镜像/后端需要新推理；纯合成修改不调用 worker。W0 不做跨运行自动 cache lookup。
- 旧 ZIP 无新 schema 时，仍按已记录的 handwriting_mean_direct_v2 和原有彩笔底图规则验证；缺少数据或错误方向明确拒绝。score.npy 以只读 mmap 加载，检查 dtype、二维形状、大小、有限值以及相关图像尺寸；成功有限值检查按文件 stat 身份做有界缓存，不保留数组。该缓存基于本地不可变已发布结果，不是恶意 ZIP 完整性检查，W6 必须单独设计导入安全校验。
- 普通推理与缓存共用 apply_policy() 及 CompositionConfig。无空间处理的局部预览仍先裁剪；W1/W2 空间处理必须全网格计算后裁剪，W3 再统一回映射。另存创建新归档，不修改源页或 inference_snapshot。

## 后续实现顺序

W1–W8 按表分阶段。Android 等价配置以固定 SHA 的实际实现、参数、调用顺序、模型输入、底图及测试夹具为准。自由实验配置允许独立组合但必须记录实际参数。整数掩膜优先逐像素验证，浮点定义有依据的容差；不得用模糊容差隐藏错误。保持 Windows 双 Paddle 模型、独立彩笔、彩笔预擦除、百度显式授权对照、七种输入预处理、多页/多方案、分块和融合、参数记忆、同步比较、进度/取消/超时、PR #9 发布回滚与 ZIP 保留机制。禁止提交真实个人图片、模型权重和密钥。

W0 不新增 P1/P2、倍率、增强、边缘、导入、ONNX、常驻 worker 或新依赖。验证覆盖现有 pytest、真实模型 CI（如实际运行）、浏览器工作台 CI；跨端真实模型/GPU/性能与用户画质验收必须另行记录，不能由合成测试代替。

## W1 backend checkpoint (not stage acceptance)

CompositionConfig now owns the P1 controls. The same compose() function is used by the worker's compatibility CLI, initial host-side composition, cached preview and cached export. Legacy FULL keeps the threshold mask; spatial output uses effective selected pixels, with separate diagnostic masks and unchanged changed.png semantics. Android-equivalent model-input base requires a proven cached model input. New diagnostics and ink counts are on INFERENCE; the immutable inference snapshot is not rewritten. No claim of Android runtime parity. The remaining W1 UI/persistence work and stage gate must be completed before W2.

W1 UI checkpoint: the four output modes and advanced form are exposed. Advanced parameters apply to the selected page or next-batch scope, using the existing scope token. The next-batch options persist locally and are never written by a current-page edit. The original diagnosis viewer now includes P1 artifacts. W1 remains IN_PROGRESS pending CI and independent cross-platform verification.

W1 stage CI 49089870206 completed with all five jobs successful at 0a84be1d. W2 backend checkpoint: constrained 8-neighbor frontiers, Chebyshev raw-AI-erased neighborhood, component area and ratio/mean evidence, residual before noise, immutable full-grid cache bounded to 512 MiB. W2 UI/persistence and stage CI pending; no independent Android runtime comparison yet.

W2 UI checkpoint: all connected/residual/noise parameters exposed in the scoped advanced form and included in next-batch persistence. W1/W2 diagnostic previews follow the current policy; unavailable stages show no raster. W2 remains IN_PROGRESS pending stage CI and independent Android execution.

## W3 reference correction

Android rc5 TileBlend.kt, NativeBlend.kt and blend.cpp actually quantize RGB with Tiles.pixel (Float32 promoted to Double, ties-to-even) before weighted Float32 accumulation; final RGB is rounded again after normalization. Windows preserves crop/blend, adds android_blend (fixed margin 32, pre-quantization) and separate float_blend experimental mode (raw RGB until final quantization). Tile 768/1024 in those modes is a Windows extension. Old presets resolve to their original settings. Host multi-grid integration and UI pending.


W3 host checkpoint: scale is applied to BASE before the optional color stage and model input preprocessing; score, AI raw and P1/P2 diagnostics remain INFERENCE, final RGB and aggregate mask restore to BASE (RGB selected interpolation, mask nearest exact). Schema 2 stores both mapping directions; schema 1 caches still normalize their historical config identity. Distinct-grid references cannot use a wipe. UI preserves old presets and exposes independent scale/window/halo/mirror/padding/fusion controls. Limits: 40 MP inference grid and 6 GiB estimated host image working set (excludes model/VRAM). Real scaled CPU smoke and synthetic immutable cache/export fixtures are included; CI and independent Android runtime comparison remain separate.

W4: legacy mode remains default; explicit Android modes resolve AUTO conservatively, run RGB enhancement on BASE before scaling, color then Gaussian only when requested. Requested configuration and actual analysis are recorded separately. Android color mask guard is opt-in; Windows legacy behavior remains. New BASE/INFERENCE paper artifacts preserve immutable composition inputs. W5 border stage is not yet present. Cross-platform and actual image validation pending.

W4 UI checkpoint: paper modes, ten enhancement settings, optional strict color guard, model-free state/reason preview, persisted controls and paper diagnostic images. Legacy is the default. CI and integrated tests pending.

W5 core: V1/V2/V3 can be independently enabled, shadow is independent, paper confidence/paired raw-enhanced evidence, accepted/rejected/protected masks and per-side statistics are recorded on BASE. Noise is diagnostic-only, matching rc5. This is a Python source port and does not establish runtime parity; RGB diagnostic overlays use an opaque black background rather than Android's transparent sparse raster. Legacy defaults disable edge processing; edge changes are preserved in paper_preprocessed and paper_inference, while original is immutable. Estimated host image budget includes edge diagnostics.

W5 UI checkpoint: all edge fields exposed in the paper stage, model-free previews include BASE diagnostics, report shows actual removal/protection/shadow counts and skip reasons, settings persist. All edge processing remains opt-in on Windows. Tests and final CI pending.


W5 implementation checkpoint: independent detector regression fixtures (V1/V2/V3), paired warm-paper/shadow skip, model-free UI/persistence, scaled snapshot/recompose/export regression are included. Estimated image working-set reporting and admission checks both include the extra edge allowance (50 bytes per BASE pixel); this is an estimate, not a measured peak or a GPU budget. Android runtime pixel comparison, representative personal-image visual acceptance, and 12 MP host/GPU benchmarking remain unverified. W6–W8 are outside this PR.
