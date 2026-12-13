# 第一阶段设计

输入：PNG/JPEG/WebP，最多 20 页，每页最多 4000 万像素；校正 EXIF 方向、透明背景合成白色、统一 RGB。结果保存为原尺寸 PNG，不覆盖输入。

引擎协议 Engine.run(RGB) -> ErasureResult(image, mask)，流水线合并各步骤 Mask；实际修改 Mask 由输入与输出差异计算。当前 ColorEngine：HSV 色相/饱和度/亮度筛选，强度控制阈值，默认不扩张；Telea 局部修补，仅写入 Mask 内。黑色和灰色通常不匹配，但彩色印刷可能被误删。重叠区域不能保证原文字恢复。

Gradio 仅监听本地回环地址，按页串行处理，失败页记录错误并继续；结果以唯一目录和 ZIP 保存。同步预览裁剪仅影响展示，不影响输出。预览结果默认最多 1600 像素长边。原始解码图、结果、识别 Mask、实际修改 Mask、来源 SHA256、参数、耗时均记录。耗时只计算流水线，不含文件读写。

后续：比较单引擎及组合；再评估分块、ONNX 和 Android。暂不做数据库、云接口或正式 App。

黑笔 AI：独立子进程与 Python 环境，按页加载模型，避免 NumPy/Paddle 冲突。使用重叠分块中心区域拼接，无整页缩放；模型 Mask 和真实修改 Mask 分开记录。默认阈值 0.5，保护模式仅修改预测区域，完整输出可能修改所有像素。模型参数、源码版本及权重校验值写入 JSON。安装和运行分离，UI 不自动联网。

处理进度：AI 子进程输出带前缀的逐分块 JSON 事件，主程序实时读取并通过 Gradio Progress 显示页数、阶段、分块数量、耗时和当前页推理剩余估算。仅在实际完成分块后更新；整批比例按页权重计算，归档完成才到 100%。不改变算法或结果。仍保留每页 30 分钟超时；主动取消见下方。

进程生命周期：启动和 stop.bat 按当前用户、Python 命令行中准确的脚本路径及启动时间识别本 checkout 的旧服务与残留图片推理进程，不结束占用端口的其他应用或安装冒烟测试。新服务由 Gradio 选择可用端口；正常退出、推理超时或错误清理本程序创建的 worker（包括 Windows venv 重定向子进程）。系统强制结束时不能保证立即执行 finally，下次启动重新扫描清理。已保存的结果保留；网页取消停止整批当前任务而非单页。

性能实验：CPU 线程通过 Paddle / OpenMP / BLAS 环境变量传递，自动使用不超过 8 个物理核心，记录请求值（不保证实际线程数等同）。GPU 使用已验证的独立环境、同一 FP32 模型和单实例串行分块；自动只选已验证环境，否则 CPU，推理错误不隐式降级。每页记录实际设备、Paddle 版本、模型加载时间、分块推理时间和分块数。最长边可选原始/2400/1600/1200，缩小不放大；原图不覆盖，缩小时 original.png 是用于同步对比的处理前缩小图，source_original.png 是原尺寸解码图，元数据记录两种尺寸。网页取消通过当前单任务事件控制，AI worker 轮询并使用既有进程树清理；已成功页及 ZIP 保留，当前未完成页标记 cancelled，后续 skipped。OpenCV 和文件写入只能在阶段边界取消，已进入归档时允许归档完成。取消不关闭服务器。

质量诊断 v2：训练目标为 1-mask（见上游 loss/Loss.py），直接采用模型第五输出的通道平均值作为未校准识别分数；历史 1-mean 为反向。UI 默认完整模型输出，便于直接评估恢复能力；保护模式仍保证原图 Mask 外像素不变。每次 AI 运行额外导出 ai_raw.png、score.png（固定 0–1 映射到灰度，不自动拉伸）和 score.npy（float32 精确值），UI 可同步预览。可选上游风格（反射填充、水平翻转后平均、512 分块 halo106）和光照均衡（仅模型输入、输出 model_input.png）；默认关闭均衡，保护模式仍以未均衡的处理前图合成，可能产生色差。完整模式可能修改印刷内容和背景。此次不加入第二模型或融合，不将合成验证视为真实画质验收。

画质实验：lab/preprocess.py 统一预处理与缩放路径；预览使用首张输入的实际处理尺寸，显示缩略图。批量对比按图片×预处理方式展开（总数<=20），每项独立推理、元数据及取消。加权融合使用 halo 内最多48像素的双边重叠线性窗口，对恢复 RGB 和连续分数分别归一化，不增加推理次数；保留中心拼接基线。新增768/1024分块，需实机验证显存。缓存重新合成使用原图、ai_raw.png、score.npy，不调用模型；预览及另存当前页，导出新 ZIP 并记录来源及新阈值，原结果不变。印刷几何保护、双模型融合仍待验证，不默认自动补画图形。

彩笔组合：ColorEngine 保留 HSV 基线，新增 RGB/Lab/局部背景色及综合弱色分支；综合以局部色差约束弱色候选，所有算法仍可能误识别彩色印刷。新版拒绝覆盖超过40%的 Mask；识别与修复分开，可预览实际处理尺寸的 Mask。AI 可选 color 参数，默认 None；开启时先执行 ColorEngine，再将其结果作为 AI 合成基准，预处理只改变模型输入。主 Mask 合并彩笔和 AI Mask；color_result/color_mask/ai_mask 单独导出，缓存重新合成以 color_result 为基准且保留彩笔 Mask。UI 统一多选预处理，空选择回退 none，动态隐藏不适用参数。模型推理与取消机制不变。

可选外部引擎：BaiduEngine 直接 HTTPS 调用固定的 OCR OAuth 与文档去手写 V2 端点，拒绝重定向，不自动重试。仅在显式选择及授权上传后执行，每批复用内存 token；错误不包含凭证、完整 URL 或原始服务响应，元数据白名单。预览无网络。上传按实际 URL 编码大小限制，保留 api_input.png 及编码参数。独立云端分支保留返回图片原生尺寸，不违反本地 pipeline 的同尺寸和二值 Mask 契约；云端 Mask / changed 统计为空。取消检查编码、鉴权、请求前后，不保证中断在途 HTTP 请求或撤销计费。无持久化凭证，CI mock 测试，实际 API 授权及品质由用户验证。

## UI 工作台（重构中）

五组配置移至 Gradio Sidebar，右侧保留结果比较、预处理预览、实验测试及运行诊断。统一合成参数的作用对象：选择“下次批量执行”仅修改批处理默认配置；选择已完成的 AI 页则按页保存当前合成参数，模式切换与阈值松手触发缓存预览。原始批量 ZIP 与历史结果保持不变，另存当前页使用该页实际合成配置。比较可使用模型输入作为视觉基准，但 MASKED 合成仍以原图或彩笔预擦除图为底图。初始诊断图与当前合成 Mask 分别标注。当前阶段不改变引擎或发布流程。


工作台差分修正：推理使用独立串行队列，旧批次仍可浏览。新批次先产生 pending 数据，再由串行工作区一次发布并渲染。页面选择使用批次限定的 key，模式及阈值事件携带浏览器已回显的作用域，只修改各自字段；过期请求不写入任何页面。预览按需解码显示图，重复诊断/基准复用同一裁剪图。数字框 Enter/失焦、滑杆松手/键盘释放刷新，不在拖动过程中高频调用服务。云端隐藏整个预处理组；实验预览明确显示彩笔修复拒绝原因。需浏览器验收快速操作。

本地参数记忆：`results/lab_preferences.json`（已忽略版本控制）按白名单原子写入，构建及浏览器刷新时读取，损坏或非法字段回退默认。仅记忆处理、下次批量默认合成及比较配置；不保存百度凭证、上传授权、个人图片路径、历史结果路径或当前页合成策略。启动/切换引擎/恢复默认时授权为 False；显式 GPU 未验证或模型未安装时提示，不静默降级。恢复默认不删除历史输出、当前批次或单页策略。侧栏及结果滑条统一松手、数字框回车/失焦和键盘释放提交。


## 工作台实时进度与查看工具栏

普通与实验执行共享单任务令牌及线程安全进度快照；队列前预留资格，实际事件更新页、方案、分块和阶段，400ms 独立轮询只更新进度及运行按钮，不刷新图片。归档和工作区发布完成后才允许成功 100%；失败及取消保留真实进度。取消仍使用原有事件，已完成页及归档规则不变。结果查看工具栏独立于比较模式，1–8 倍，恢复全图为 1 倍及 X/Y 50%，仍走作用域检查和缓存预览。实际浏览器验收单独记录。

链式执行资格重复领取不终止有效任务；工作区发布只领取一次。未进入处理队列的预留资格 60 秒后失效，ZIP 已完成但浏览器未提交工作区发布的资格 120 秒后失效（不删除 ZIP）；实际已经开始的发布不超时释放。CI 单独运行 Chromium 真实浏览器交互回归，使用可控分块事件夹具验证 UI 与队列，不替代真实模型冒烟或用户真机画质验证。

发布终态以锁定版本 Gradio 5.49.1 的服务端 `Blocks.process_api` 完成为准：组件后处理和文件缓存成功后才结束任务；异常释放资格并保留已生成 ZIP。发布资格在 API 入口原子领取，过期或重复请求不进入组件处理。归档事件在锁内关闭取消资格，后续归档/发布阶段服务端拒绝取消，界面同步禁用；归档前已接受的取消按原规则保留成功页。

发布会话一致性：Gradio 5.49.1 按输出顺序修改 SessionState；工作区发布开始前按输出组件 ID 保存 state_data、TTL、组件实例映射及配置值，后处理异常时仅回滚这些条目，再释放任务资格。已生成归档、pending 数据及其他组件不回滚；比较模式显隐也走 workspace 串行队列，避免与发布回滚竞争。成功发布继续使用原组件输出及批次作用域。故障回归覆盖 A 成功、B 的 File/Image 缓存失败、A 的真实选页与缩放事件、C 成功。

最后一页取消边界：最后一项（多方案展开后计数）的 exporting 事件在最终 check_cancel 前同步发出，在 RunProgress 的锁内关闭取消资格；按钮与服务端使用同一 cancelable 判定。此前已接受的取消由最终检查执行，不写入该页；进入最后一页写盘后拒绝新取消，正常归档发布。非最后一页保持先检查再发 exporting，写盘期间取消仍保留该页、在下一页入口停止并生成 ZIP。回归在真实 run_batch 的事件和 Image.save 处确定性注入请求，不依赖线程时序。


## W0：Android 回迁基础契约

参见 [ANDROID_PARITY.md](ANDROID_PARITY.md)。配置验证、网格、诊断注册及本地不可变推理快照由独立模块维护；新 metadata 增量记录，历史字段及文件名保持兼容。现有 FULL/MASKED 共用合成入口，局部预览仍先裁剪，未来空间后处理必须全网格执行。此阶段不改变工作台布局、任务资格、取消边界、归档或发布逻辑。


## W1 P1 backend checkpoint

See ANDROID_PARITY.md. The host can pass an explicit CompositionConfig to StraidrEngine and cached composition; the worker CLI remains backward compatible and does not require OpenCV for its ordinary FULL/MASKED output. The existing workspace controls have not yet been expanded to expose all new options. Spatial previews evaluate the full inference grid before cropping. Initial and cached export record P1 diagnostics and ink counts, not accuracy or print-protection rates.

The advanced P1 form is applied explicitly and scoped to the selected page or next batch. It exposes hard threshold, expansion mode/radius/target and model-input base. Low threshold is 0–1 in 0.05 increments. Invalid HYBRID threshold pairs are rejected. Initial diagnostics remain separately labeled from the current composition mask. Current page options are not persisted as future batch defaults.

W2 backend: spatial evaluations use the full inference grid and raw AI evidence. Reuse immutable evaluations keyed by artifact identity and composition config for viewport, diagnostic and export; cache bounded to 512 MiB.

W2 UI: connected expansion, residual and noise parameter groups independently expose their controls when active. Explicit Apply updates the current scope, not inference. P1/P2 diagnostic selection uses the current composition while historical diagnostic files remain unchanged.

W3 worker checkpoint: Android rc5 fixed-32-margin Float32 band accumulates per-tile RGB quantized using Double ties-to-even; float_blend is a separate unquantized experiment. Existing crop/blend unchanged. InferenceConfig resolves legacy presets or explicit overrides; scale uses Kotlin positive rounding and explicit host pixel/memory budget.

W4 adds an independent paper configuration and analyzer v2 before inference scaling. Legacy mode preserves all previous methods. Explicit Android modes override the legacy model-input method; AUTO only enhances RAW_LIKE, and UNCERTAIN is a skip. Paper and actual model input diagnostics are stored separately. Enhancement controls use the rc5 ranges; analysis thresholds are exported. Color guard is independently selectable.

W5: independent border configuration in PaperConfig; BASE edge cleanup after paper enhancement and before inference scaling. V1, V2, V3, shadow, content guards, candidate-only noise diagnostic are independently selectable. All edge diagnostic images use BASE; opaque overlay preview. Cache recomposition never repeats edge preparation. No mutation of original data; preserve skip reasons and actual parameters.
