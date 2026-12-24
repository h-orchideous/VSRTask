# Memory Update Lab

## V6 · LongVideoBench-L

[实验记录、版本差异与复现命令](docs/v6-longvideobench-l.md) · [构建记忆](evaluation/v6_capture.py) · [冻结问答](evaluation/v6_qa.py)

独立入口 `evaluation.v6_qa` 默认使用 R2。本机固定 31 条视频的调优结果为 69/93（74.19%）。V6 使用 4 秒窗口保存视觉描述与字幕，按问题检索。

## V5 及原有评测入口

默认模型为 **Qwen3.5-9B-AWQ-4bit**，首段单独建记忆，之后每批最多处理 4 个连续片段。长边上限 512，语义记忆上限 2,964 tokens，LongVideoBench 的字幕原文单独计量。[历史测评索引](results/README.md) 保留了切换默认版本前的完整记录。

## 项目目录

| 目录 | 用途 | 常用入口 |
|---|---|---|
| [memory/](memory/) | 片段反馈、整批判断、场景记忆和压缩 | [覆盖提示词与更新](memory/batch_memory.py) · [写入规则](memory/memory_feedback.py) |
| [inference/](inference/) | 模型配置、AWQ 加载、视觉编码优化和结构化解码 | [默认参数](inference/inference_options.py) · [解码约束](inference/constrained_output.py) |
| [evaluation/](evaluation/) | 视频读取、时序问答、批量运行和结果核验 | [单视频](evaluation/vsr_smoke.py) · [批量评测](evaluation/evaluate_vsr_batch.py) · [tmux](evaluation/vsr_tmux.py) |
| [profiling/](profiling/) | 视觉编码、Prefill、Decode 分阶段计时 | [计时器](profiling/generation_timing.py) · [性能分析](profiling/profile_generation.py) |
| [tests/](tests/) | 单元测试与流程回归测试 | `python -m unittest -q` |
| [results/](results/README.md) | 历史评测、各版本对比和固定长度测速 | [版本与旧路径对照](results/README.md) |

在项目根目录 `memory-update-lab/` 下使用 `qwen35_vlm` 环境。命令以 `python -m 包名.模块名` 启动。例如，查看评测参数可运行 `python -m evaluation.evaluate_vsr_batch --help`。

## LongVideoBench 验证集

默认用 MP4 构建视觉记忆，并按时间把数据集的独立字幕 JSON 写进场景。V5 中字幕只参与时间对齐和冻结后的问答。采样、视觉反馈、分层覆盖判断、场景切换和语义编辑均不使用外部字幕。原本就出现在画面上的文字仍可见。验证集和隐藏答案的测试集均提供字幕，项目的计分入口仅用于验证集。[原论文表 6](https://arxiv.org/pdf/2407.15754#page=7) 分开报告了不同输入模态。

加 `--no-subtitles` 可运行纯画面对照，此时跳过外部字幕文件、时间偏移和字幕归档。两种设置均不转写音频，问题及选项保留原文。`run.json` 与 `summary.json` 中的 `subtitles` 标识本次输入。两种模式应使用不同输出目录，不能跨模式续跑。

### V5 分层判定与场景字幕

LongVideoBench 默认使用 `--prompt-version v5`。此版本保留 V4 的首段独写、四段一批与 2,964 tokens 语义预算。配置和实验对照见 [V5 提示词及判定规则](memory/layered.py) 与 [分层回归测试](tests/test_layered.py)。VSR 入口保持原配置。

```bash
python -u -m evaluation.evaluate_lvb --prompt-version v5 --gpus 4 5 6 \
  --video-list evaluation/lvb_timeline_smoke3.json --output results/longvideobench/layered_v5_new
```

1. 视觉选择策略为 `visual_selection=visual_only_v2`。VLM 查看每秒一帧的全部采样图像和冻结的历史语义记忆，自主划分视觉区间。持续状态或重复运动用一条记录描述，切换、短暂动作、物体转手、状态变化和中断后的重现单独记录。每段至少一条，没有固定条数、必选首尾帧或字幕锚点。
   - `clips[].evidence` 保存模型原始输出。`frame` 和 `end_frame` 是闭区间的起止采样帧，瞬间两者相等。区间按时间排序，允许空隙，不允许重叠或越过片段边界。`fact` 描述主体和动作，`context` 补充新细节，无新增时可为空。
   - [记忆更新器输入](memory/layered.py)只在同一片段内对 `fact` 和 `context` 都逐字相同的描述去重。首尾相接的区间合并，间隔后再次出现的区间保留独立起止帧和完整描述。例如拿杯、放下、又拿杯会保留三段。文字相似、实体身份和事件连续性由模型判断。
2. 在 `clips[].layers` 和 `batches[].layers` 查看模型对场景、事件、实体、状态的独立判定。四个取值是 `GAP`（确有缺口）、`COVERED`（已有记录）、`UNCERTAIN`（证据不确定）、`ABSENT`（无相关证据）。首批之后，编辑器在 `batches[].layer_basis` 分别说明每层的判断依据。片段标记缺口时，整批可以确认缺口、说明匹配的旧证据后改判已覆盖、或标为不确定，不能直接标为无关。仍有缺口时禁止整批跳过。事件缺口必须有事件修改，实体或状态缺口必须有实体观测。程序校验结构与判定一致性，身份、场景归属和语义相似性由模型判断。
3. V5 的 `scene_subtitles_v3` 将字幕直接保存在 `memory.scenes.<场景名>.subtitles[]`，与 `description`、`events`、`entities` 和 `time_ranges` 并列。每条字幕记录原文 `text`、视频相对秒数 `start_s` 和 `end_s`、对应的采样帧 `frame`。无字幕的场景省略此字段。[示例](results/longvideobench/scene_subtitles_v3_1224/example.memory.json)
4. 编辑器根据视觉反馈写入带时间的事件、阶段与实体观测，并用 `scene_spans` 指定场景切换。首个区间从批次起点开始，这个边界无需单独描述。后续切换必须引用视觉证据帧。程序在语义编辑和压缩完成后，用字幕时间对应的采样帧查找所属场景区间，原文只写一次。该帧没有视觉证据也会保存字幕，既不会强制模型补写，也不会把字幕改挂到最近的证据帧。连续批次的同一场景合并访问区间，离开再返回会新增区间。字幕跨越镜头时保留完整时间，问答可检查其他场景的同期事件。完成后核验字幕原文、时间、帧号、数量及场景归属。
5. 场景和实体更新、语义压缩均不接收或改写历史字幕。即使语义判断为已覆盖，新字幕也会保存。语义预算不含字幕和访问区间。原始视觉区间仅保存在 `clips[].evidence` 供排查。冻结记忆和问答输入均不含 `timeline`，回答取决于事件和实体记录保留的细节。[归属逻辑和 QA 提示词](memory/scene_subtitles.py)
6. 不同 `visual_selection` 策略的结果不能混合续跑。旧版 `scene_subtitles_v1` 和 `scene_subtitles_v2` 的记录仍可读取和核验，不能与新格式混合续跑。[固定旧版语义内容的格式回放](results/longvideobench/scene_subtitles_v3_1224/summary.json) 只衡量 token 数及字幕完整性，不计分。

[三条视频的去重对照报告](results/longvideobench/visual_dedup_v4_1224/report.md) 记录了四种视觉选择策略。默认使用 `visual_only_v2`，保留有间隔的重复动作。

#### 字幕关联题对照

[20 道验证题的逐题报告](results/longvideobench/subtitle20_1224/report.md) 包含 V4 与旧版 V5 的带字幕对照。复用同一组视频时，将上面命令中的 `--video-list` 设为 `results/longvideobench/subtitle20_1224/videos.json`。每次运行指定新输出目录。

只检查问答时的字幕位置，可在 GPU 会话中运行以下命令。`--source` 指向已经完成的 V5 评测目录。两种排列共用问答提示词，使用相同的冻结画面与字幕，不重新读视频。

```bash
python -u -m evaluation.subtitle_ablation \
  --source results/longvideobench/subtitle20_1224/v5 \
  --output results/longvideobench/subtitle_placement_new
```

### V4 场景时间线

用 `--prompt-version v4` 启用 [V4 提示词与时间线](memory/scene_timeline.py)。省略参数运行 V5。下面是本次验证用的三条视频，分别检查字幕找物体、画面找字幕、字幕找动作。请用空闲卡和新的输出目录在 tmux 中运行。

```bash
python -u -m evaluation.evaluate_lvb --prompt-version v4 --gpus 4 5 6 \
  --video-list evaluation/lvb_timeline_smoke3.json --output results/longvideobench/timeline_v4_new
```

首段单独建立记忆，以后最多四段共享批前的语义记忆，每批统一提交一次。视觉模型只看当前片段，字幕按原始起止时间对齐附近的采样图像。每个带字幕的采样帧和片段首尾都必须有对应的视觉描述，模型可以额外记录无字幕的动作与转场。每批编辑器根据反馈中的视觉事实和字幕划分场景，`batches[].scene_spans` 记录模型给出的起始帧与场景名。问答前不向模型提供问题或选项。

| 位置 | 用途 |
|---|---|
| `memory.global_summary` | 整段视频的概括 |
| `memory.scenes.<场景名>.events` 和 `entities` | 分别记录事件发展和实体状态，V4 去掉了独立的 `change_log` |
| `memory.scenes.<场景名>.time_ranges` | 该场景在视频中的分段时间范围，帧号从 0 开始，1 FPS 下对应秒数 |
| `memory.scenes.<场景名>.timeline` | 按时间记录视觉描述 `visual` 和对应的 `cues`，每条字幕包含原文、起止秒数和实际分配的采样帧号 |
| `timeline[].event_ids` 和 `entity_ids` | 同场景内时间相交的事件和有同期观测的实体。空列表表示没有对应的结构化记录 |

连续采样帧的视觉描述完全相同时合并并保留每条字幕。语义判断为 `FULLY_COVERED` 时仍提交时间线，`outcome=skipped` 只表示语义层未改动。2,964 tokens 的预算只约束语义记忆。时间线随视频增长，更新阶段不回传历史时间线。QA 读取完整冻结记忆，按时间在各场景间定位字幕和画面，超出模型上下文时会报错。1 FPS 可能错过短动作，实际采样帧也可能落在很短的字幕时间区间之外。配对成功只证明该帧有视觉描述，不能保证描述准确。

### V2 和 V3 提示词对照

指定 `--prompt-version v2` 使用 V2 视觉反馈和编辑提示词。用 `--prompt-version v3` 选择[新版提示词](memory/videoledger_prompts.py)。V3 参考 [VideoLedger 附录 A.1](https://arxiv.org/pdf/2612.22519#page=12) 的片段描述方法，把主体特征、相对位置、相邻动作、画面文字和同期字幕关联到具体时刻，并在整批写入时保留这些对应关系。两个版本共用视觉输入、JSON 结构、批次更新、压缩、冻结记忆 QA 和计分规则。程序拒绝跨提示词版本续跑。

论文表 3 的无回看方案可查询独立的视觉和语音时间线。当前版本将场景与字幕原文放在同一份全局记忆中。问答阶段只读取这份冻结记忆，不再访问原视频、字幕源文件或中间反馈。实验用于评估提示词的影响，与论文的完整系统和分数不可直接比较。

以下命令在项目根目录执行。先用 `--smoke` 对照验证集前三条视频。另一个固定样本用种子 20261223 在 V2 已完成的视频中按四档时长各抽 4 条，排除前三条。抽样只用完成状态和时长。小样本结果会受已完成视频的选择偏差影响。

```bash
base=results/longvideobench/paired16_v2_new
new=results/longvideobench/paired16_v3_new
python -u -m evaluation.evaluate_lvb --prompt-version v2 --gpus 0 1 \
  --video-list evaluation/lvb_paired16_seed20261223.json --output "$base"
python -u -m evaluation.evaluate_lvb --prompt-version v3 --gpus 0 1 \
  --video-list evaluation/lvb_paired16_seed20261223.json --output "$new"
python -m evaluation.paired_lvb --baseline "$base" --compare "$new"
```

配对工具核验采样时间、源帧、字幕、模型配置、题目、选项及答案，再按题统计两版准确率、新版改对题数和改错题数。输出在新版目录的 `paired.json`。历史 V2 基线由多次续跑组成，部分视频使用较早的生成约束。不同 GPU、运行负载和重试次数会影响速度，耗时只用于排查开销。

### 运行与结果

[评测入口](evaluation/evaluate_lvb.py) 只加载 `/data3/ZhangHuayu/datasets/LongVideoBench/lvb_val.json`。验证集包含 753 个视频、1,337 道题。先选空闲 GPU 和新的输出目录，在远端 tmux 中运行。加 `--smoke` 可单独检查清单中前三个视频。

```bash
out=results/longvideobench/val753_qwen3.5-9b_awq4_vlgrad-v5_scene-subs-v3_mem2964_1fps_sub_run01
python -u -m evaluation.evaluate_lvb --gpus 0 1 --output "$out"
python -m evaluation.evaluate_lvb --output "$out" --status
```

- [输入与问答](evaluation/longvideobench.py) 按视频时间戳每秒采一帧，从第 0 秒开始，共取标注时长向下取整后的帧数。记忆中的帧号对应采样秒数。`sampled` 保存原视频解码序号和实际时间。
- V2 和 V3 的 `memory.subtitles` 按片段保存字幕，V4 把字幕放在场景时间线。每条字幕含相对视频起点的起止秒数 `start_s`、`end_s` 与原文 `text`。按字幕中点附近的采样帧归入一个片段，跨界只记一次。小于一秒的字幕仅在对齐画面时扩展匹配范围，结尾采样点之后的有效字幕归入末段。
- 每批提交时追加字幕，画面已覆盖也会保留字幕。V5 视觉评估读取历史语义记忆和当前片段画面。优化器使用历史语义记忆与视觉反馈。V2 至 V4 仍按旧设置使用字幕。历史字幕原文不反复输入更新模型，场景压缩也不会改写它。每道题都读取完整的语义记忆和字幕原文。超出模型上下文时报告错误。
- 每批最多 4 × 64 个采样帧。先用画面和字幕构建记忆，冻结后同一视频的每道题独立读取相同记忆。QA 只比较实际候选字母的下一个 token 分数，记录归一化概率，按选项索引与从 0 开始的 `correct_choice` 比较。准确率按题统计。
- 每条视频的 `.memory.json` 保存完整记忆、反馈与耗时，`.qa.json` 保存各题预测和答案，`.status.json` 保存计分状态。遇到样本失败时停止整轮并保留断点。运行中可用 `--status` 查看已计分题目的统计。结束后以 `summary.json` 的 `complete` 和 `failed` 确认完整性。
- 中断后用 `--resume-from 旧目录 --output 新目录` 续跑。程序核对输入配置、记忆批次、选项和得分，复制通过核验的完整视频，在新目录优先从头重跑失败视频。其余未完成视频也从头运行，旧目录保留。新目录的 `run.json` 列出复用的视频 ID。续跑时不同解码器版本的记录可以共存，如需单一版本从头评测，省略 `--resume-from`。

## 流式视频记忆方法

每段 64 帧。先只读取首段并立即提交初始记忆。之后默认每批读取连续的 4 个片段，共 256 帧，分别对比同一份批前语义记忆，累计四条反馈后统一更新。末段保留所有剩余帧，尾批按实际片段数提交。先完成整条视频的记忆构建，随后才读取题目和选项。

### 批量视觉反馈和记忆更新

单视频和批量入口都支持 `--batch-size 4`，控制每个 GPU 上同一视频同时处理的片段数。多卡按视频分工。设置为 1 时仍然执行下面两个阶段。

1. [视觉评估](evaluation/vsr_smoke.py) 将每个片段构造成独立的一行，按帧标注绝对时间。每行读取同一版历史语义记忆。模型一次并行生成各自的 `coverage`、`feedback` 和带帧号的 `evidence`。各行独立结束，左侧填充只用于对齐张量。
2. [文本优化](memory/batch_memory.py) 将按时间排序的反馈和冻结记忆交给同一个模型，不再输入图像。即使某段已覆盖，也保留其证据以便判断批内的状态回归。模型决定整体覆盖、事件延续、实体身份和修改内容。每批只调用一次 `Memory.update`，语义无修改时仍推进游标并保存本批字幕。下一批看到提交后的语义记忆。

两个阶段的提示词为 `GRADIENT_PROMPT` 和 `OPTIMIZER_PROMPT`。结构规则由 [memory_feedback.py](memory/memory_feedback.py) 提供。例子中一条 665 帧的视频分成 11 段，按 1、4、4、2 分为四批，最后一段有 25 帧。

### 分辨率与量化

[推理配置](inference/inference_options.py) 由单视频和批量入口共用。默认 `--batch-size 4 --max-side 512 --quantization awq`。显式指定 `--quantization bf16` 可使用本地 Qwen3.5-9B 原始模型。

- OpenCV 解码后通过 `INTER_AREA` 等比缩小，小于上限的帧不放大。视觉网格步长为 32 像素。640×480 输入缩为 512×384，每帧 192 个视觉 token，每个完整片段 12,288 个。原始分辨率对应 19,200 个。更低分辨率可能损失小物体、文字等细节。
- [视觉位置编码](inference/vision_batch.py) 用 Triton 合并旋转位置编码运算，保留 FP32 中间计算和逐帧独立注意力。不同长度的图像序列使用原实现。[循环层](inference/recurrent_decode.py) 在单 token 解码时用 CUDA Graph 重放，按生成请求新建显存池，各层顺序复用。每张卡运行一个独立进程。此模式依赖 CUDA、BF16、Triton 和 PyTorch 的 INT4 CUDA 算子，已在本地 PyTorch 2.6.0、RTX 4090 上验证。
- `--max-side 0` 保留原始尺寸。`--quantization bf16` 关闭量化。两个参数可独立调整。视频帧数量、帧编号和时间顺序不受这两个参数影响。
- 报告的 `inference`、`qa_inference`、`quantized_layers` 与片段的 `source_size`、`frame_size`、`padded_size`、`visual_tokens` 用于核对实际输入。尺寸顺序为宽、高。批量续跑检查配置，拒绝混用缺少推理配置的旧断点或不同设置的结果。
- 默认启用 PyTorch 的 `expandable_segments:True` 来减少不同批次输入长度变化带来的显存碎片。启动时显式指定的分配器配置优先。
- `evaluator`、`optimizer` 和 `qa_timing` 分别保存本次模型调用的 `peak_allocated_gib`（PyTorch 活跃张量峰值）及 `peak_reserved_gib`（含分配器缓存）。汇总取每个阶段的最大值。显存随历史长度、输入画幅和实际批大小变化。配置不限定显存上限。旧配置的断点需使用原参数恢复。

### 社区 AWQ 预量化模型

`--quantization awq` 从 `/data1/ZhangHuayu/models/Qwen3.5-9B-AWQ-4bit` 读取 [cyankiwi/Qwen3.5-9B-AWQ-4bit](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit/tree/e4d2d39cede8c5d1716d824cd843e2889c648083)。[加载器](inference/awq_checkpoint.py) 按索引读取 200 个对称 4-bit 线性层，每组 32 个权重。解码时重排原有整数编码并使用原缩放系数。长输入使用由相同量化权重一次性还原的 BF16 副本，占用额外显存。视觉塔、词嵌入和输出头来自该仓库的 BF16 参数。沿用项目的视觉优化及 CUDA Graph。测得的时间反映这套运行方式。

```bash
hf download cyankiwi/Qwen3.5-9B-AWQ-4bit --revision e4d2d39cede8c5d1716d824cd843e2889c648083 \
  --local-dir /data1/ZhangHuayu/models/Qwen3.5-9B-AWQ-4bit
python -m evaluation.vsr_tmux --session vsr-awq-smoke --smoke --output results/vsr_10mins/smoke3_qwen3.5-9b_awq4_vlgrad-v2_mem2964_run01 \
  --gpus 3 5 6 --quantization awq
```

### 整批的覆盖判断与写入

只有首段使用空历史。此时 [片段与整批提示词](memory/batch_memory.py) 明确要求初始化，[解码约束](inference/constrained_output.py) 只允许 `NOT_COVERED`。视觉反馈进入优化器之前、记忆提交之前都会校验这一点。已存在场景后，模型按实际内容选择以下四个标签。

| 覆盖判断 | 写入行为 |
|---|---|
| `FULLY_COVERED` | 已有记忆足够，跳过写入。 |
| `CONFLICT` | 只有无法确认的差异，保留旧记忆。 |
| `PARTIALLY_COVERED` | 说明缺失或变化，写入新增信息。 |
| `NOT_COVERED` | 初始化空记忆，或记录新情境。 |

[结构化解码](inference/constrained_output.py) 在反馈和记忆修改阶段检查 JSON 字段、括号、同级键唯一性、当前片段帧号、子事件区间和同场景引用。贪心解码逐步选择模型概率最高的合法 token。模型决定是否更新、实体身份、事件连续性和证据内容。程序不会根据名称相似度合并实体，也不会在生成后替换日期。格式合法无法保证画面理解正确。各阶段的 `constrained_steps` 记录首选 token 不合规、改选合法 token 的次数。

[记忆存储](memory/memory_pipeline.py) 再次校验完整回答，按时间合并事件和实体观测。每行反馈最多生成 6144 个新 token，优化器根据输入长度额外预留生成空间。历史记忆不单独截断。新证据日期只能从当前批次反馈明确列出的帧中选取。

报告的 `update_mode` 为 `first_clip_then_batched_vlgrad`。旧版 v1、v2 结果可汇总查阅，不能与新版断点混用。`clips` 保存逐段反馈、证据、尺寸和读帧耗时。`batches` 保存每批的起止帧、片段数、覆盖判断、提交结果、事件 ID 和 `evaluator`、`optimizer` 两次调用的计时。语义编辑跳过时记为 `skipped`，写入时记为 `committed`。`subtitle_count` 是本批追加的字幕条数。`summary_update` 为空表示沿用之前的全局概括。最终概括在 `memory.global_summary`。批次耗时只计算一次。

### 模型输入与证据保存

视频更新和 QA 共用 `memory_pipeline.memory_text` 生成 `compact_json_ranges_v1`。输入 JSON 去除非必要空白，保留字符串内的空格。只在同一场景、同一实体内合并相邻观测。帧号必须逐一递增，且除 `frame` 外所有字段完全一致。中断、重现、关系变化、事件 ID 变化及同帧多条记录均保留边界。

单帧使用 `frame`，连续帧区间使用 `start_frame` 和 `end_frame`，包含首尾帧。该表示只用于模型输入。检查点及最终报告中保留的实体仍有原始逐帧观测。

### 记忆的 token 上限

每批只提交一次全局记忆。LongVideoBench 报告中，`semantic_memory_tokens` 统计受限的语义记忆，`memory_tokens` 统计包含字幕的完整 QA 记忆。语义记忆默认上限 2,964 tokens 由 [inference_options.py](inference/inference_options.py) 指定，按同一配置下未限长的每条视频最终记忆的 token 数取算术平均，四舍五入为整数。只统计模型使用的紧凑 JSON，不含提示词、视频、反馈日志、题目或答案。上限在整轮运行期间固定，短记忆不补齐。可以用 `--memory-token-budget N` 指定上限，用 `--memory-token-budget 0` 跑无限长基线。不同预算的断点不能混用。

1. 先按原有策略生成候选记忆，用模型 tokenizer 实测。未超限直接提交，无额外模型调用。
2. 超限时，[场景压缩](memory/bounded_memory.py) 将候选文本交给同一个模型，优先把静态布局、重复巡视和普通陈设写成一句话。每个场景保留原键。模型列出需要保留的活动、罕见物体、状态变化和短暂出现的线索，程序原样保留所选记录、被引用事件及具有跨场景实例标识的实体。全局概括和变化日志不变。
3. 每替换一个场景重新计数，只接受实际变短的结果，达标即停。下一批和 QA 共用已提交的语义部分。普通背景被概括后，其未选中的细节会丢失。若第一轮不足，再让模型复核至少一个场景，逐项点名可以合并的普通实体和事件，未点名的记录原样保留。
4. 两轮后仍略超预算时，若压缩场景描述有机会达标，让模型进一步缩写描述。该步骤保留所有场景键、现存事件、实体、全局概括和变化日志，描述中独有的细节可能损失。用 tokenizer 实测是否达标。无法满足上限时保留原记忆并报错。

优化器为同一场景连续生成完全相同的新事件或循环事件序列时，解码器比对时间、事件文本和阶段信息，只忽略新事件的临时 ID。有循环的草稿整份作废。启用恢复时，模型读相同的历史和反馈，使用针对重复的提示重新生成。不同时间的真实重现不会仅因文字相同而被判为循环。

报告中每批的 `compression` 保存上限、前后 token 数、概括的场景名及调用耗时。压缩耗时计入 `update_s`，同时在 `compression_generation` 中单列。

### 结构化记忆

每个视频维护一份 `event_memory_v5`。VLM 读取整份历史记忆和当前视频片段，返回覆盖判断、理由和需要修改的字段。系统校验后一次提交，未提及的记录保持原样。QA 仅读取最终冻结的 `memory`。

| 路径 | 保存的内容 |
|---|---|
| `global_summary` | 一段从视频开头到当前时刻的自然语言概括。叙事推进时返回完整修订稿。 |
| `scenes[场景].description` | 环境与布局。同一地点再次出现时沿用原场景键。 |
| `scenes[场景].events` | 发生了什么。主事件有 ID、起止帧、经过和结果。可在 `phases` 中按名称记录子事件的起止帧和概括。 |
| `scenes[场景].entities` | 有哪些人或物。每个实体保存身份与外观描述，以及按时间排列的位置、状态和关系观测 `observations`。 |
| `change_log` | VLM 明确确认的变化及其证据帧。程序不从文本差异推断变化。 |

事件和实体可以独立更新。例如，第 10 帧的手机在书桌左侧，第 82 帧再次看到它时在右侧。若镜头没有拍到移动过程，模型可以只更新位置，保留旧观测，不虚构移动者和移动事件。

```json
{
  "coverage": "PARTIALLY_COVERED",
  "reason": "第 10 帧手机在书桌左侧，第 82 帧可见同一部手机在右侧。",
  "global_summary": "",
  "scenes": {
    "书房": {
      "description": "",
      "events": [],
      "entities": {
        "手机": {
          "description": "",
          "observations": [
            {"frame": 82, "aspect": "location", "relation": "位于", "reference": "书桌右侧"}
          ]
        }
      }
    }
  },
  "change_log": [{"frame": 82, "change": "书房手机的位置从书桌左侧变为右侧。"}]
}
```

- 事件发生进展时，模型沿用同场景的已有 ID，并修订完整事件描述。程序保留起点及未修改的子事件。新事件用临时 ID，如 `e0`。提交时按开始帧排序并分配永久 ID。日志中 `added_event_ids` 与 `revised_event_ids` 分别列出新增和修订的事件。仅修改实体时，两者均为空，`outcome` 仍是 `committed`。
- 观测可通过 `event_id` 关联本次修改的同场景事件，证据帧必须在该事件范围内。独立观测省略该字段。场景名由外层提供，事件内部不再复制实体清单。
- 实体键只在所属场景内有效。例如厨房和洗衣间可各自有一个 `sink`。同一场景内的不同实例由 VLM 指定不同键。跨场景有明确连续性时，VLM 可在实体上标注相同的 `instance_id`。程序保留各场景的观测，不按名称合并。可选显示名 `entity` 与键相互独立。`aspect` 接受任意非空文本。
- `FULLY_COVERED` 和 `CONFLICT` 时返回 `global_summary=""`、`scenes={}` 和 `change_log=[]`。问答和断点续跑均使用 `event_memory_v5`。

VSR 默认使用 VSI-SUPER-Recall 的 10 分钟测试集，60 个视频由 `test_10mins.parquet` 指定。下方命令使用本地 qwen35_vlm 环境。

```bash
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=4 python -m evaluation.vsr_smoke --sample 00000000 --output vsr_full_memory.json
```

### 独立问答评测

评测从已保存的 memory 字段读取全部记忆，在输入端禁用截断，并检查完整提示加输出预留量是否能放入模型上下文。超限时报告错误。VSR 题目、选项和答案仅在评测环节读取。

VSR 四选一提示词为 [temporal_qa.py](evaluation/temporal_qa.py) 的 `VSR_QA_PROMPT`。问答时在完整冻结记忆之外，按绝对帧号生成跨场景证据索引，含实体观测、事件、阶段和变化记录。若题目中目标的词出现在记录里，索引仅列出这些候选记录，否则列出全部。词命中只帮助定位，目标是否相符由模型判断。问答阶段不回写记忆，也不读取视频或原始反馈。

模型先引用证据 ID，再选最可能的字母。只有引用记录中明确出现的选项地点参与先后约束。没有直接对应的地点记为 `unmapped`，仍保留原始证据。每个地点采用最早引用，时间重叠、同帧和缺失记录不强推顺序。模型在逆序对最少的选项中选择，若全部有冲突，报告会标出。问答报告的 `prediction` 保存按时间排列的 `sightings`、各选项的 `order_violations` 和 `allowed_answers`，`reason` 由引用记录生成。该检查无法补回漏检的物体或保证语义匹配正确。

```bash
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=4 python -m evaluation.vsr_smoke --sample 00000000 --score-memory vsr_full_memory.json --output vsr_full_qa.json
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=4 python -m evaluation.vsr_smoke --ask-memory vsr_full_memory.json --question '视频中出现过哪些场景？'
```

官方 10 分钟集的批量入口为 `python -m evaluation.evaluate_vsr_batch --output results/new_run --gpus 4 5 6 7`。首条流程失败会保存样本异常并停止所有分片。按输出字母与标准答案精确匹配计分，答错或未按要求输出选项均不得分。

### 在 tmux 中运行并查看日志

在远端的 `qwen35_vlm` 环境使用 [vsr_tmux.py](evaluation/vsr_tmux.py) 启动新实验。先检查空闲 GPU，每次使用新的目录和会话名。启动脚本会打印连接命令。

```bash
python -m evaluation.vsr_tmux --session vsr-run01 --output results/vsr_10mins/full60_qwen3.5-9b_awq4_vlgrad-v2_mem2964_run01 --gpus 4 5 6
tmux attach -t vsr-run01
```

默认展示 `progress` 窗口，记录当前阶段、提交帧、各题结果和累计准确率。`logs` 窗口跟踪样本原始日志，`evaluation` 窗口运行测评进程。按 `Ctrl+b` 后按 `w` 选择窗口，按 `Ctrl+b` 后按 `d` 分离。重新连接服务器后使用同一条 attach 命令。加 `--smoke` 只跑 0、1、2 号。

已在其他终端运行的任务可用 `python -m evaluation.vsr_tmux --session vsr-view --watch --output results/new_run` 单独查看进度和日志。该命令不会将原有进程迁入 tmux。

调试提示词时固定使用官方编号 0、1、2。运行 `python -m evaluation.evaluate_vsr_batch --smoke --output results/smoke_012 --gpus 4`，每轮指定新的结果目录。

不依赖 GPU 的流程和记忆回归测试可用 `python -m unittest -v` 运行。

### 中断后继续

批量任务使用 `<sample>.partial.json`。生成反馈后先原子保存 `pending_batch` 和未更新的记忆，优化成功后提交整批并清空待处理反馈。全片完成后由正式记忆报告替代。通过 `--resume-from` 指定上次运行目录、`--output` 指定新目录。恢复时重新核对帧范围，已保存的反馈不再经过视觉模型。批大小、分辨率、量化或更新模式不同的断点不可混用。

### 正式评测与三阶段计时

先独立完成 0、1、2 三条验证。固定版本后创建新的空目录，从第一帧运行 60 条，不加 `--resume-from`，不复用验证评分。若需要改代码或人工恢复，该目录作为调试记录保留，重新验证后另起一轮正式评测。

`--repair-failures` 仅在当前阶段生成无效时，将原回复存入 `recovery/`，保持已提交记忆不变，自动重试至多两次。仍失败时停止任务并保留断点。答错不会触发重试。

运行 `python -m evaluation.summarize_vsr <本轮目录>` 核对清单、帧号覆盖、冻结记忆和预测一致性。运行期间加 `--running`，汇总 0、1、2 时加 `--smoke`。汇总文件 `run_summary.json` 的 `timing` 给出有完整计时的视频数、均值和中位数。每条的 `total_s` 是下面三个阶段的和，单位为秒。

| 字段 | 范围 |
|---|---|
| `read_s` | 逐段累计 OpenCV 打开视频、读取解码、等比缩放、颜色转换及 PIL 图像构造 |
| `update_s` | 历史序列化与输入准备、图像处理、模型推理与解码、内存中的记忆提交 |
| `qa_s` | 问题和冻结记忆的输入准备、问答生成及解码 |

`generation_s` 和 `local_write_s` 为记忆更新的子项。失败尝试 `retry_s` 和生成后的回复校验 `validation_s` 另列。模型加载、人工暂停、结果文件读写和题目加载不计入三阶段。未完整计时或通过离线恢复的样本不计入均值。四卡按视频分工，单视频净耗时与整批墙钟时间分别统计。

### VLM 内部耗时

[计时器](profiling/generation_timing.py) 在 CUDA 阶段边界同步，按墙钟时间记录单卡上一次贪心生成。每批的 `evaluator`、`optimizer` 及独立问答的 `qa_timing` 都保存以下字段。批量汇总的 `memory_generation`（视觉评估）、`optimizer_generation`（文本优化）、`qa_generation`（问答） 分别报告成功调用次数、总量、均值、总时间占比和 Decode 吞吐。旧记录没有完整计时或由离线恢复写入时跳过。

| 字段 | 口径 |
|---|---|
| `vision_encode_s` | 视觉编码器前向计算，包含视觉特征合并。纯文本调用记为 0 |
| `prefill_s` | 模型首次前向至得到首个 token 的 logits，扣除其中的视觉编码，包括多模态融合和建立缓存 |
| `token_decode_s` | 首次 logits 就绪至生成结束，包含选词、后续增量前向、结构约束与停止判断。视频读帧仍用 `decode_s` |
| `generate_setup_s` | generate 内部首次模型前向之前的准备，扣除已单列的视觉编码 |
| `text_decode_s` | 输出 token ID 转回文本及少量计时收尾开销 |

这五项之和等于 `generate_decode_s`。输出速度按生成 token 总数除以 `token_decode_s` 总和计算，含结束标记。阶段占比的分母为 `generate_decode_s` 总和。图像缩放、提示词构建、送入 GPU 和生成后校验均在此分母之外。

要单独分析一批的模型耗时，可以运行 [profile_generation.py](profiling/profile_generation.py)。它在合成帧预热后处理实际视频的连续片段，不读题、不评分。输出路径应为新文件。

```bash
python -m profiling.profile_generation --video /path/to/video.mp4 --clips 4 --output results/profile/clip.json
```
