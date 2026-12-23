# Memory Update Lab

默认模型为 **Qwen3.5-9B-AWQ-4bit**，每批最多处理 4 个连续片段，长边上限 512，记忆上限 2,964 tokens。[历史测评索引](results/README.md) 保留了切换默认版本前的完整记录。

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

### V2 和 V3 提示词对照

默认 `--prompt-version v2` 保留原始提示词。用 `--prompt-version v3` 选择[新版提示词](memory/videoledger_prompts.py)。V3 参考 [VideoLedger 附录 A.1](https://arxiv.org/pdf/2612.22519#page=12) 的片段描述方法，把主体特征、相对位置、相邻动作、画面文字和同期字幕关联到具体时刻，并在整批写入时保留这些对应关系。两个版本共用视觉输入、JSON 结构、批次更新、压缩、冻结记忆 QA 和计分规则。程序拒绝跨提示词版本续跑。

论文表 3 的无回看方案可查询独立的视觉和语音时间线。此实验仍限定一份有容量上限的场景记忆，问答阶段只读该记忆，不读取原视频、独立字幕或中间反馈。实验用于评估提示词的影响，与论文的完整系统和分数不可直接比较。

以下命令在项目根目录执行。先用 `--smoke` 对照验证集前三条视频。另一个固定样本用种子 20261223 在 V2 已完成的视频中按四档时长各抽 4 条，排除前三条。抽样只用完成状态和时长。小样本结果会受已完成视频的选择偏差影响。

```bash
base=results/longvideobench/val753_qwen3.5-9b_awq4_vlgrad-v2_mem2964_1fps_sub_1223c
new=results/longvideobench/paired16_v3_new
python -u -m evaluation.evaluate_lvb --prompt-version v3 --gpus 0 1 \
  --video-list evaluation/lvb_paired16_seed20261223.json --output "$new"
python -m evaluation.paired_lvb --baseline "$base" --compare "$new"
```

配对工具核验采样时间、源帧、字幕、模型配置、题目、选项及答案，再按题统计两版准确率、新版改对题数和改错题数。输出在新版目录的 `paired.json`。历史 V2 基线由多次续跑组成，部分视频使用较早的生成约束。不同 GPU、运行负载和重试次数会影响速度，耗时只用于排查开销。

### 运行与结果

[评测入口](evaluation/evaluate_lvb.py) 只加载 `/data3/ZhangHuayu/datasets/LongVideoBench/lvb_val.json`。验证集包含 753 个视频、1,337 道题。先选空闲 GPU 和新的输出目录，在远端 tmux 中运行。加 `--smoke` 可单独检查清单中前三个视频。

```bash
out=results/longvideobench/val753_qwen3.5-9b_awq4_vlgrad-v2_mem2964_1fps_sub_run01
python -u -m evaluation.evaluate_lvb --gpus 0 1 --output "$out"
python -m evaluation.evaluate_lvb --output "$out" --status
```

- [输入与问答](evaluation/longvideobench.py) 按视频时间戳每秒采一帧，从第 0 秒开始，共取标注时长向下取整后的帧数。记忆中的帧号对应采样秒数。`sampled` 保存原视频解码序号、实际时间和该采样点分配到的字幕。字幕减去起始偏移，短于一秒的字幕按中心扩至一秒，每条在覆盖的采样点中只放一次。
- 每批最多 4 × 64 个采样帧。先用画面和字幕构建记忆，冻结后同一视频的每道题独立读取相同记忆。QA 只比较实际候选字母的下一个 token 分数，记录归一化概率，按选项索引与从 0 开始的 `correct_choice` 比较。准确率按题统计。
- 每条视频的 `.memory.json` 保存完整记忆、反馈与耗时，`.qa.json` 保存各题预测和答案，`.status.json` 保存计分状态。遇到样本失败时停止整轮并保留断点。运行中可用 `--status` 查看已计分题目的统计。结束后以 `summary.json` 的 `complete` 和 `failed` 确认完整性。
- 中断后用 `--resume-from 旧目录 --output 新目录` 续跑。程序核对输入配置、记忆批次、选项和得分，复制通过核验的完整视频，在新目录优先从头重跑失败视频。其余未完成视频也从头运行，旧目录保留。新目录的 `run.json` 列出复用的视频 ID。续跑时不同解码器版本的记录可以共存，如需单一版本从头评测，省略 `--resume-from`。

## 流式视频记忆方法

默认每批读取同一视频中连续的 4 个片段，每段 64 帧。完整批覆盖 256 帧。末段保留所有剩余帧，尾批按实际片段数提交。先完成整条视频的记忆构建，随后才读取题目和选项。

### 批量视觉反馈和记忆更新

单视频和批量入口都支持 `--batch-size 4`，控制每个 GPU 上同一视频同时处理的片段数。多卡按视频分工。设置为 1 时仍然执行下面两个阶段。

1. [视觉评估](evaluation/vsr_smoke.py) 将每个片段构造成独立的一行，按帧标注绝对时间。每行读取同一版历史记忆。模型一次并行生成各自的 `coverage`、`feedback` 和带帧号的 `evidence`。各行独立结束，左侧填充只用于对齐张量。
2. [文本优化](memory/batch_memory.py) 将按时间排序的反馈和冻结记忆交给同一个模型，不再输入图像。即使某段已覆盖，也保留其证据以便判断批内的状态回归。模型决定整体覆盖、事件延续、实体身份和修改内容。每批只调用一次 `Memory.update`，无修改时只推进游标。下一批看到提交后的记忆。

两个阶段的提示词为 `GRADIENT_PROMPT` 和 `OPTIMIZER_PROMPT`。结构规则由 [memory_feedback.py](memory/memory_feedback.py) 提供。例子中一条 665 帧的视频分成 11 段，按 4、4、3 分为三批，最后一段有 25 帧。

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

没有已提交场景时，同一批内的所有片段都使用空历史。此时 [片段与整批提示词](memory/batch_memory.py) 明确要求初始化，[解码约束](inference/constrained_output.py) 只允许 `NOT_COVERED`。视觉反馈进入优化器之前、记忆提交之前都会校验这一点。已存在场景后，模型按实际内容选择以下四个标签。

| 覆盖判断 | 写入行为 |
|---|---|
| `FULLY_COVERED` | 已有记忆足够，跳过写入。 |
| `CONFLICT` | 只有无法确认的差异，保留旧记忆。 |
| `PARTIALLY_COVERED` | 说明缺失或变化，写入新增信息。 |
| `NOT_COVERED` | 初始化空记忆，或记录新情境。 |

[结构化解码](inference/constrained_output.py) 在反馈和记忆修改阶段检查 JSON 字段、括号、同级键唯一性、当前片段帧号、子事件区间和同场景引用。贪心解码逐步选择模型概率最高的合法 token。模型决定是否更新、实体身份、事件连续性和证据内容。程序不会根据名称相似度合并实体，也不会在生成后替换日期。格式合法无法保证画面理解正确。各阶段的 `constrained_steps` 记录首选 token 不合规、改选合法 token 的次数。

[记忆存储](memory/memory_pipeline.py) 再次校验完整回答，按时间合并事件和实体观测。每行反馈最多生成 6144 个新 token，优化器根据输入长度额外预留生成空间。历史记忆不单独截断。新证据日期只能从当前批次反馈明确列出的帧中选取。

报告的 `update_mode` 为 `batched_vlgrad_v2`。旧版 v1 结果可汇总查阅，不能与新版断点混用。`clips` 保存逐段反馈、证据、尺寸和读帧耗时。`batches` 保存每批的起止帧、片段数、覆盖判断、提交结果、事件 ID 和 `evaluator`、`optimizer` 两次调用的计时。跳过写入记为 `skipped`，写入记为 `committed`。批次耗时只计算一次。

### 模型输入与证据保存

视频更新和 QA 共用 `memory_pipeline.memory_text` 生成 `compact_json_ranges_v1`。输入 JSON 去除非必要空白，保留字符串内的空格。只在同一场景、同一实体内合并相邻观测。帧号必须逐一递增，且除 `frame` 外所有字段完全一致。中断、重现、关系变化、事件 ID 变化及同帧多条记录均保留边界。

单帧使用 `frame`，连续帧区间使用 `start_frame` 和 `end_frame`，包含首尾帧。该表示只用于模型输入。检查点及最终报告中保留的实体仍有原始逐帧观测。

### 记忆的 token 上限

每批仍只提交一次全局记忆。默认上限 2,964 tokens 由 [inference_options.py](inference/inference_options.py) 指定，按同一配置下未限长的每条视频最终记忆的 token 数取算术平均，四舍五入为整数。只统计模型使用的紧凑 JSON，不含提示词、视频、反馈日志、题目或答案。上限在整轮运行期间固定，短记忆不补齐。可以用 `--memory-token-budget N` 指定上限，用 `--memory-token-budget 0` 跑无限长基线。不同预算的断点不能混用。

1. 先按原有策略生成候选记忆，用模型 tokenizer 实测。未超限直接提交，无额外模型调用。
2. 超限时，[场景压缩](memory/bounded_memory.py) 将候选文本交给同一个模型，优先把静态布局、重复巡视和普通陈设写成一句话。每个场景保留原键。模型列出需要保留的活动、罕见物体、状态变化和短暂出现的线索，程序原样保留所选记录、被引用事件及具有跨场景实例标识的实体。全局概括和变化日志不变。
3. 每替换一个场景重新计数，只接受实际变短的结果，达标即停。下一批和 QA 读取提交后的同一份记忆。普通背景被概括后，其未选中的细节会丢失。若第一轮不足，再让模型复核至少一个场景，逐项点名可以合并的普通实体和事件，未点名的记录原样保留。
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
