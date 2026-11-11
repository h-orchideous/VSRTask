# VSRTask

VSRTask is a streaming anomaly-event memory system for long-video spatial
recall. The canonical release is **v4**: Qwen3.5-9B provides visual K/V
features, semantic event descriptions, and final multiple-choice QA, while a
small PatchDiff network decides which frames should enter explicit memory.

The downstream VSR question is hidden during detection and memory writing. It
is introduced only after the complete chronological memory has been assembled.

## Canonical V4 Configuration

| Component | Fixed v4 setting |
|---|---|
| Video sampling | Stored official videos decoded sequentially at 1 FPS |
| Feature backbone | `/data1/ZhangHuayu/models/Qwen3.5-9B` |
| PatchDiff checkpoint | `/data1/ZhangHuayu/checkpoints/vsr_patch_diff_qwen35_1_377_epoch10_4gpu/checkpoint-10.pt` |
| Detector input | Current frame plus seven preceding frames |
| Captured Qwen layers | 8 full-attention layers; recurrent linear-attention states are excluded |
| PatchDiff threshold | `1.0` |
| Spatial score | Mean of the highest 5% patch scores after mean layer fusion |
| Event policy | Every threshold crossing is an independent event; no Top-K, temporal merge, or event cap |
| Semantic writer | Qwen3.5-9B, schema v3, query-independent |
| QA memory view | Compact ordered structured JSON |
| QA retrieval | All events; no question-entity filtering and no post-write score filtering |
| QA decoding | Deterministic, thinking disabled, exactly one constrained `A/B/C/D` token |

The fixed entry point is `pipelines/v4/official_vsr.sh`; its complete machine
configuration is also recorded in `pipelines/v4/config.json`.

## End-to-End Architecture

```text
1 FPS long video
  -> decode one current frame
  -> frozen Qwen3.5 visual K/V extraction
  -> append K/V to an 8-frame causal queue
  -> temporal PatchDiff prediction for the current frame
  -> layer mean -> Top-5% patch mean -> frame anomaly score
  -> score >= 1.0: atomically enqueue one event
  -> Qwen3.5 semantic writer on clean source pixels
  -> chronological schema-v3 event memory
  -> compact structured-JSON projection
  -> question + options + full ordered memory
  -> Qwen3.5 constrained A/B/C/D answer
```

### PatchDiff Detector

Qwen processes every frame independently. The most recent eight independently
extracted K/V tensors are then consumed together by PatchDiff:

```text
K, V: [B, 8, L, P, D]
```

For each fixed Qwen layer `l` and visual patch `p`, K and V are concatenated,
projected to hidden size 256, and treated as one length-8 temporal sequence.
Different layers and spatial patches do not attend to each other inside this
detector. A two-layer causal Transformer returns only its last temporal token:

```text
[KV(t-7,l,p), ..., KV(t,l,p)] -> score(t,l,p)
output: [B, L, P]
```

The positive target is the cached edited-versus-clean K/V difference magnitude
for the current frame:

```text
target[l,p] = sqrt(0.5 * (
    mean(delta_K[l,p,:]^2) + mean(delta_V[l,p,:]^2)
))
```

Clean negative windows use an all-zero target. Training minimizes MSE between
the predicted and target `[L,P]` maps. Only the current/last frame is supervised;
the preceding seven frames are temporal context. During streaming inference,
old K/V tensors are read from the queue and are not recomputed.

At inference, negative predictions are clamped to zero, the 8 Qwen layer maps
are averaged, and the frame score is the mean of the highest 5% spatial patch
scores. A frame score of at least `1.0` immediately creates an event.

### Evidence And Semantic Writing

For each detected event, the detector persists:

- frame index, timestamp, score, and threshold margin;
- original source frame;
- red Top-5% token overlay for human auditing;
- selected visual-token indices and token grid.

The overlay is **not** sent to the semantic model. The writer receives the
original frame and, when available, an unmodified crop centered on the
highest-scoring source-image token. Its prompts request visible facts only:

1. identify the unusual foreground object;
2. ground it relative to a visible support, container, furniture item, or
   surface;
3. describe the overall scene and background;
4. inventory visible physical objects and counts.

It must not infer the hidden question, an unseen cause, or a temporal change.
Malformed or incomplete generations are retried and validated before a queue
item can move to `done`.

Each effective semantic event follows schema v3:

```json
{
  "event_id": 1,
  "temporal_order": 1,
  "peak_frame": 216,
  "peak_seconds": 216.0,
  "peak_score": 1.386,
  "episodic_memory": {
    "semantic_schema_version": 3,
    "anomaly": {
      "entity": "Pikachu plush toy",
      "description": "a yellow Pikachu plush toy",
      "count": 1
    },
    "placement": {
      "relation": "inside",
      "anchor": "a trash can",
      "text": "inside a trash can",
      "status": "direct"
    },
    "context": {
      "scene": "bedroom",
      "summary": "a trash can beside a bed",
      "objects": [
        {"name": "trash can", "count": 1},
        {"name": "bed", "count": 1}
      ]
    }
  }
}
```

Detection and semantic workers communicate through atomic
`pending -> processing -> done` renames. Producers can run on separate GPUs
from the semantic consumer. Finalization sorts completed events by
`peak_frame`, preserves every event, and writes one memory JSON per video.

### Final QA Strategy

V4 does not pass a JSON filename to Qwen. It loads the per-video semantic JSON,
projects every event into a compact object, serializes that complete object as
JSON text, and inserts the text into the QA prompt:

```json
{
  "memory_type": "ordered_anomaly_events",
  "events": [
    {
      "order": 1,
      "frame": 216,
      "time_seconds": 216.0,
      "anomaly": {
        "entity": "Pikachu plush toy",
        "description": "a yellow Pikachu plush toy",
        "count": 1
      },
      "placement": {
        "relation": "inside",
        "anchor": "a trash can",
        "text": "inside a trash can",
        "status": "direct"
      },
      "context": {
        "scene": "bedroom",
        "summary": "a trash can beside a bed"
      }
    }
  ]
}
```

Detector metadata, image paths, patch indices, raw model responses, duplicated
legacy fields, and the full object inventory are omitted from the QA view. All
events are retained in chronological order; v4 does not perform entity-based
retrieval because the same memory interface is intended to remain usable for
future VSR and VSC tasks.

The effective QA instruction is:

```text
You are answering a video temporal-order multiple-choice question from an
event memory. The memory was created before seeing the question and is already
ordered by video time. Some detected events can be irrelevant or missing.
Match the entity named in the question to the event descriptions, then compare
its chronological locations with the options.

Event memory JSON:
<complete compact JSON for this video>

Question:
<question>
Options:
<A-D options>

Return only one option letter: A, B, C, or D.
```

Qwen3.5 runs with `enable_thinking=False`, `do_sample=False`, and a one-token
generation whose allowed token IDs are restricted to A, B, C, or D.

## Official VSI-SUPER Recall Results

All v4 rows below contain 60 samples, use threshold `1.0`, use all written
events, and pass validation with equal detection/semantic event totals and a
non-stale memory digest.

| Duration | Correct | V4 accuracy | Written events | Mean events/video | Zero-event videos |
|---:|---:|---:|---:|---:|---:|
| 10 min | 43 / 60 | **71.67%** | 362 | 6.03 | 2 |
| 30 min | 38 / 60 | **63.33%** | 638 | 10.63 | 0 |
| 60 min | 32 / 60 | **53.33%** | 976 | 16.27 | 0 |
| 120 min | 31 / 60 | **51.67%** | 1,520 | 25.33 | 0 |
| 240 min | 31 / 60 | **51.67%** | 3,010 | 50.17 | 0 |

### Comparison With The Cambrian-S Paper

The paper's Table 3 reports two Cambrian-S-7B baselines on VSI-SUPER Recall.
V4 is shown beside them using the same five benchmark durations:

| Method | 10 min | 30 min | 60 min | 120 min | 240 min |
|---|---:|---:|---:|---:|---:|
| Cambrian-S-7B, uniform sampling (128 frames) | 26.7 | 21.7 | 23.3 | 30.0 | 28.2 |
| Cambrian-S-7B, FPS sampling (1 FPS) | 38.3 | 35.0 | 6.0 | 0.0 | 0.0 |
| **VSRTask v4, PatchDiff explicit memory** | **71.67** | **63.33** | **53.33** | **51.67** | **51.67** |

Relative to the paper's 1-FPS baseline, v4 improves by `+33.37`, `+28.33`,
`+47.33`, `+51.67`, and `+51.67` percentage points respectively. Relative to
the best paper baseline at each duration, the gains are `+33.37`, `+28.33`,
`+30.03`, `+21.67`, and `+23.47` points.

Source: [Cambrian-S: Towards Spatial Supersensing in Video, Table 3](https://openreview.net/pdf?id=rBFDvZu6pb).

This is a system-level comparison, not a controlled same-backbone ablation:
the paper rows use Cambrian-S-7B, while v4 uses Qwen3.5-9B plus PatchDiff and
explicit semantic memory.

### Local Cambrian-S 10-Minute Runs

Three locally completed Cambrian-S configurations provide an additional
same-dataset 10-minute reference. Each evaluates 60 samples:

| Local configuration | Correct | Accuracy |
|---|---:|---:|
| Cambrian-S-7B direct baseline | 16 / 60 | 26.67% |
| Cambrian-S-7B sliding window | 29 / 60 | 48.33% |
| Cambrian-S-7B sliding window + SSM | 29 / 60 | 48.33% |
| **VSRTask v4** | **43 / 60** | **71.67%** |

The local source result files are:

```text
/home/ZhangHuayu/Workspace/cambrian-s/lmms-eval/logs/output_7B_baseline/
  cambrians_vsr_local_10mins/20260525_132229/
/home/ZhangHuayu/Workspace/cambrian-s/lmms-eval/logs/vsr/output_7B_sw_test_512/
  cambrians_vsr_local_10mins/20260526_220527/
/home/ZhangHuayu/Workspace/cambrian-s/lmms-eval/logs/vsr/output_7B_sw_ssm_test_512/
  cambrians_vsr_local_10mins/20260615_145722/
```

## Canonical Result Artifacts

```text
10 min:
outputs/vsi_super_recall_stream_memory_qwen35_10mins_t1000_full/

30/60/120/240 min:
outputs/vsi_super_recall_stream_memory_v4_qwen35_<duration>mins/
```

Each retained run contains:

```text
detection/memory_manifest.json
detection/memories/<duration>/<video>.json
detection/evidence/<duration>/<video>/frame_*_{original,overlay}.jpg
detection/frame_scores/<duration>/<video>.jsonl.gz
semantic/semantic_memory_manifest.json
semantic/events/<duration>/<video>/frame_*.json
semantic/memories/<duration>/<video>.json
qa_structured_json/results.json
qa_structured_json/predictions.rank*.jsonl
qa_structured_json/validation_report.json
```

Generated outputs and logs are intentionally ignored by Git; the README records
the validated aggregate results and the artifact locations on the evaluation
machine.

## Running V4

Run the streaming detection and semantic-writing stage:

```bash
cd /home/ZhangHuayu/Workspace/VSRTask
conda activate qwen35_vlm

DURATION=10mins \
DETECT_GPUS=0,1,2 \
SEMANTIC_GPUS=3 \
DETECT_PROCESSES=3 \
SEMANTIC_PROCESSES=1 \
./pipelines/v4/official_vsr.sh stream
```

After finalization succeeds, run QA on four GPUs:

```bash
DURATION=10mins \
SEMANTIC_GPUS=0,1,2,3 \
SEMANTIC_PROCESSES=4 \
./pipelines/v4/official_vsr.sh qa
```

Supported durations are `10mins`, `30mins`, `60mins`, `120mins`, and
`240mins`. The `all` mode is convenient for a single-GPU QA run; the explicit
two-stage commands above use all four GPUs for QA. The stream launcher is
restartable at video granularity: completed detection-memory files are skipped,
semantic queue jobs are recovered, and an interrupted partial video restarts
from frame zero. Do not set `OVERWRITE=1` when resuming.

## Training And Model Isolation

The model-specific pipelines remain separated:

| Pipeline | K/V backbone | Detector/writer/QA model | Entry directory |
|---|---|---|---|
| Qwen2.5 legacy | Qwen2.5-VL, 28 layers | Qwen2.5-VL | `pipelines/qwen25` |
| Qwen3.5 | Qwen3.5, 8 full-attention layers | Qwen3.5 | `pipelines/qwen35` |
| **Canonical v4** | Qwen3.5, 8 full-attention layers | Qwen3.5 | `pipelines/v4` |

Do not mix checkpoints, K/V-diff records, feature caches, or thresholds across
Qwen versions. Qwen remains frozen during PatchDiff training; only the small
temporal detector is optimized. The Qwen3.5 data, cache, training, and
evaluation stages are exposed through:

```bash
./pipelines/qwen35/patchdiff.sh diff
./pipelines/qwen35/patchdiff.sh cache
./pipelines/qwen35/patchdiff.sh train
./pipelines/qwen35/patchdiff.sh eval
```

The canonical detector uses the patch-diff magnitude task implemented by
`scripts/train_patch_diff_detector.py` and
`vsrtask/patch_diff_detector.py`. The older full-delta K/V regression scripts
remain research code but are not part of v4.

## Repository Layout

```text
pipelines/v4/                         fixed release entry points
pipelines/qwen35/                     Qwen3.5 PatchDiff stages
vsrtask/patch_diff_detector.py        temporal detector and score fusion
vsrtask/qa_event_selection.py         compact structured-JSON projection
scripts/stream_detect_events_qwen35.py
scripts/stream_caption_events_qwen35.py
scripts/finalize_stream_event_memory.py
scripts/evaluate_event_memory_qwen35.py
scripts/validate_event_memory_pipeline.py
docs/event_memory_pipeline.md         queue and launcher details
```
