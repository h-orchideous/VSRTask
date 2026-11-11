# V4 Pipeline

V4 is the fixed end-to-end VSRTask system:

```text
1 FPS long video
  -> frozen Qwen3.5-9B full-attention K/V features
  -> temporal PatchDiff detector
  -> frame score >= 1.0 creates an independent event
  -> Qwen3.5-9B writes query-independent semantic schema v3
  -> events are ordered by frame and projected to compact JSON
  -> Qwen3.5-9B answers the final multiple-choice question
```

The QA model receives every event for the current video. No entity retrieval or
post-write score filter is applied. The compact JSON includes event order/time
plus nested anomaly, placement, and context. It excludes evidence paths, patch
indices, detector metadata, raw model responses, and duplicated legacy fields.

Run streaming detection and semantic writing, then four-GPU QA:

```bash
DETECT_GPUS=0,1,2 \
SEMANTIC_GPUS=3 \
DETECT_PROCESSES=3 \
SEMANTIC_PROCESSES=1 \
./pipelines/v4/official_vsr.sh stream

SEMANTIC_GPUS=0,1,2,3 \
SEMANTIC_PROCESSES=4 \
./pipelines/v4/official_vsr.sh qa
```

Validated structured-JSON accuracy on the 60-sample official splits is 43/60
(71.67%) at 10 minutes, 38/60 (63.33%) at 30 minutes, 32/60 (53.33%) at
60 minutes, and 31/60 (51.67%) at both 120 and 240 minutes. See the repository
README for the full architecture, prompts, artifact contract, and baselines.
