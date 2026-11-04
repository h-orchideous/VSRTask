# V4 Pipeline

V4 is the default end-to-end VSRTask system:

```text
1 FPS long video
  -> frozen Qwen3.5-9B full-attention K/V features
  -> temporal PatchDiff detector
  -> frame score >= 1.0 creates an independent event
  -> Qwen3.5-9B writes query-independent semantic schema v3
  -> events are ordered by frame and projected to compact JSON
  -> Qwen3.5-9B answers the final multiple-choice question
```

The QA model receives every selected event for the current video. The compact
JSON includes event order/time plus nested anomaly, placement, and context. It
does not include evidence paths, patch indices, detector metadata, raw model
responses, or duplicated legacy fields.

Run the complete official 10-minute evaluation:

```bash
DETECT_GPUS=0,1,2 \
SEMANTIC_GPUS=3 \
./pipelines/v4/official_vsr.sh all
```

The validated threshold-1.0 run writes 362 events for 60 videos. Flattened-text
QA scores 33/60 (55.00%); v4 structured-JSON QA scores 43/60 (71.67%).
