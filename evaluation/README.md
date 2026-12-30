# Evaluation

This directory contains the repository-local generation and edit evaluators.

## Unified entry point

Use `evaluation/evaluate.py` with `--type generation` or `--type edit`.
It writes detailed per-case files and prints the aggregate values from the
summary JSON after completion.

The evaluators use the repository-local attribute-control resources under `evaluation/resources/`, including `guidance/` and `vendor/protocol_metrics.py`. They also need:

- local CLIP, PickScore, PickScore processor, and ViCLIP model weights;
- the packages listed in `evaluation/requirements.txt`.

Install the evaluation-only dependencies with:

```bash
python -m pip install -r evaluation/requirements.txt
```

### Generation 

```bash
python evaluation/evaluate.py \
  --type generation \
  --video-root /path/to/generation/videos \
  --cases configs/cases/attribute_generation.yaml \
  --resource-root evaluation/resources \
  --out-dir evaluation_results/generation \
  --model-scales 0 1 2 3 4
```

Expected layout is the output of `inference/generate.py`, containing
`scale_*.mp4` files under each case/seed directory. The result is written to
`summary_extended.json`.

### AnySlider-Bench edit benchmark

`AnySlider-Bench/` is the real-video editing benchmark shipped with this
repository. The current `attribute_control/multi-edit-benchmark-1208/` configs
expand its 40 attributes and 40 source videos into 200 cases. Run
`inference/edit.py --source_mode benchmark` first; it writes one
`case_manifest.json` per case and records a normalized copy of the source video.

```bash
EDIT_VIDEO_ROOT="$PWD/results/attribute_edit/wan22-ti2v-5b-multi-edit-benchmark-1208-gen25-original75/epoch-100/token_level_flowedit"
python evaluation/evaluate.py \
  --type edit \
  --video-root "$EDIT_VIDEO_ROOT" \
  --resource-root "$PWD/evaluation/resources" \
  --out-dir "$PWD/evaluation_results/edit_anyslider_bench" \
  --reference-mode source \
  --guidance-mode manifest \
  --quality-prompt edit \
  --model-scales -4 -2 0 1 2 3 4 \
  --skip-viclip
```

Use `--reference-mode source`, not `scale0`, for benchmark evaluation: the
reference is the normalized AnySlider-Bench source video recorded in each
manifest. `--guidance-mode manifest` uses the positive and negative prompts
stored in the benchmark YAML. The evaluator validates the complete set of
200 cases and writes `summary.json`, `metrics.csv`, and per-case feature files.

If the benchmark data is stored elsewhere, pass that location to inference as
`--benchmark_root /path/to/AnySlider-Bench`. You can pass the resulting video
root above to the evaluator unchanged.

Both evaluators also write `manifest.json`, `metrics.csv`,
`features.jsonl`, `quality_features.jsonl`, and `run.json` under
`--out-dir`. The output directory must be new or empty.

For machines without one of the quality models, pass `--skip-pickscore` or
`--skip-viclip`. The control metrics still run, but the omitted quality score
is not computed.
