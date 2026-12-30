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
  --model-scales -4 -2 0 2 4
```

Expected layout is the output of `inference/generate.py`, containing
`scale_*.mp4` files under each case/seed directory. The result is written to
`summary_extended.json`.

### AnySlider-Bench edit benchmark

`AnySlider-Bench/` is the separately maintained real-video editing benchmark,
available from the [ffy2000/AnySlider-bench Hugging Face Dataset](https://huggingface.co/datasets/ffy2000/AnySlider-bench).
Download it to the default repository-local location, or choose another path
with `ANYSLIDER_BENCH_ROOT`:

```bash
export ANYSLIDER_ROOT="${ANYSLIDER_ROOT:-$(pwd)}"
export ANYSLIDER_BENCH_ROOT="${ANYSLIDER_BENCH_ROOT:-$ANYSLIDER_ROOT/AnySlider-Bench}"
hf download ffy2000/AnySlider-bench \
  --repo-type dataset \
  --local-dir "$ANYSLIDER_BENCH_ROOT"
```

Pass the same directory to inference with `--benchmark_root` when it is not
the default path. The current `attribute_control/train-attribute/` configs
expand its 40 attributes and 40 source videos into 200 cases. Run
`inference/edit.py --source_mode benchmark` first; it writes one
`case_manifest.json` per case and records a normalized copy of the source video.

```bash
# Replace <checkpoint-file> with the checkpoint produced by the training command.
export EDIT_TRAIN_OUTPUT_ROOT="${EDIT_TRAIN_OUTPUT_ROOT:-$PWD/models/train_attribute_lora_multi-1216}"
export EDIT_TRAIN_RUN_NAME="${EDIT_TRAIN_RUN_NAME:-wan22-ti2v-5b-train-attribute}"
export CHECKPOINT="${CHECKPOINT:-$EDIT_TRAIN_OUTPUT_ROOT/$EDIT_TRAIN_RUN_NAME/<checkpoint-file>.safetensors}"
export EDIT_VIDEO_ROOT="$PWD/results/attribute_edit/$(basename "$(dirname "$CHECKPOINT")")/$(basename "$CHECKPOINT" .safetensors)/token_level_flowedit"
python evaluation/evaluate.py \
  --type edit \
  --video-root "$EDIT_VIDEO_ROOT" \
  --resource-root "$PWD/evaluation/resources" \
  --out-dir "$PWD/evaluation_results/edit_anyslider_bench" \
  --reference-mode source \
  --guidance-mode manifest \
  --quality-prompt edit \
  --model-scales -4 -2 0 2 4 \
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
