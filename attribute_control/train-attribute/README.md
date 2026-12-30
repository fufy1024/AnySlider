# train-attribute

`attribute_control/train-attribute` is the only attribute-control training
dataset retained in this repository. It contains 127 attribute YAML files and
766 prompt cases consolidated for both generation and editing.

The YAML files are sufficient for prompt-based generation training. Joint
generation/edit training additionally needs a local edit-video root containing
a `manifest.jsonl` and the referenced video clips. The checked-in
`videos/manifest.jsonl` records the expected layout, while large generated
clips are produced locally by the training launcher or supplied through
`EDIT_VIDEO_ROOT`.

Some edit configurations reference original videos from `AnySlider-Bench`.
Those source videos are intentionally kept as a separate benchmark dependency
and are not duplicated in this training-data directory.

## Training modes

Pure generation training:

```bash
ATTRIBUTE_CONFIGS_PATTERN="$PWD/attribute_control/train-attribute/*.yaml" \
EDIT_VIDEO_FRACTION=0 \
...
```

Joint generation/edit training:

```bash
ATTRIBUTE_CONFIGS_PATTERN="$PWD/attribute_control/train-attribute/*.yaml" \
EDIT_VIDEO_ROOT="$PWD/models/edit_source_videos/train-attribute" \
EDIT_VIDEO_FRACTION=0.75 \
EDIT_VIDEO_MIX_MODE=balanced_available \
...
```

When original benchmark clips are used, download the
[ffy2000/AnySlider-bench Hugging Face Dataset](https://huggingface.co/datasets/ffy2000/AnySlider-bench)
and place it at `ANYSLIDER_BENCH_ROOT` (default:
`$ANYSLIDER_ROOT/AnySlider-Bench`):

```bash
export ANYSLIDER_ROOT="${ANYSLIDER_ROOT:-$(pwd)}"
export ANYSLIDER_BENCH_ROOT="${ANYSLIDER_BENCH_ROOT:-$ANYSLIDER_ROOT/AnySlider-Bench}"
hf download ffy2000/AnySlider-bench \
  --repo-type dataset \
  --local-dir "$ANYSLIDER_BENCH_ROOT"
```
