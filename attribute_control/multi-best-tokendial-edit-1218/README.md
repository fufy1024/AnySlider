# multi-best-tokendial-edit

This is the merged attribute-control dataset assembled from:

- `multi-best-1023`: 31 attribute configurations and 58 prompt cases.
- `multi-tokendial-1201`: 56 attribute configurations and 448 prompt cases.
- `multi-edit-benchmark-1208`: 40 attribute configurations and 260 prompt cases.

The merged dataset therefore contains 127 attribute configurations and 766
prompt cases.

The YAML files are prefixed by their source dataset to avoid filename
collisions. Their internal `tag` values are preserved, so the training code
can use the directory directly with `*.yaml`.

## Training modes

Pure generation training uses the YAML files only:

```bash
ATTRIBUTE_CONFIGS_PATTERN="$PWD/attribute_control/multi-best-tokendial-edit/*.yaml" \
EDIT_VIDEO_FRACTION=0 \
...
```

Joint generation/edit training uses the generated/original video manifest
created under this directory:

```bash
EDIT_VIDEO_ROOT="$PWD/attribute_control/multi-best-tokendial-edit/videos" \
EDIT_VIDEO_FRACTION=0.75 \
EDIT_VIDEO_MIX_MODE=balanced_available \
...
```

The 260 AnySlider-Bench cases retain their original source videos. Cases from
multi-best and TokenDial do not have original source videos, so their edit
source clips are generated with Wan. For attributes that have both kinds of
source clips, `balanced_available` samples generated/original source clips
at 0.25/0.75. Source-less attributes use generated clips only, preserving
coverage of every attribute. The generated source clips use Wan2.1 T2V-1.3B
at 832x480 with 41 frames; the training loader uniformly samples 37 frames
and resizes them to the target model resolution. The real source videos have
a minimum of 39 frames, so 37 is used by all three joint-training scripts.

`source_metadata/` contains the original AnySlider-Bench JSONL metadata and
summary. Video files and `manifest.jsonl` are created separately after the
Wan generation stage.
