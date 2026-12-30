# multi-edit-benchmark-1208

Real-video attribute-control training prompts derived from TV2V-benchmark.

- 8 concepts, 5 attributes per concept, 40 YAML files.
- 40 unique source videos and 200 video-attribute prompt cases.
- `prompt_negative`, `prompt_target`, and `prompt_positive` are the training -4/0/+4 prompts.
- `prompt_negative_mild` and `prompt_positive_mild` retain the converted -2/+2 prompts.
- Every non-neutral prompt naturally extends the same scene-context stem with a finite attribute clause; only that clause changes across intensity levels.
- Source captions were written from representative frames at 0.5 seconds and omit the concept's five editable properties.
- Paths are repository-relative and expect training to start from the repository root.
- The shortest source has 39 frames. Use `--num_frames 37`, the largest common `4n+1` length, to retain all 200 cases.

| concept | 中文 | videos | attributes | cases |
|---|---|---:|---:|---:|
| person | 人物 | 5 | 5 | 25 |
| flower | 花朵 | 5 | 5 | 25 |
| mammal | 兽类 | 5 | 5 | 25 |
| bird | 禽类 | 5 | 5 | 25 |
| car | 汽车 | 5 | 5 | 25 |
| weather | 天气 | 5 | 5 | 25 |
| fire | 火焰 | 5 | 5 | 25 |
| waves | 波浪 | 5 | 5 | 25 |
| **total** |  | **40** | **40** | **200** |

`captions.jsonl` contains one neutral caption per source video. `cases.jsonl` is a flat audit index of all cases; the YAML files remain the training configs.
