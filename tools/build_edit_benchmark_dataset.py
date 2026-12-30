#!/usr/bin/env python3
"""Build the real-video, five-level TV2V attribute prompt dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPO_ROOT / "AnySlider-Bench" / "tv2v-priority-originals"
PROMPT_TABLE = REPO_ROOT / "AnySlider-Bench" / "instructions.md"
DEFAULT_OUTPUT = REPO_ROOT / "attribute_control" / "multi-edit benchmark"


# These captions were written after inspecting a representative frame at 0.5 s.
# They deliberately omit all five editable attributes of their concept so the
# same context can be reused without leaking the target attribute value.
VIDEO_CAPTIONS = {
    "adult_people_priority/C01_01_ive_short_0326.mp4":
        "A bespectacled man is shown in close-up indoors against a softly blurred background.",
    "adult_people_priority/C02_01_ive_short_0309.mp4":
        "A woman in a white top faces another person indoors near a glass doorway.",
    "adult_people_priority/C02_02_ive_short_0085.mp4":
        "A woman holding a white cup turns toward someone inside a bright modern room.",
    "adult_people_priority/person_E203_bearded_man_with_glasses.mp4":
        "A bespectacled man in a dark jacket speaks on a phone indoors near green plants.",
    "adult_people_priority/person_E606_long_haired_woman_under_tree_shade.mp4":
        "A woman in a white dress faces the camera beneath leafy trees outdoors.",

    "flowers_priority/L0004_long_0004.mp4":
        "An orchid on a curving green stem is isolated against a dark background.",
    "flowers_priority/V0108_0108.mp4":
        "A hand holds a daisy-like flower above a sunlit lawn.",
    "flowers_priority/V0123_0123.mp4":
        "A single flower rises on a slender stem against softly blurred greenery.",
    "flowers_priority/V0251_0251.mp4":
        "Several blossoms fill a softly focused close-up with a bright natural background.",
    "flowers_priority/V0253_0253.mp4":
        "A flowering stalk grows among broad green leaves in a garden.",

    "mammals_priority/F0078_0078_A_cat.mp4":
        "A cat plays with a blue ball on the floor of a living room beside a sofa.",
    "mammals_priority/F0081_0081_A_horse.mp4":
        "A horse moves along a sandy beach while ocean waves and seagulls appear behind it.",
    "mammals_priority/F0089_0089_A_dog.mp4":
        "A dog sits on a sandy beach with rolling ocean waves in the background.",
    "mammals_priority/animal_E469_giant_panda_eating_bamboo.mp4":
        "A giant panda sits among wooden branches and eats bamboo in a leafy habitat.",
    "mammals_priority/animal_E482_white_rabbit_eating.mp4":
        "A rabbit lies on the ground and eats a carrot in a close-up view.",

    "birds_priority/F0046_0046_blackswan.mp4":
        "A black swan swims across a narrow pond bordered by dense green plants.",
    "birds_priority/F0071_0071_mallard_water.mp4":
        "A mallard duck swims through reflective water and leaves ripples behind it.",
    "birds_priority/F0095_0095_A_crow.mp4":
        "A crow perches on a tree branch surrounded by green foliage.",
    "birds_priority/L0046_long_0046.mp4":
        "A small shorebird searches for food among pebbles near the waterline.",
    "birds_priority/S0039_short_0039.mp4":
        "A shorebird searches for food on wet sand beside shallow seawater.",

    "cars_priority/F0015_0015_car_shadow.mp4":
        "A compact car crosses a sunlit city intersection between white buildings.",
    "cars_priority/F0069_0069_car_turn.mp4":
        "An SUV follows a winding mountain road through a green alpine landscape.",
    "cars_priority/F0086_0086_A_red_sports_car.mp4":
        "A sports car follows a curving forest road while the camera tracks from the front.",
    "cars_priority/F0096_0096_A_car.mp4":
        "A car follows a coastal road along steep cliffs above the ocean.",
    "cars_priority/S0022_short_0022.mp4":
        "An off-road vehicle climbs over a rough rocky slope in an open landscape.",

    "weather_priority/1.mp4":
        "A straight paved path crosses open fields toward distant trees beneath a wide sky.",
    "weather_priority/2.mp4":
        "A broad striped lawn leads toward a historic manor surrounded by mature trees.",
    "weather_priority/3.mp4":
        "A grassy meadow with scattered wildflowers stretches between large trees.",
    "weather_priority/4.mp4":
        "A town with palm trees lies below rugged mountains in a wide elevated view.",
    "weather_priority/5.mp4":
        "An outdoor swimming pool is bordered by a terrace, palms, and a sea-facing railing.",

    "wood_fire_flames_priority/MX_1243_outdoor_wood_fire.mp4":
        "A wood fire burns among crossed branches in an outdoor setting with rocks and drifting smoke.",
    "wood_fire_flames_priority/MX_2707_fireplace_front_view.mp4":
        "Logs burn inside a tiled indoor fireplace decorated with small lights.",
    "wood_fire_flames_priority/MX_3444_flames_landscape_close_up.mp4":
        "A close horizontal view shows flames moving over charred wood.",
    "wood_fire_flames_priority/MX_51633_night_campfire.mp4":
        "A campfire burns in a shallow outdoor pit with a dim campsite behind it.",
    "wood_fire_flames_priority/S0051_short_0051.mp4":
        "A wood fire burns beneath a broad metal cooking pan between rough logs outdoors.",

    "water_waves_priority/L0009_long_0009.mp4":
        "An ocean wave approaches a sandy shore in a side-on coastal view.",
    "water_waves_priority/L0010_long_0010.mp4":
        "Ocean waves approach a broad sandy beach beneath an open sky.",
    "water_waves_priority/L0043_long_0043.mp4":
        "An aerial view looks down on ocean water meeting a rugged rocky coastline.",
    "water_waves_priority/S0015_short_0015.mp4":
        "A top-down aerial view shows ocean water washing around dark rocks beside a small beach.",
    "water_waves_priority/S0074_short_0074.mp4":
        "Sunlight reflects across a sheltered coastal bay framed by cliffs and scattered rocks.",
}


CONCEPTS = {
    "person": {"directory": "adult_people_priority", "label_zh": "人物"},
    "flower": {"directory": "flowers_priority", "label_zh": "花朵"},
    "mammal": {"directory": "mammals_priority", "label_zh": "兽类"},
    "bird": {"directory": "birds_priority", "label_zh": "禽类"},
    "car": {"directory": "cars_priority", "label_zh": "汽车"},
    "weather": {"directory": "weather_priority", "label_zh": "天气"},
    "fire": {"directory": "wood_fire_flames_priority", "label_zh": "火焰"},
    "waves": {"directory": "water_waves_priority", "label_zh": "波浪"},
}


def spec(concept, name, label_zh, label_en, n4, n2, p2, p4):
    return {
        "concept": concept,
        "name": name,
        "label_zh": label_zh,
        "label_en": label_en,
        "levels": {-4: n4, -2: n2, 2: p2, 4: p4},
    }


ATTRIBUTES = [
    spec("person", "older", "年龄更大", "Older",
         "the person looking much younger", "the person looking slightly younger",
         "the person looking slightly older", "the person looking much older"),
    spec("person", "heavier", "体重更大", "Heavier",
         "the person having a much slimmer build", "the person having a slightly slimmer build",
         "the person having a slightly heavier build", "the person having a much heavier build"),
    spec("person", "longer_hair", "头发更长", "Longer hair",
         "the person having much shorter hair", "the person having slightly shorter hair",
         "the person having slightly longer hair", "the person having much longer hair"),
    spec("person", "bigger_smile", "笑容更明显", "Bigger smile",
         "the person wearing a much less pronounced smile", "the person wearing a slightly less pronounced smile",
         "the person wearing a slightly bigger smile", "the person wearing a much bigger smile"),
    spec("person", "more_frequent_blinking", "眨眼更频繁", "More frequent blinking",
         "the person blinking much less often", "the person blinking slightly less often",
         "the person blinking slightly more often", "the person blinking much more often"),

    spec("flower", "redder", "花色更红", "Redder",
         "the flower petals appearing much less red", "the flower petals appearing slightly less red",
         "the flower petals appearing slightly redder", "the flower petals appearing much redder"),
    spec("flower", "larger", "花朵更大", "Larger",
         "each blossom appearing much smaller", "each blossom appearing slightly smaller",
         "each blossom appearing slightly larger", "each blossom appearing much larger"),
    spec("flower", "more_open", "花朵更盛开", "More open",
         "the blossoms appearing much more tightly closed", "the blossoms appearing slightly more closed",
         "the blossoms appearing slightly more open", "the blossoms appearing much more open"),
    spec("flower", "more_closed", "花朵更闭合", "More closed",
         "the blossoms appearing much more open", "the blossoms appearing slightly more open",
         "the blossoms appearing slightly more closed", "the blossoms appearing much more tightly closed"),
    spec("flower", "denser", "花簇更密集", "Denser",
         "the flower cluster appearing much sparser with wide gaps", "the flower cluster appearing slightly sparser",
         "the flower cluster appearing slightly denser", "the flower cluster appearing much denser with tightly packed blossoms"),

    spec("mammal", "darker_coat", "毛色更深", "Darker coat",
         "the animal's coat appearing much lighter", "the animal's coat appearing slightly lighter",
         "the animal's coat appearing slightly darker", "the animal's coat appearing much darker"),
    spec("mammal", "fluffier", "被毛更蓬松", "Fluffier",
         "the animal's fur lying much flatter against its body", "the animal's fur lying slightly flatter against its body",
         "the animal's fur appearing slightly fluffier", "the animal's fur appearing much fluffier"),
    spec("mammal", "larger", "体形更大", "Larger",
         "the animal appearing much smaller relative to its surroundings", "the animal appearing slightly smaller relative to its surroundings",
         "the animal appearing slightly larger relative to its surroundings", "the animal appearing much larger relative to its surroundings"),
    spec("mammal", "faster", "动作更快", "Faster",
         "the animal moving much more slowly", "the animal moving slightly more slowly",
         "the animal moving slightly faster", "the animal moving much faster"),
    spec("mammal", "more_cartoon_like", "更动漫化", "More cartoon-like",
         "the animal looking much more photorealistic", "the animal looking slightly more realistic",
         "the animal looking slightly more cartoon-like", "the animal looking strongly cartoon-like with bold outlines and cel shading"),

    spec("bird", "more_saturated", "羽色更鲜艳", "More saturated",
         "the bird's plumage appearing much less saturated", "the bird's plumage appearing slightly less saturated",
         "the bird's plumage appearing slightly more saturated", "the bird's plumage appearing much more saturated"),
    spec("bird", "fluffier", "羽毛更蓬松", "Fluffier",
         "the bird's feathers lying much flatter against its body", "the bird's feathers lying slightly flatter against its body",
         "the bird's feathers appearing slightly fluffier", "the bird's feathers appearing much fluffier"),
    spec("bird", "larger", "体形更大", "Larger",
         "the bird appearing much smaller relative to its surroundings", "the bird appearing slightly smaller relative to its surroundings",
         "the bird appearing slightly larger relative to its surroundings", "the bird appearing much larger relative to its surroundings"),
    spec("bird", "faster_wingbeats", "翅膀扇动更快", "Faster wingbeats",
         "the bird beating its wings much more slowly", "the bird beating its wings slightly more slowly",
         "the bird beating its wings slightly faster", "the bird beating its wings much faster"),
    spec("bird", "more_wooden", "更木质化", "More wooden",
         "the bird having a fully feathered surface with soft individual feathers", "the bird having a slightly more feathered surface with softer feather edges",
         "the bird having a slightly wooden surface with faint wood grain", "the bird looking carved from wood with deep grain across its body"),

    spec("car", "redder_body", "车身更红", "Redder body",
         "the car's body paint appearing much less red", "the car's body paint appearing slightly less red",
         "the car's body paint appearing slightly redder", "the car's body paint appearing much redder"),
    spec("car", "darker_body", "车身颜色更深", "Darker body",
         "the car's body paint appearing much lighter", "the car's body paint appearing slightly lighter",
         "the car's body paint appearing slightly darker", "the car's body paint appearing much darker"),
    spec("car", "faster", "行驶更快", "Faster",
         "the car traveling much more slowly", "the car traveling slightly more slowly",
         "the car traveling slightly faster", "the car traveling much faster"),
    spec("car", "more_expensive", "看起来更昂贵", "More expensive",
         "the car appearing much less expensive with basic wheels and plain plastic trim", "the car appearing slightly less expensive with simpler trim",
         "the car appearing slightly more expensive with refined trim", "the car appearing much more expensive with forged wheels and premium trim"),
    spec("car", "newer", "看起来更新", "Newer",
         "the car appearing much more worn with faded paint and scuffed trim", "the car appearing slightly more worn with duller paint",
         "the car appearing slightly newer with fresher paint", "the car appearing brand new with pristine paint and spotless trim"),

    spec("weather", "sunnier", "更晴朗", "Sunnier",
         "the weather appearing much more overcast", "the weather appearing slightly cloudier",
         "the weather appearing slightly sunnier", "the weather appearing much sunnier with clear skies and bright sunlight"),
    spec("weather", "rainier", "雨势更强", "Rainier",
         "the rain appearing much lighter with only occasional drops", "the rain appearing slightly lighter",
         "the rain appearing slightly heavier", "the rain appearing much heavier with dense rain streaks"),
    spec("weather", "snowier", "雪势更强", "Snowier",
         "the snowfall appearing much lighter with only occasional flakes", "the snowfall appearing slightly lighter",
         "the snowfall appearing slightly heavier", "the snowfall appearing much heavier with thickly falling flakes"),
    spec("weather", "day_to_dusk", "白昼到黄昏", "Day to dusk",
         "the scene lit by bright midday light with short shadows", "the scene lit by slightly brighter daylight with shorter shadows",
         "the scene lit by late-afternoon light with long shadows", "the scene lit at dusk with a warm horizon and dim surroundings"),
    spec("weather", "day_to_night", "白昼到黑夜", "Day to night",
         "the scene lit by full daylight under a bright midday sky", "the scene lit by slightly brighter daylight",
         "the scene lit in early evening beneath a darkening sky", "the scene lit in deep night beneath a dark sky"),

    spec("fire", "brighter", "火光更亮", "Brighter",
         "the firelight appearing much dimmer", "the firelight appearing slightly dimmer",
         "the firelight appearing slightly brighter", "the firelight appearing much brighter"),
    spec("fire", "taller", "火焰更高", "Taller",
         "the flames appearing much shorter", "the flames appearing slightly shorter",
         "the flames appearing slightly taller", "the flames appearing much taller"),
    spec("fire", "denser", "火焰更密集", "Denser",
         "the flames appearing much sparser with wide gaps", "the flames appearing slightly sparser",
         "the flames appearing slightly denser", "the flames appearing much denser with closely packed tongues of fire"),
    spec("fire", "stronger_flicker", "火焰闪动更强", "Stronger flicker",
         "the firelight flickering much more faintly", "the firelight flickering slightly more faintly",
         "the firelight flickering slightly more strongly", "the firelight flickering much more strongly with pronounced brightness swings"),
    spec("fire", "shorter", "火焰更矮", "Shorter",
         "the flames appearing much taller", "the flames appearing slightly taller",
         "the flames appearing slightly shorter", "the flames appearing much shorter"),

    spec("waves", "higher_amplitude", "波幅更大", "Higher amplitude",
         "the height difference between wave crests and troughs appearing much smaller", "the height difference between wave crests and troughs appearing slightly smaller",
         "the height difference between wave crests and troughs appearing slightly larger", "the height difference between wave crests and troughs appearing much larger"),
    spec("waves", "foamier", "浪花泡沫更多", "Foamier",
         "the waves carrying much less white foam", "the waves carrying slightly less white foam",
         "the waves carrying slightly more white foam", "the waves carrying much more white foam"),
    spec("waves", "longer_wavelength", "波长更长", "Longer wavelength",
         "the distance between successive wave crests appearing much shorter", "the distance between successive wave crests appearing slightly shorter",
         "the distance between successive wave crests appearing slightly longer", "the distance between successive wave crests appearing much longer"),
    spec("waves", "lower_amplitude", "波幅更小", "Lower amplitude",
         "the height difference between wave crests and troughs appearing much larger", "the height difference between wave crests and troughs appearing slightly larger",
         "the height difference between wave crests and troughs appearing slightly smaller", "the height difference between wave crests and troughs appearing much smaller"),
    spec("waves", "faster_crests", "波峰移动更快", "Faster crests",
         "the wave crests traveling across the water much more slowly", "the wave crests traveling across the water slightly more slowly",
         "the wave crests traveling across the water slightly faster", "the wave crests traveling across the water much faster"),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def count_video_frames(path: Path) -> int:
    reader = imageio.get_reader(str(path))
    try:
        return int(reader.count_frames())
    finally:
        reader.close()


FINITE_CLAUSE_PREFIXES = (
    ("the person looking", "the featured person looks"),
    ("the person having", "the featured person has"),
    ("the person wearing", "the featured person wears"),
    ("the person blinking", "the featured person blinks"),
    ("the flower petals appearing", "the flower petals appear"),
    ("each blossom appearing", "each blossom appears"),
    ("the blossoms appearing", "the blossoms appear"),
    ("the flower cluster appearing", "the flower cluster appears"),
    ("the animal's coat appearing", "the animal's coat appears"),
    ("the animal's fur lying", "the animal's fur lies"),
    ("the animal's fur appearing", "the animal's fur appears"),
    ("the animal appearing", "the animal appears"),
    ("the animal moving", "the animal moves"),
    ("the animal looking", "the animal looks"),
    ("the bird's plumage appearing", "the bird's plumage appears"),
    ("the bird's feathers lying", "the bird's feathers lie"),
    ("the bird's feathers appearing", "the bird's feathers appear"),
    ("the bird appearing", "the bird appears"),
    ("the bird beating", "the bird beats"),
    ("the bird having", "the bird has"),
    ("the bird looking", "the bird looks"),
    ("the car's body paint appearing", "the vehicle's body paint appears"),
    ("the car traveling", "the vehicle moves"),
    ("the car appearing", "the vehicle appears"),
    ("the weather appearing", "the weather appears"),
    ("the rain appearing", "the rain appears"),
    ("the snowfall appearing", "the snowfall appears"),
    ("the scene lit", "the scene is lit"),
    ("the firelight appearing", "the firelight appears"),
    ("the flames appearing", "the flames appear"),
    ("the firelight flickering", "the firelight flickers"),
    (
        "the height difference between wave crests and troughs appearing",
        "the height difference between wave crests and troughs appears",
    ),
    ("the waves carrying", "the waves carry"),
    (
        "the distance between successive wave crests appearing",
        "the distance between successive wave crests appears",
    ),
    ("the wave crests traveling", "the wave crests travel"),
)


def finite_attribute_clause(phrase: str) -> str:
    for participle_prefix, finite_prefix in FINITE_CLAUSE_PREFIXES:
        if phrase.startswith(participle_prefix):
            return finite_prefix + phrase[len(participle_prefix):]
    raise RuntimeError(f"No finite-clause conversion is defined for: {phrase}")


def finite_attribute_levels(attribute: dict) -> dict[int, str]:
    return {
        intensity: finite_attribute_clause(phrase)
        for intensity, phrase in attribute["levels"].items()
    }


def attribute_prompt(context: str, phrase: str) -> str:
    context = " ".join(context.strip().split())
    context_stem = context.rstrip(".?!")
    connector = "; " if " while " in context_stem.lower() else ", while "
    return f"{context_stem}{connector}{phrase}."


def validate_sources() -> list[str]:
    discovered = sorted(
        path.relative_to(SOURCE_ROOT).as_posix()
        for path in SOURCE_ROOT.glob("*/*.mp4")
    )
    expected = sorted(VIDEO_CAPTIONS)
    if discovered != expected:
        missing = sorted(set(discovered) - set(expected))
        stale = sorted(set(expected) - set(discovered))
        raise RuntimeError(
            f"Caption/source mismatch; missing captions={missing}, stale captions={stale}"
        )
    return discovered


def build_case(
    attribute: dict,
    relative_video: str,
    index: int,
    video_hash: str,
    video_frames: int,
) -> dict:
    context = VIDEO_CAPTIONS[relative_video]
    levels = finite_attribute_levels(attribute)
    video_path = (Path("AnySlider-Bench") / "tv2v-priority-originals" / relative_video).as_posix()
    return {
        "source_video_id": Path(relative_video).stem,
        "source_video": video_path,
        "video_path": video_path,
        "source_video_sha256": video_hash,
        "source_video_frames": video_frames,
        "caption_source": "representative_frame_at_0.5s",
        "prompt_context": context,
        "prompt_negative": attribute_prompt(context, levels[-4]),
        "prompt_negative_mild": attribute_prompt(context, levels[-2]),
        "prompt_target": context,
        "prompt_positive_mild": attribute_prompt(context, levels[2]),
        "prompt_positive": attribute_prompt(context, levels[4]),
        "pattern_target": attribute["concept"],
        "edit_attribite": levels[4],
        "edit_attribute": levels[4],
        "edit_attribute_positive_mild": levels[2],
        "edit_attribute_negative_mild": levels[-2],
        "edit_attribute_negative": levels[-4],
        "source_prompt_index": index,
    }


def validate_case(case: dict) -> None:
    checks = (
        ("edit_attribute", "prompt_positive"),
        ("edit_attribute_positive_mild", "prompt_positive_mild"),
        ("edit_attribute_negative_mild", "prompt_negative_mild"),
        ("edit_attribute_negative", "prompt_negative"),
    )
    for attribute_key, prompt_key in checks:
        if case[attribute_key] not in case[prompt_key]:
            raise RuntimeError(
                f"{case['source_video_id']}: {attribute_key} is absent from {prompt_key}"
            )
    if case["prompt_context"] != case["prompt_target"]:
        raise RuntimeError("Neutral prompt must equal prompt_context")
    context_stem = case["prompt_context"].rstrip(".?!")
    connector = "; " if " while " in context_stem.lower() else ", while "
    for key in (
        "prompt_negative", "prompt_negative_mild", "prompt_positive_mild", "prompt_positive"
    ):
        if not case[key].startswith(f"{context_stem}{connector}"):
            raise RuntimeError(f"Context changed in {key}: {case['source_video_id']}")


def write_readme(output: Path, counts: dict[str, int]) -> None:
    rows = "\n".join(
        f"| {concept} | {CONCEPTS[concept]['label_zh']} | {counts[concept]} | 5 | {counts[concept] * 5} |"
        for concept in CONCEPTS
    )
    text = f"""# multi-edit benchmark

Real-video attribute-control training prompts derived from TV2V-benchmark.

- 8 concepts, 5 attributes per concept, 40 YAML files.
- 52 unique source videos and 260 video-attribute prompt cases.
- `prompt_negative`, `prompt_target`, and `prompt_positive` are the training -4/0/+4 prompts.
- `prompt_negative_mild` and `prompt_positive_mild` retain the converted -2/+2 prompts.
- Every non-neutral prompt naturally extends the same scene-context stem with a finite attribute clause; only that clause changes across intensity levels.
- Source captions were written from representative frames at 0.5 seconds and omit the concept's five editable properties.
- Paths are repository-relative and expect training to start from the repository root.
- The shortest source has 39 frames. Use `--num_frames 37`, the largest common `4n+1` length, to retain all 260 cases.

| concept | 中文 | videos | attributes | cases |
|---|---|---:|---:|---:|
{rows}
| **total** |  | **52** | **40** | **260** |

`captions.jsonl` contains one neutral caption per source video. `cases.jsonl` is a flat audit index of all cases; the YAML files remain the training configs.
"""
    (output / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if not PROMPT_TABLE.is_file():
        raise FileNotFoundError(PROMPT_TABLE)
    discovered = validate_sources()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    unexpected = sorted(
        path.name for path in output.iterdir()
        if path.is_file()
        and path.suffix == ".yaml"
        and path.name not in {f"{item['concept']}__{item['name']}.yaml" for item in ATTRIBUTES}
    )
    if unexpected:
        raise RuntimeError(f"Refusing to overwrite a directory with unexpected YAML files: {unexpected}")

    video_hashes = {
        relative: sha256(SOURCE_ROOT / relative)
        for relative in discovered
    }
    video_frame_counts = {
        relative: count_video_frames(SOURCE_ROOT / relative)
        for relative in discovered
    }
    minimum_source_frames = min(video_frame_counts.values())
    recommended_num_frames = minimum_source_frames - ((minimum_source_frames - 1) % 4)
    videos_by_directory = {
        directory: [path for path in discovered if path.startswith(f"{directory}/")]
        for directory in {item["directory"] for item in CONCEPTS.values()}
    }

    flat_cases = []
    concept_counts = {}
    for concept, metadata in CONCEPTS.items():
        concept_counts[concept] = len(videos_by_directory[metadata["directory"]])

    for attribute in ATTRIBUTES:
        concept = attribute["concept"]
        metadata = CONCEPTS[concept]
        videos = videos_by_directory[metadata["directory"]]
        prompts = []
        for index, relative_video in enumerate(videos):
            case = build_case(
                attribute,
                relative_video,
                index,
                video_hashes[relative_video],
                video_frame_counts[relative_video],
            )
            validate_case(case)
            prompts.append(case)
            flat_cases.append({
                "attribute_tag": f"edit benchmark/{concept}/{attribute['name']}",
                "attribute_config": f"{concept}__{attribute['name']}.yaml",
                "sample_index_within_tag": index,
                **case,
            })

        levels = finite_attribute_levels(attribute)
        payload = {
            "tag": f"edit benchmark/{concept}/{attribute['name']}",
            "source": PROMPT_TABLE.relative_to(REPO_ROOT).as_posix(),
            "category": concept,
            "category_zh": metadata["label_zh"],
            "attribute_name": attribute["name"],
            "attribute_label": attribute["label_en"],
            "attribute_label_zh": attribute["label_zh"],
            "attributes": [levels[4]],
            "mild_positive_attributes": [levels[2]],
            "mild_negative_attributes": [levels[-2]],
            "negative_attributes": [levels[-4]],
            "intensities": [-4, -2, 0, 2, 4],
            "construction": "real_video_cross_product_with_five_level_descriptive_prompts",
            "prompts": prompts,
            "prefixes": [""],
        }
        destination = output / f"{concept}__{attribute['name']}.yaml"
        header = (
            "# Generated from TV2V-benchmark source videos and five-level instructions.\n"
            "# Every case binds one real source video to five context-aligned descriptive prompts.\n"
        )
        destination.write_text(
            header + yaml.safe_dump(payload, sort_keys=False, allow_unicode=True, width=160),
            encoding="utf-8",
        )

    if len(ATTRIBUTES) != 40 or len(flat_cases) != 260:
        raise RuntimeError(
            f"Dataset size mismatch: attributes={len(ATTRIBUTES)}, cases={len(flat_cases)}"
        )

    with (output / "captions.jsonl").open("w", encoding="utf-8") as handle:
        for relative in discovered:
            handle.write(json.dumps({
                "source_video_id": Path(relative).stem,
                "source_video": (Path("AnySlider-Bench") / "tv2v-priority-originals" / relative).as_posix(),
                "sha256": video_hashes[relative],
                "frames": video_frame_counts[relative],
                "caption": VIDEO_CAPTIONS[relative],
                "caption_source": "representative_frame_at_0.5s",
            }, ensure_ascii=False) + "\n")

    with (output / "cases.jsonl").open("w", encoding="utf-8") as handle:
        for case in flat_cases:
            handle.write(json.dumps(case, ensure_ascii=False) + "\n")

    summary = {
        "dataset": "multi-edit benchmark",
        "concepts": 8,
        "attributes_per_concept": 5,
        "attributes": len(ATTRIBUTES),
        "source_videos": len(discovered),
        "prompt_cases": len(flat_cases),
        "intensities": [-4, -2, 0, 2, 4],
        "minimum_source_frames": minimum_source_frames,
        "recommended_training_num_frames": recommended_num_frames,
        "sources_below_41_frames": {
            relative: count
            for relative, count in video_frame_counts.items()
            if count < 41
        },
        "concept_video_counts": concept_counts,
    }
    (output / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_readme(output, concept_counts)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
