"""Dataset utilities for jointly training multiple attribute YAML files."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from omegaconf import OmegaConf
from torch.utils.data import Dataset

from attribute_control.read_config import *  # registers the combinations resolver


class MultiAttributePromptDataset(Dataset):
    def __init__(self, config_paths: Iterable[str], repeat: int = 1):
        self.samples = []
        self.repeat = repeat
        for config_path in config_paths:
            cfg = OmegaConf.load(config_path)
            attributes = list(cfg.get("attributes", []))
            if not attributes:
                raise ValueError(f"{config_path} must define a non-empty 'attributes' list")
            attribute_text = " ".join(str(item) for item in attributes)
            for prompt in cfg.prompts:
                prompt = dict(prompt)
                for prefix in cfg.prefixes:
                    sample = {
                        key: (f"{prefix} {value}".strip() if "prompt" in key else value)
                        for key, value in prompt.items()
                    }
                    sample.update(
                        attribute=attribute_text,
                        attribute_tag=str(cfg.get("tag", Path(config_path).stem)),
                        attribute_config=str(config_path),
                    )
                    self.samples.append(sample)
        if not self.samples:
            raise ValueError("No samples were constructed from the supplied YAML files")
        # launch_training_task recognizes custom prompt datasets by this attribute.
        self.combinations = self.samples

    def __len__(self):
        return len(self.samples) * self.repeat

    def __getitem__(self, index):
        return self.samples[index % len(self.samples)].copy()
