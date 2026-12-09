from dataclasses import dataclass, asdict
from pathlib import Path
import json


@dataclass(frozen=True)
class Config:
    context: int = 336
    horizon: int = 48
    season: int = 336
    patch: int = 16
    width: int = 48
    heads: int = 4
    layers: int = 2
    dropout: float = 0.05
    mask_ratio: float = 0.4
    source_train_fraction: float = 0.75
    source_stride: int = 8
    target_train_fraction: float = 2 / 3
    target_val_fraction: float = 1 / 6
    train_stride: int = 4
    eval_stride: int = 48
    label_fractions: tuple[float, ...] = (0.1, 0.25, 1.0)
    seeds: tuple[int, ...] = (17, 29, 43)
    batch_size: int = 64
    pretrain_epochs: int = 20
    forecast_epochs: int = 24
    pretrain_lr: float = 0.001
    forecast_lr: float = 0.001
    weight_decay: float = 0.0001
    threads: int = 2

    def __post_init__(self):
        positive = (self.context, self.horizon, self.season, self.patch, self.width,
                    self.heads, self.layers, self.source_stride, self.train_stride,
                    self.eval_stride, self.batch_size, self.pretrain_epochs,
                    self.forecast_epochs, self.threads)
        if any(x <= 0 for x in positive):
            raise ValueError("Lengths, widths, strides and epoch counts must be positive")
        if self.context % self.patch or self.width % self.heads:
            raise ValueError("context must divide into patches; width must divide into heads")
        if not self.horizon <= self.season <= self.context:
            raise ValueError("Require horizon <= season <= context for the seasonal reference")
        if self.horizon > self.context:
            raise ValueError("horizon exceeds context")
        if not 0 < self.mask_ratio < 1 or self.context // self.patch < 2:
            raise ValueError("Masking must leave visible and hidden patches")
        if not 0 < self.source_train_fraction < 1 or not (
            0 < self.target_train_fraction < 1 and 0 < self.target_val_fraction
            and self.target_train_fraction + self.target_val_fraction < 1
        ):
            raise ValueError("Invalid split proportions")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Use distinct seeds")
        if not self.label_fractions or any(not 0 < f <= 1 for f in self.label_fractions):
            raise ValueError("Label fractions must lie in (0, 1]")
        if len(set(self.label_fractions)) != len(self.label_fractions):
            raise ValueError("Use distinct label fractions")
        if not 0 <= self.dropout < 1 or min(self.pretrain_lr, self.forecast_lr) <= 0:
            raise ValueError("Invalid optimization settings")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be nonnegative")

    @classmethod
    def from_json(cls, path: Path):
        values = json.loads(path.read_text())
        for key in ("seeds", "label_fractions"):
            if key in values:
                values[key] = tuple(values[key])
        return cls(**values)

    def to_dict(self):
        return asdict(self)
