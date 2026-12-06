"""Hyperparameters of a transformer run, grouped by the component that reads them; one CLI flag per field."""
from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    name: str = "xlm-roberta-base"  # HF hub encoder; its tokenizer too
    grad_checkpointing: bool = False  # recompute activations in backward: a large model fits a T4, ~30% slower
    freeze_embeddings: bool = True    # the subword table as pretrained (models.token_classifier.freeze_word_embeddings)


@dataclass
class DataConfig:       # src.transformer.dataset, collator
    train_size: int = 0             # 0: every post
    ru_share: float = 0.10          # of train posts in Russian: build_dataset gives 20%, test has 7%
    val_size: int = 0               # 0: every post; fewer for a quick run, Kyiv channel posts kept all
    max_length: int = 512           # subwords per window, at most the model's limit
    stride: int = 128               # subwords two windows of a long post share
    newline_marker: bool = False    # line breaks as ¶: on for XLM-R (blind to them), off for byte-level wechsel
    batch_size: int = 16
    eval_batch_size: int = 32


@dataclass
class OptimConfig:      # HF TrainingArguments
    optimizer: str = "adamw_torch"  # any TrainingArguments.optim
    scheduler: str = "linear"       # any TrainingArguments.lr_scheduler_type
    lr: float = 3e-5                # base; large 1-1.5e-5 (xlm-roberta-large), 2e-5 (roberta-large-wechsel)
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    grad_accum: int = 1             # batches per optimizer step: batch_size 8 x 2 = 16 windows on a T4
    label_smoothing: float = 0.05   # silver labels: softer targets, and probabilities the ensemble can average


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    epochs: int = 2                 # silver labels: noise is learnt after 1-2 epochs
    select_best: bool = False       # keep the epoch of the best val F1; val ranks models against the LB, so off
    seed: int = 42
    wandb_mode: str = "online"
    name: str = ""
