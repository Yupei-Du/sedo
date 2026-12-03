import dataclasses
from dataclasses import dataclass, field, fields
from pathlib import Path
import yaml

from .data import (
    TASK_NAME_EXPLICIT,
    TASK_NAME_IMPLICIT,
    normalize_typed_depo_args,
)


@dataclass
class PathsConfig:
    dataset_path: str = ''
    output_dir: str = ''


@dataclass
class TaskConfig:
    name: str = ''
    args: dict = field(default_factory=dict)


@dataclass
class DataConfig:
    online: bool = True
    train_block_size: int = 2048


@dataclass
class LoaderConfig:
    train_batch_size: int = 64
    eval_batch_size: int = 512
    dataloader_num_workers: int = 8
    pin_memory: bool = True


@dataclass
class ModelConfig:
    family: str = 'canon_llama'
    init_strategy: str = ''
    n_layer: int = 8
    n_head: int = 8
    n_kv_heads: int | None = None
    n_embd: int = 512
    intermediate_size: int | None = None
    head_dim: int | None = None
    hidden_act: str = 'silu'
    dropout: float = 0.0
    rms_norm_eps: float = 1e-6
    attention_bias: bool = False
    mlp_bias: bool = False
    gated_mlp: bool = True
    attn_implementation: str = 'sdpa'
    canon_set: str = 'ABCD'
    canon_kernel: int = 4
    canon_bias: bool = False
    canon_activation: bool = False
    canon_residual: bool = True
    qk_norm: bool = True
    rope_dim: int | None = None
    rope_theta: float = 10000.0
    rope_scaling: dict | None = None
    rope_version: str = 'huggingface'



@dataclass
class MtpConfig:
    enabled: bool = False
    loss_type: str = 'future_token_ce'
    num_future_tokens: int = 4
    future_bow_window: int = 4
    bow_loss_weight: float = 1.0


@dataclass
class IcotSiConfig:
    enabled: bool = False
    steps_per_removed_token: int = 3000
    removal_smoothing_lambda: float = 4.0
    reset_optimizer: bool = True


@dataclass
class TrainConfig:
    max_train_steps: int = 875_000      # absolute training end step
    learning_rate: float = 3e-4
    weight_decay: float = 0.03
    adam_beta1: float = 0.9
    adam_beta2: float = 0.98
    adam_epsilon: float = 1e-6
    max_grad_norm: float = 1.0
    gradient_accumulation_steps: int = 1
    log_every_steps: int = 10
    eval_every_steps: int = 5000
    trainer_save_steps: int = 5000
    trainer_save_total_limit: int = 3
    keep_checkpoint_steps: list = field(default_factory=list)
    save_best_checkpoint: bool = True
    keep_only_pinned_at_completion: bool = False
    metric_for_best_model: str = 'eval_val_accuracy'
    trainer_optim: str = 'adamw_torch'
    lr_scheduler_type: str = 'cosine_warmup_with_min_lr'
    lr_scheduler_kwargs: dict = field(default_factory=dict)
    min_lr_rate: float = 0.1
    warmup_steps: int = 1000
    bf16: bool = True
    fp16: bool = False
    ddp_find_unused_parameters: bool = False
    auto_resume: bool = True
    branch_from_checkpoint: str = ''          # source checkpoint for branch/decay runs
    mtp: MtpConfig = field(default_factory=MtpConfig)
    icot_si: IcotSiConfig = field(default_factory=IcotSiConfig)


@dataclass
class RuntimeConfig:
    use_deterministic_algorithms: bool = False
    eval_splits: list = field(default_factory=list)  # empty means every available split



@dataclass
class ExperimentConfig:
    seed: int = 42
    paths: PathsConfig = field(default_factory=PathsConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    data: DataConfig = field(default_factory=DataConfig)
    loader: LoaderConfig = field(default_factory=LoaderConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)


def _build(cls, data):
    data_type_dict = {float: float, int: int, bool: bool, str: str}
    if not isinstance(data, dict):
        data = {}
    kwargs = {}
    for f in fields(cls):
        val = data.get(f.name)
        if dataclasses.is_dataclass(f.type):
            kwargs[f.name] = _build(f.type, val)
        elif val is not None:
            coerce = data_type_dict.get(f.type)
            if coerce is not None and not isinstance(val, f.type):
                val = coerce(val)
            kwargs[f.name] = val
    return cls(**kwargs)

def _collect_unknown_keys(cls, data, prefix=''):
    if not isinstance(data, dict):
        return []

    known_fields = {f.name: f for f in fields(cls)}
    unknown_keys = []
    for key, value in data.items():
        field_info = known_fields.get(key)
        if field_info is None:
            unknown_keys.append(f'{prefix}{key}')
            continue
        if dataclasses.is_dataclass(field_info.type):
            unknown_keys.extend(_collect_unknown_keys(field_info.type, value, prefix=f'{prefix}{key}.'))
    return unknown_keys


def load_config(path):
    data = yaml.safe_load(Path(path).read_text())
    unknown = _collect_unknown_keys(ExperimentConfig, data)
    if unknown:
        raise ValueError(f"Unknown configuration keys: {unknown}")
    cfg = _build(ExperimentConfig, data)
    if cfg.task.name != TASK_NAME_IMPLICIT or cfg.model.family != "canon_llama":
        raise ValueError("These configurations use implicit DEPO and the Canon backbone.")
    cfg.task.args = normalize_typed_depo_args(cfg.task.args, task_name=cfg.task.name)
    return cfg
