import argparse
import json
import os
import random
import re
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from lightning.fabric import Fabric
from lightning.fabric.strategies import DDPStrategy
from safetensors.torch import load_file
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from transformers.optimization import get_scheduler
from .config import load_config
from .data import (
    SAMPLE_KEY_FIELD as TYPED_DEPO_SAMPLE_KEY_FIELD,
    TASK_NAME_EXPLICIT,
    TASK_NAME_IMPLICIT,
    ensure_eval_dataset,
    make_typed_depo_example_fn,
    make_typed_depo_metrics_fn,
    resolve_eval_dataset_dir,
)
from .packing import (
    CausalLMCollator,
    PackedStatelessDataset,
    build_packed_train_dataloader,
)
from .configuration_llama_canon import LlamaCanonConfig
from .modeling_llama_canon import LlamaCanonForCausalLM
from .future_prediction import FuturePredictionLlamaCanonForCausalLM
from .data_utils import get_dist_info, read_json, read_jsonl
from .train_utils import (
    align_scheduler_to_global_step,
    stack_tensors_with_padding,
    compute_future_bow_loss_sum,
    compute_future_token_loss_sum,
    compute_token_losses,
    load_rng_state,
    maybe_abs_path,
    metric_is_better,
    set_optimizer_lrs,
    sync_optimizer_lrs_with_scheduler,
)


CHECKPOINT_COMPLETE_FILENAME = '.checkpoint_complete'
CHECKPOINT_COMPLETE_CONTENT = '1\n'
CHECKPOINT_REQUIRED_FILENAMES = (
    'config.json',
    'model.safetensors',
    'optimizer.pt',
    'rng_state.pth',
    'scheduler.pt',
    'trainer_state.json',
)
CHECKPOINT_DIR_PATTERN = re.compile(r'checkpoint-(\d+)')


def checkpoint_step(path):
    match = CHECKPOINT_DIR_PATTERN.fullmatch(Path(path).name)
    return int(match.group(1)) if match is not None else None


def checkpoint_is_complete(path):
    path = Path(path)
    if not path.is_dir():
        return False
    if not all((path / name).is_file() for name in CHECKPOINT_REQUIRED_FILENAMES):
        return False

    marker = path / CHECKPOINT_COMPLETE_FILENAME
    if marker.exists():
        try:
            return marker.read_text() == CHECKPOINT_COMPLETE_CONTENT
        except OSError:
            return False

    # Checkpoints written before the completion marker was introduced remain
    # resumable when they contain every file that train.py already required.
    return True


def complete_checkpoints(output_dir):
    checkpoints = []
    for path in Path(output_dir).glob('checkpoint-*'):
        step = checkpoint_step(path)
        if step is not None and checkpoint_is_complete(path):
            checkpoints.append((step, path))
    return sorted(checkpoints, key=lambda item: item[0])


def last_complete_checkpoint(output_dir):
    checkpoints = complete_checkpoints(output_dir)
    return str(checkpoints[-1][1].resolve()) if checkpoints else None


def checkpoint_staging_dir(output_dir, step):
    output_dir = Path(output_dir)
    staging_dir = output_dir / f'.checkpoint-{int(step)}.tmp'
    shutil.rmtree(staging_dir, ignore_errors=True)
    staging_dir.mkdir(parents=True)
    return staging_dir


def publish_checkpoint(staging_dir, checkpoint_dir):
    staging_dir = Path(staging_dir)
    checkpoint_dir = Path(checkpoint_dir)
    missing = [
        name for name in CHECKPOINT_REQUIRED_FILENAMES
        if not (staging_dir / name).is_file()
    ]
    if missing:
        raise ValueError(
            f'cannot publish incomplete checkpoint {staging_dir}: missing {missing}'
        )

    (staging_dir / CHECKPOINT_COMPLETE_FILENAME).write_text(
        CHECKPOINT_COMPLETE_CONTENT
    )
    if checkpoint_dir.exists():
        if checkpoint_is_complete(checkpoint_dir):
            raise FileExistsError(f'checkpoint already exists: {checkpoint_dir}')
        shutil.rmtree(checkpoint_dir)
    os.replace(staging_dir, checkpoint_dir)


def prune_checkpoints(
    output_dir,
    *,
    save_total_limit,
    keep_checkpoint_steps,
    best_model_checkpoint,
):
    if int(save_total_limit) <= 0:
        return

    best_path = (
        Path(best_model_checkpoint).resolve()
        if best_model_checkpoint is not None
        else None
    )
    regular_checkpoints = []
    for step, path in complete_checkpoints(output_dir):
        if step in keep_checkpoint_steps:
            continue
        if best_path is not None and path.resolve() == best_path:
            continue
        regular_checkpoints.append((step, path))

    while len(regular_checkpoints) > int(save_total_limit):
        _, stale = regular_checkpoints.pop(0)
        try:
            shutil.rmtree(stale)
        except OSError as exc:
            print(
                f'warning: could not prune stale checkpoint {stale}: {exc}',
                flush=True,
            )


def prune_unpinned_checkpoints(output_dir, *, keep_checkpoint_steps):
    """Remove rolling recovery checkpoints after a clean final save."""
    for step, path in complete_checkpoints(output_dir):
        if step in keep_checkpoint_steps:
            continue
        try:
            shutil.rmtree(path)
        except OSError as exc:
            print(
                f'warning: could not prune final rolling checkpoint {path}: {exc}',
                flush=True,
            )


def checkpoint_rng_state_path(checkpoint_dir, rank):
    checkpoint_dir = Path(checkpoint_dir)
    rank_path = checkpoint_dir / f'rng_state_rank{int(rank)}.pth'
    return str(rank_path if rank_path.is_file() else checkpoint_dir / 'rng_state.pth')


def validate_resume_layout(
    trainer_state,
    *,
    world_size,
    train_batch_size,
    gradient_accumulation_steps,
):
    expected = {
        'world_size': int(world_size),
        'train_batch_size': int(train_batch_size),
        'gradient_accumulation_steps': int(gradient_accumulation_steps),
    }
    mismatches = []
    for key, current_value in expected.items():
        if key not in trainer_state:
            continue
        saved_value = int(trainer_state[key])
        if saved_value != current_value:
            mismatches.append(f'{key}: checkpoint={saved_value}, current={current_value}')
    if mismatches:
        raise ValueError(
            'resume layout does not match the checkpoint: ' + '; '.join(mismatches)
        )


def parse_cli_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='path to training yaml config')
    parser.add_argument(
        '--eval-only',
        action='store_true',
        help='Load the last complete checkpoint, evaluate it, and exit without training.',
    )
    parser.add_argument(
        '--eval-split',
        action='append',
        default=[],
        help='Evaluation split used by --eval-only. Repeat to evaluate multiple splits.',
    )
    parser.add_argument(
        '--eval-output',
        help='Optional JSON path for --eval-only metrics.',
    )
    return parser.parse_args()


def main():
    cli_args = parse_cli_args()
    cfg = load_config(cli_args.config)
    if cli_args.eval_only:
        if not Path(cfg.paths.output_dir).is_dir():
            raise FileNotFoundError(
                f'--eval-only output directory does not exist: {cfg.paths.output_dir}'
            )
        if not cfg.train.auto_resume:
            raise ValueError('--eval-only requires train.auto_resume=true')
    else:
        os.makedirs(cfg.paths.output_dir, exist_ok=True)
        shutil.copyfile(cli_args.config, Path(cfg.paths.output_dir) / 'train_config.yaml')

    if cfg.runtime.use_deterministic_algorithms:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True, warn_only=False)
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    accelerator = 'cuda' if torch.cuda.is_available() else 'cpu'
    precision = '32-true'
    if accelerator != 'cpu':
        if cfg.train.bf16:
            precision = 'bf16-mixed'
        elif cfg.train.fp16:
            precision = '16-mixed'

    world_size_from_env = int(os.environ.get('WORLD_SIZE', 1))
    local_world_size = int(os.environ.get('LOCAL_WORLD_SIZE', world_size_from_env))
    # generally it is expected that different nodes have the same number of GPUs
    num_nodes = max(1, world_size_from_env // max(1, local_world_size))
    strategy = (
        DDPStrategy(find_unused_parameters=bool(cfg.train.ddp_find_unused_parameters))
        if world_size_from_env > 1 else 'auto'  # usually auto can handle ddp but we need to configure "find_unused_parameters"
    )
    fabric = Fabric(
        accelerator=accelerator,
        devices=local_world_size if world_size_from_env > 1 else 1,
        num_nodes=num_nodes,
        strategy=strategy,
        precision=precision,
    )
    fabric.launch()

    rank, world_size = get_dist_info()
    metric_for_best_model = str(cfg.train.metric_for_best_model)

    def rank0_print(msg):
        if rank == 0:
            print(msg, flush=True)

    max_train_steps = int(cfg.train.max_train_steps)
    train_batch_size = int(cfg.loader.train_batch_size)
    eval_batch_size = int(cfg.loader.eval_batch_size)
    ga = int(cfg.train.gradient_accumulation_steps)
    log_every_steps = int(cfg.train.log_every_steps)
    eval_every_steps = int(cfg.train.eval_every_steps)
    save_every_steps = int(cfg.train.trainer_save_steps)
    save_total_limit = int(cfg.train.trainer_save_total_limit)
    save_best_checkpoint = bool(cfg.train.save_best_checkpoint)
    keep_only_pinned_at_completion = bool(
        cfg.train.keep_only_pinned_at_completion
    )
    branch_checkpoint = maybe_abs_path(cfg.train.branch_from_checkpoint)
    resume_checkpoint = (
        maybe_abs_path(last_complete_checkpoint(cfg.paths.output_dir))
        if cfg.train.auto_resume
        else None
    )
    if (
        branch_checkpoint
        and resume_checkpoint is None
        and not checkpoint_is_complete(branch_checkpoint)
    ):
        raise ValueError(
            f'branch checkpoint is incomplete or unreadable: {branch_checkpoint}'
        )

    rank0_print(f'rank={rank}, world_size={world_size}')
    rank0_print(f'dataset_path={cfg.paths.dataset_path}')
    rank0_print(f'task_name={cfg.task.name}')
    rank0_print(f'gradient_accumulation_steps={ga}')
    rank0_print(f'precision={precision}')
    if world_size > 1:
        rank0_print(f'local_world_size={local_world_size}, num_nodes={num_nodes}')
        rank0_print(f'ddp_find_unused_parameters={cfg.train.ddp_find_unused_parameters}')

    scheduler_type = str(cfg.train.lr_scheduler_type)
    scheduler_specific_kwargs = dict(cfg.train.lr_scheduler_kwargs)
    if 'min_lr' in scheduler_type and 'min_lr_rate' not in scheduler_specific_kwargs:
        scheduler_specific_kwargs['min_lr_rate'] = float(cfg.train.min_lr_rate)
    scheduler_num_training_steps = (
        None
        if scheduler_type == 'warmup_stable_decay' and 'num_stable_steps' in scheduler_specific_kwargs
        else max_train_steps
    )
    rank0_print(f'lr_scheduler_type={scheduler_type}')
    if scheduler_specific_kwargs:
        rank0_print(f'lr_scheduler_kwargs={scheduler_specific_kwargs}')

    start_global_step = 0
    best_metric = None
    best_metric_step = None
    best_model_checkpoint = None
    eval_history = {}
    train_history = {}
    state_checkpoint = resume_checkpoint or branch_checkpoint
    keep_checkpoint_steps = {int(step) for step in cfg.train.keep_checkpoint_steps}

    if state_checkpoint:
        trainer_state = read_json(os.path.join(state_checkpoint, 'trainer_state.json'))
        if resume_checkpoint:
            validate_resume_layout(
                trainer_state,
                world_size=world_size,
                train_batch_size=train_batch_size,
                gradient_accumulation_steps=ga,
            )
        start_global_step = int(trainer_state['global_step'])
        best_metric = trainer_state.get('best_metric')
        if best_metric is not None:
            best_metric = float(best_metric)
        best_metric_step = trainer_state.get('best_metric_step')
        if best_metric_step is not None:
            best_metric_step = int(best_metric_step)
        best_model_checkpoint = maybe_abs_path(trainer_state.get('best_model_checkpoint'))
        eval_history = dict(trainer_state.get('eval_history', {}))
        train_history = dict(trainer_state.get('train_history', {}))
    if resume_checkpoint:
        rank0_print(
            f'resume_checkpoint={resume_checkpoint}, global_step={start_global_step}'
        )
    elif branch_checkpoint:
        rank0_print(
            f'branch_from_checkpoint={branch_checkpoint}, global_step={start_global_step}, scheduler_reset=true'
        )
    else:
        rank0_print('scratch_start=true, global_step=0')

    if start_global_step > max_train_steps:
        raise ValueError(
            f'train.max_train_steps={max_train_steps} is smaller than start_global_step={start_global_step}'
        )
    start_block_ordinal = start_global_step * ga * train_batch_size

    task_args = dict(cfg.task.args)
    task_name = str(cfg.task.name)
    mtp_enabled = bool(cfg.train.mtp.enabled)
    mtp_cfg = cfg.train.mtp
    mtp_loss_type = str(mtp_cfg.loss_type) if mtp_enabled else ''
    standard_mtp_enabled = mtp_loss_type == 'future_token_ce'
    future_bow_enabled = mtp_loss_type == 'future_bow_bce'
    icot_si_enabled = bool(cfg.train.icot_si.enabled)
    icot_si_cfg = cfg.train.icot_si
    icot_si_max_trace_tokens = None
    future_bow_token_ids = None
    if icot_si_enabled and task_name in {TASK_NAME_IMPLICIT, TASK_NAME_EXPLICIT}:
        icot_si_max_trace_tokens = (
            (int(task_args['train_max_hops']) - 1) * int(task_args['max_tlen'])
        )
    eval_rows_by_split: dict[str, list[dict]] = {}
    if rank == 0:
        ensure_eval_dataset(cfg.paths.dataset_path, task_args, task_name=task_name)
    fabric.barrier()
    eval_dataset_dir = resolve_eval_dataset_dir(
        cfg.paths.dataset_path,
        task_args,
        task_name=task_name,
    )
    rank0_print(f'resolved_dataset_path={eval_dataset_dir}')
    vocab_info = read_json(os.path.join(eval_dataset_dir, 'vocab_dict.json'))
    vocab_dict = vocab_info['vocab_dict']
    vocab_size = max(int(v) for v in vocab_dict.values()) + 1
    make_example_fn = make_typed_depo_example_fn(
        base_seed=cfg.seed,
        split='train',
        task_name=task_name,
        steps_per_removed_token=(
            int(icot_si_cfg.steps_per_removed_token)
            if icot_si_enabled
            else None
        ),
        removal_smoothing_lambda=float(icot_si_cfg.removal_smoothing_lambda),
        blocks_per_optimizer_step=ga * train_batch_size,
        **task_args,
    )
    compute_metrics_fn = make_typed_depo_metrics_fn(
        vocab_dict=vocab_dict,
        task_name=task_name,
        task_args=task_args,
    )
    sample_key_field = TYPED_DEPO_SAMPLE_KEY_FIELD
    for split_name in ('val', 'test'):
        eval_rows_by_split[split_name] = list(
            read_jsonl(os.path.join(eval_dataset_dir, f'{split_name}.jsonl'))
        )
    if future_bow_enabled:
        future_bow_token_ids = torch.tensor(
            sorted({int(token_id) for token_id in vocab_dict.values()}),
            dtype=torch.long,
            device=fabric.device,
        )
    bos_token_id = int(vocab_dict['<bos>'])

    heldout_keys = {row[sample_key_field] for rows in eval_rows_by_split.values() for row in rows}
    requested_eval_splits = (
        list(cli_args.eval_split)
        if cli_args.eval_only and cli_args.eval_split
        else list(cfg.runtime.eval_splits)
    )
    if requested_eval_splits:
        missing_eval_splits = [
            split for split in requested_eval_splits
            if split not in eval_rows_by_split
        ]
        if missing_eval_splits:
            raise ValueError(
                'runtime.eval_splits are not available: '
                + ', '.join(missing_eval_splits)
            )
        evaluation_split_names = requested_eval_splits
    else:
        evaluation_split_names = list(eval_rows_by_split)
    rank0_print(f'eval_splits={evaluation_split_names}')

    end_block_ordinal = max_train_steps * ga * train_batch_size
    train_dataset = PackedStatelessDataset(
        make_example_fn=make_example_fn,
        start_block_ordinal=start_block_ordinal,
        end_block_ordinal=end_block_ordinal,
        block_size=cfg.data.train_block_size,
        heldout_keys=heldout_keys,
        sample_key_field=sample_key_field,
    )
    model_config = LlamaCanonConfig(
        vocab_size=vocab_size,
        hidden_size=cfg.model.n_embd,
        intermediate_size=cfg.model.intermediate_size if cfg.model.intermediate_size is not None else cfg.model.n_embd * 4,
        num_hidden_layers=cfg.model.n_layer,
        num_attention_heads=cfg.model.n_head,
        num_key_value_heads=cfg.model.n_kv_heads if cfg.model.n_kv_heads is not None else cfg.model.n_head,
        hidden_act=cfg.model.hidden_act,
        max_position_embeddings=cfg.data.train_block_size,
        rms_norm_eps=cfg.model.rms_norm_eps,
        attention_bias=cfg.model.attention_bias,
        attention_dropout=cfg.model.dropout,
        mlp_bias=cfg.model.mlp_bias,
        gated_mlp=cfg.model.gated_mlp,
        head_dim=cfg.model.head_dim,
        rope_theta=cfg.model.rope_theta,
        rope_scaling=cfg.model.rope_scaling,
        bos_token_id=int(vocab_dict['<bos>']),
        eos_token_id=int(vocab_dict['<eos>']),
        pad_token_id=int(vocab_dict['<pad>']),
        attn_implementation=cfg.model.attn_implementation,
        canon_set=cfg.model.canon_set,
        canon_bias=cfg.model.canon_bias,
        canon_activation=cfg.model.canon_activation,
        canon_kernel=cfg.model.canon_kernel,
        canon_residual=cfg.model.canon_residual,
        qk_norm=cfg.model.qk_norm,
        rope_dim=cfg.model.rope_dim,
        rope_version=cfg.model.rope_version,
    )
    if mtp_enabled:
        num_prediction_heads = (
            int(mtp_cfg.num_future_tokens) if standard_mtp_enabled else 2
        )
        backbone = FuturePredictionLlamaCanonForCausalLM(
            model_config,
            num_prediction_heads=num_prediction_heads,
        )
    else:
        backbone = LlamaCanonForCausalLM(model_config)
    backbone.config.use_cache = False
    model = backbone
    total_params = sum(p.numel() for p in model.parameters())
    rank0_print(f'model_params={total_params:,}')

    pad_token_id = int(vocab_dict['<pad>'])
    train_collator = CausalLMCollator(
        pad_token_id=pad_token_id,
        packed_sequences=True,
    )
    eval_collator = CausalLMCollator(
        pad_token_id=pad_token_id,
        packed_sequences=False,
    )
    train_loader = build_packed_train_dataloader(
        train_dataset,
        train_collator,
        batch_size=train_batch_size,
        num_workers=int(cfg.loader.dataloader_num_workers),
        pin_memory=bool(cfg.loader.pin_memory),
        seed=int(cfg.seed),
    )
    train_loader = fabric.setup_dataloaders(train_loader, use_distributed_sampler=False)

    checkpoint_to_load = resume_checkpoint or branch_checkpoint
    if checkpoint_to_load:
        state = load_file(os.path.join(checkpoint_to_load, 'model.safetensors'))
        model.load_state_dict(state, strict=True)
        # Release safetensors' memory mapping before old checkpoints are pruned.
        del state

    model = fabric.setup(model)

    optimizer_name = str(cfg.train.trainer_optim)
    if optimizer_name in {'adamw_torch', 'adamw_torch_fused'}:
        optimizer_kwargs = {}
        if optimizer_name == 'adamw_torch_fused':
            # use fused AdamW only if CUDA is available
            if torch.cuda.is_available():
                optimizer_kwargs['fused'] = True
            else:
                rank0_print('trainer_optim=adamw_torch_fused requested but CUDA unavailable; falling back to AdamW')
        # separate decay and no-decay parameters
        trainable_named_params = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
        decay_params = [
            param for name, param in trainable_named_params if param.ndim > 1 and not name.endswith('.bias')
        ]
        no_decay_params = [
            param for name, param in trainable_named_params if param.ndim <= 1 or name.endswith('.bias')
        ]
        # create optimizer
        optimizer = torch.optim.AdamW(
            [
                {'params': decay_params, 'weight_decay': float(cfg.train.weight_decay)},
                {'params': no_decay_params, 'weight_decay': 0.0},
            ],
            lr=cfg.train.learning_rate,
            betas=(cfg.train.adam_beta1, cfg.train.adam_beta2),
            eps=cfg.train.adam_epsilon,
            **optimizer_kwargs,
        )
    else:
        raise ValueError(f'Unsupported optimizer: {optimizer_name!r}')

    optimizer = fabric.setup_optimizers(optimizer)
    scaler = getattr(getattr(fabric.strategy, 'precision', None), 'scaler', None)

    rng_state_path = None
    if state_checkpoint:
        optimizer.load_state_dict(torch.load(os.path.join(state_checkpoint, 'optimizer.pt'), map_location='cpu', weights_only=False))
        if scaler is not None:
            scaler.load_state_dict(torch.load(os.path.join(state_checkpoint, 'scaler.pt'), map_location='cpu', weights_only=False))
        rng_state_path = checkpoint_rng_state_path(state_checkpoint, rank)

    def build_scheduler():
        return get_scheduler(
            name=scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=cfg.train.warmup_steps,
            num_training_steps=scheduler_num_training_steps,
            scheduler_specific_kwargs=scheduler_specific_kwargs or None,
        )

    if resume_checkpoint:
        scheduler = build_scheduler()
        scheduler.load_state_dict(torch.load(os.path.join(resume_checkpoint, 'scheduler.pt'), map_location='cpu', weights_only=False))
        # loading scheduler state restores the scheduler's step counters, but does not
        # automatically write the restored lr back into optimizer.param_groups
        sync_optimizer_lrs_with_scheduler(optimizer, scheduler)
    else:
        if branch_checkpoint:
            # override optimizer lrs with source base lrs because they are required to be the same
            source_base_lrs = [
                float(lr)
                for lr in torch.load(
                    os.path.join(branch_checkpoint, 'scheduler.pt'),
                    map_location='cpu',
                    weights_only=False,
                )['base_lrs']
            ]
            set_optimizer_lrs(optimizer, source_base_lrs, set_initial_lrs=True)

        scheduler = build_scheduler()
        if branch_checkpoint:
            # branch creates a fresh scheduler, so we must advance it from step 0
            # to the inherited absolute global_step before training continues
            align_scheduler_to_global_step(optimizer, scheduler, start_global_step)

    def model_forward(batch):
        model_batch = {
            key: value
            for key, value in batch.items()
            if key != 'labels' and not str(key).startswith('meta_')
        }
        return model(**model_batch)

    def evaluate_all(step):
        nonlocal best_metric, best_metric_step, best_model_checkpoint, eval_history
        metrics = {}
        model.eval()

        for split_name in evaluation_split_names:
            split_rows = eval_rows_by_split[split_name]
            if world_size > 1:
                split_rows = split_rows[rank::world_size]
            split_loader = DataLoader(
                split_rows,
                batch_size=eval_batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=bool(cfg.loader.pin_memory),
                drop_last=False,
                collate_fn=eval_collator,
                generator=torch.Generator().manual_seed(
                    int(cfg.seed) + sum((i + 1) * ord(ch) for i, ch in enumerate(split_name))
                ),
            )
            split_loader = fabric.setup_dataloaders(split_loader, use_distributed_sampler=False)
            eval_passes = [(f"eval_{split_name}", None)]
            preds_by_metric = {metric_prefix: [] for metric_prefix, _ in eval_passes}
            local_inputs = []
            local_labels = []
            local_token_meta = {}
            ntp_loss_sum_by_metric = {metric_prefix: 0.0 for metric_prefix, _ in eval_passes}
            ntp_token_count_by_metric = {metric_prefix: 0 for metric_prefix, _ in eval_passes}

            with torch.no_grad():
                for batch_idx, batch in enumerate(split_loader):
                    local_inputs.append(batch['input_ids'].detach().cpu())
                    local_labels.append(batch['labels'].detach().cpu())
                    for key, value in batch.items():
                        if str(key).startswith('meta_') and getattr(value, 'ndim', 0) == 2:
                            local_token_meta.setdefault(key, []).append(value.detach().cpu())
                    with fabric.autocast():
                        outputs = model_forward(batch)
                        logits_by_metric = {eval_passes[0][0]: outputs.logits}

                    for metric_prefix, _ in eval_passes:
                        logits = logits_by_metric[metric_prefix]
                        labels = batch['labels']
                        valid_token_mask = labels != -100
                        micro_ntp_token_count = valid_token_mask.sum()
                        if int(micro_ntp_token_count.detach().item()) <= 0:
                            raise ValueError('batch contains no supervised tokens')
                        ntp_token_loss = compute_token_losses(logits, labels)
                        ntp_loss_sum = ntp_token_loss[valid_token_mask].sum()
                        ntp_loss_sum_by_metric[metric_prefix] += float(ntp_loss_sum.detach().float().cpu().item())
                        ntp_token_count_by_metric[metric_prefix] += int(micro_ntp_token_count.detach().cpu().item())
                        pred_logits = logits.detach()
                        preds_by_metric[metric_prefix].append(pred_logits.argmax(dim=-1).cpu())

            if world_size > 1:
                gathered_input_parts = [None] * world_size if rank == 0 else None
                dist.gather_object(local_inputs, gathered_input_parts, dst=0)
                gathered_label_parts = [None] * world_size if rank == 0 else None
                dist.gather_object(local_labels, gathered_label_parts, dst=0)
                gathered_token_meta_parts = [None] * world_size if rank == 0 else None
                dist.gather_object(local_token_meta, gathered_token_meta_parts, dst=0)
            else:
                gathered_input_parts = [local_inputs]
                gathered_label_parts = [local_labels]
                gathered_token_meta_parts = [local_token_meta]

            if rank == 0:
                gathered_inputs = [rank_input for rank_inputs in gathered_input_parts for rank_input in rank_inputs]
                gathered_input_array = stack_tensors_with_padding(gathered_inputs, pad_value=pad_token_id).numpy()
                gathered_labels = [rank_label for rank_labels in gathered_label_parts for rank_label in rank_labels]
                gathered_label_array = stack_tensors_with_padding(gathered_labels, pad_value=-100).numpy()
                gathered_token_meta_arrays = {}
                meta_keys = sorted({key for part in gathered_token_meta_parts for key in part})
                for key in meta_keys:
                    tensors = [
                        tensor
                        for rank_part in gathered_token_meta_parts
                        for tensor in rank_part.get(key, [])
                    ]
                    gathered_token_meta_arrays[key] = stack_tensors_with_padding(tensors, pad_value=0).numpy()

            for metric_prefix, _ in eval_passes:
                rank_result = {
                    'ntp_loss_sum': float(ntp_loss_sum_by_metric[metric_prefix]),
                    'ntp_token_count': int(ntp_token_count_by_metric[metric_prefix]),
                    'predictions': preds_by_metric[metric_prefix],
                }
                if world_size > 1:
                    gathered_metric_parts = [None] * world_size if rank == 0 else None
                    dist.gather_object(rank_result, gathered_metric_parts, dst=0)
                else:
                    gathered_metric_parts = [rank_result]

                if rank == 0:
                    gathered_ntp_loss_sum = sum(
                        float(rank_result['ntp_loss_sum']) for rank_result in gathered_metric_parts
                    )
                    gathered_ntp_token_count = sum(
                        int(rank_result['ntp_token_count']) for rank_result in gathered_metric_parts
                    )
                    gathered_preds = [
                        pred for rank_result in gathered_metric_parts for pred in rank_result['predictions']
                    ]
                    metrics[f'{metric_prefix}_loss'] = float(gathered_ntp_loss_sum / max(1, gathered_ntp_token_count))
                    for key, value in compute_metrics_fn(
                        predictions=stack_tensors_with_padding(gathered_preds, pad_value=0).numpy(),
                        labels=gathered_label_array,
                        input_ids=gathered_input_array,
                        **gathered_token_meta_arrays,
                    ).items():
                        metrics[f'{metric_prefix}_{key}'] = float(value)

        if world_size > 1:
            metrics_box = [metrics if rank == 0 else None]
            dist.broadcast_object_list(metrics_box, src=0)
            metrics = metrics_box[0]

        model.train()

        if cli_args.eval_only:
            return metrics, False

        candidate_metric = float(metrics[metric_for_best_model])
        is_best = metric_is_better(metric_for_best_model, candidate_metric, best_metric)
        if is_best:
            best_metric = candidate_metric
            best_metric_step = int(step)
            best_model_checkpoint = (
                os.path.join(cfg.paths.output_dir, f'checkpoint-{step}')
                if save_best_checkpoint
                else None
            )
        eval_history[str(int(step))] = metrics
        return metrics, is_best

    def save_checkpoint(step):
        ckpt_dir = Path(cfg.paths.output_dir) / f'checkpoint-{step}'
        staging_dir = Path(cfg.paths.output_dir) / f'.checkpoint-{step}.tmp'
        raw_model = getattr(model, 'module', model)
        if rank == 0:
            staging_dir = checkpoint_staging_dir(cfg.paths.output_dir, step)
        fabric.barrier()

        if rank == 0:
            save_file(
                _state_dict_for_save(raw_model),
                str(staging_dir / 'model.safetensors'),
            )
            (staging_dir / 'config.json').write_text(
                json.dumps(raw_model.config.to_dict(), indent=2, sort_keys=True)
            )
            torch.save(optimizer.state_dict(), staging_dir / 'optimizer.pt')
            torch.save(scheduler.state_dict(), staging_dir / 'scheduler.pt')
            if scaler is not None:
                torch.save(scaler.state_dict(), staging_dir / 'scaler.pt')

        rng_state = {
            'python': random.getstate(),
            'numpy': np.random.get_state(),
            'cpu': torch.random.get_rng_state(),
        }
        if torch.cuda.is_available():
            rng_state['cuda'] = torch.cuda.get_rng_state_all()
        rank_rng_path = staging_dir / f'rng_state_rank{rank}.pth'
        torch.save(rng_state, rank_rng_path)
        if rank == 0:
            shutil.copyfile(rank_rng_path, staging_dir / 'rng_state.pth')
        fabric.barrier()

        if rank == 0:
            trainer_state = {
                'best_metric': best_metric,
                'best_metric_step': best_metric_step,
                'best_model_checkpoint': best_model_checkpoint,
                'checkpoint_format_version': 1,
                'epoch': float(step) / float(max_train_steps),
                'eval_history': eval_history,
                'eval_steps': eval_every_steps,
                'global_step': int(step),
                'gradient_accumulation_steps': ga,
                'keep_checkpoint_steps': sorted(keep_checkpoint_steps),
                'logging_steps': log_every_steps,
                'max_steps': max_train_steps,
                'metric_for_best_model': metric_for_best_model,
                'save_steps': save_every_steps,
                'train_batch_size': train_batch_size,
                'train_history': train_history,
                'world_size': world_size,
            }
            (staging_dir / 'trainer_state.json').write_text(
                json.dumps(trainer_state, indent=2, sort_keys=True)
            )
            publish_checkpoint(staging_dir, ckpt_dir)
            prune_checkpoints(
                cfg.paths.output_dir,
                save_total_limit=save_total_limit,
                keep_checkpoint_steps=keep_checkpoint_steps,
                best_model_checkpoint=best_model_checkpoint,
            )
        fabric.barrier()

        return str(ckpt_dir)

    def _state_dict_for_save(raw_model):
        state = {}
        seen_ptrs = set()
        for key, value in raw_model.state_dict().items():
            tensor = value.detach().cpu()
            storage_ptr = tensor.untyped_storage().data_ptr()
            if storage_ptr in seen_ptrs:
                tensor = tensor.clone()
            else:
                seen_ptrs.add(storage_ptr)
            state[key] = tensor
        return state

    if rng_state_path is not None:
        load_rng_state(rng_state_path)

    model.train()
    optimizer.zero_grad(set_to_none=True)

    global_step = int(start_global_step)
    running_ntp_loss_sum = 0.0
    running_aux_loss_sum = 0.0
    running_aux_target_count = 0
    running_bow_anchor_count = 0
    running_bow_positive_type_count = 0
    running_ntp_token_count = 0
    micro_batches_in_step = 0
    run_start = time.time()

    if cli_args.eval_only:
        if resume_checkpoint is None:
            raise FileNotFoundError(
                f'--eval-only found no complete checkpoint under {cfg.paths.output_dir}'
            )
        metrics, _ = evaluate_all(global_step)
        if rank == 0:
            rank0_print(f'eval_only@{global_step}: {metrics}')
            output_path = (
                Path(cli_args.eval_output)
                if cli_args.eval_output
                else Path(cfg.paths.output_dir)
                / 'eval'
                / f'{"_".join(evaluation_split_names)}_checkpoint-{global_step}.json'
            )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = output_path.with_name(f'.{output_path.name}.tmp')
            temporary_path.write_text(
                json.dumps(
                    {
                        'checkpoint': str(resume_checkpoint),
                        'global_step': int(global_step),
                        'metrics': metrics,
                    },
                    indent=2,
                    sort_keys=True,
                ) + '\n'
            )
            temporary_path.replace(output_path)
            rank0_print(f'eval_output={output_path}')
        fabric.barrier()
        return

    while global_step < max_train_steps:
        for batch in train_loader:
            icot_si_stage = None
            if icot_si_enabled:
                icot_si_stage = int(global_step) // int(
                    icot_si_cfg.steps_per_removed_token
                )
                previous_stage = (
                    int(global_step - 1) // int(icot_si_cfg.steps_per_removed_token)
                    if global_step > 0
                    else icot_si_stage
                )
                if (
                    micro_batches_in_step == 0
                    and icot_si_stage != previous_stage
                    and icot_si_stage <= int(icot_si_max_trace_tokens)
                    and bool(icot_si_cfg.reset_optimizer)
                ):
                    optimizer.state.clear()
                    rank0_print(
                        f'icot_si_stage={icot_si_stage} optimizer_reset=true'
                    )

            # prepare data and compute token counts
            micro_batches_in_step += 1
            should_step = micro_batches_in_step % ga == 0
            labels = batch['labels']
            valid_token_mask = labels != -100
            micro_ntp_token_count = int(valid_token_mask.sum().detach().cpu().item())
            if micro_ntp_token_count <= 0:
                raise ValueError('batch contains no supervised tokens')
            micro_bow_anchor_count = 0
            micro_bow_positive_type_count = 0
            micro_aux_target_count = 0

            global_ntp_token_count = torch.tensor(micro_ntp_token_count, dtype=torch.long, device=fabric.device)
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(global_ntp_token_count, op=dist.ReduceOp.SUM)

            global_aux_target_count = None

            with fabric.no_backward_sync(model, enabled=not should_step):
                with fabric.autocast():
                    # ntp loss
                    outputs = model_forward(batch)
                    ntp_token_loss = compute_token_losses(outputs.logits, labels)
                    micro_ntp_loss_sum = ntp_token_loss[valid_token_mask].sum()
                    ntp_loss_mean = micro_ntp_loss_sum / global_ntp_token_count.to(dtype=micro_ntp_loss_sum.dtype)

                    # Future-prediction loss.
                    if standard_mtp_enabled:
                        if outputs.future_logits is None:
                            raise ValueError('standard MTP training requires future_logits')
                        micro_aux_loss_sum, micro_aux_target_count = compute_future_token_loss_sum(
                            outputs.future_logits,
                            batch['input_ids'],
                            labels,
                            batch['attention_mask'],
                            bos_token_id=bos_token_id,
                        )
                        global_aux_target_count = torch.tensor(
                            micro_aux_target_count,
                            dtype=torch.long,
                            device=fabric.device,
                        )
                        if dist.is_available() and dist.is_initialized():
                            dist.all_reduce(global_aux_target_count, op=dist.ReduceOp.SUM)
                        aux_loss_mean = micro_aux_loss_sum / global_aux_target_count.to(
                            dtype=micro_aux_loss_sum.dtype
                        ).clamp_min(1)
                        # Head 1 is already ordinary next-token prediction.
                        total_loss_mean = aux_loss_mean
                    elif future_bow_enabled:
                        if outputs.future_logits is None:
                            raise ValueError('future-window BoW training requires future_logits')
                        (
                            micro_aux_loss_sum,
                            micro_aux_target_count,
                            micro_bow_anchor_count,
                            micro_bow_positive_type_count,
                        ) = compute_future_bow_loss_sum(
                            outputs.future_logits[:, :, 1, :],
                            batch['input_ids'],
                            labels,
                            batch['attention_mask'],
                            bos_token_id=bos_token_id,
                            future_bow_window=int(mtp_cfg.future_bow_window),
                            vocabulary_token_ids=future_bow_token_ids,
                        )
                        global_aux_target_count = torch.tensor(
                            micro_aux_target_count,
                            dtype=torch.long,
                            device=fabric.device,
                        )
                        if dist.is_available() and dist.is_initialized():
                            dist.all_reduce(global_aux_target_count, op=dist.ReduceOp.SUM)
                        aux_loss_mean = micro_aux_loss_sum / global_aux_target_count.to(
                            dtype=micro_aux_loss_sum.dtype
                        ).clamp_min(1)
                        total_loss_mean = (
                            ntp_loss_mean
                            + float(mtp_cfg.bow_loss_weight) * aux_loss_mean
                        )
                    else:
                        micro_aux_loss_sum = None
                        total_loss_mean = ntp_loss_mean

                # compute gradient for each micro-batch
                fabric.backward((total_loss_mean / float(ga)) * float(world_size))

            running_ntp_loss_sum += float(micro_ntp_loss_sum.detach().cpu().item())
            running_ntp_token_count += micro_ntp_token_count
            if mtp_enabled:
                running_aux_loss_sum += float(micro_aux_loss_sum.detach().cpu().item())
                running_aux_target_count += micro_aux_target_count
            if future_bow_enabled:
                running_bow_anchor_count += micro_bow_anchor_count
                running_bow_positive_type_count += micro_bow_positive_type_count

            if not should_step:
                continue

            grad_norm = None
            if float(cfg.train.max_grad_norm) > 0:
                grad_norm = float(
                    fabric.clip_gradients(model, optimizer, max_norm=float(cfg.train.max_grad_norm)).item()
                )

            lr_used_this_step = float(optimizer.param_groups[0]['lr'])
            optimizer.step()
            scheduler.step()
            lr_after_scheduler_step = float(scheduler.get_last_lr()[0])
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            micro_batches_in_step = 0
            if log_every_steps > 0 and global_step % log_every_steps == 0:
                running_loss_stats = torch.tensor(
                    [
                        running_ntp_loss_sum,
                        running_aux_loss_sum,
                        float(running_aux_target_count),
                        float(running_ntp_token_count),
                        float(running_bow_anchor_count),
                        float(running_bow_positive_type_count),
                    ],
                    dtype=torch.float64,
                    device=fabric.device,
                )
                if dist.is_available() and dist.is_initialized():
                    dist.all_reduce(running_loss_stats, op=dist.ReduceOp.SUM)
                avg_ntp_loss_mean = float((running_loss_stats[0] / running_loss_stats[3].clamp_min(1.0)).item())
                aux_target_count_value = 0
                bow_anchor_count_value = int(running_loss_stats[4].item())
                bow_positive_type_count_value = int(running_loss_stats[5].item())
                avg_aux_loss_mean = 0.0
                if mtp_enabled:
                    aux_target_count_value = int(running_loss_stats[2].item())
                    if aux_target_count_value > 0:
                        avg_aux_loss_mean = float(
                            (running_loss_stats[1] / running_loss_stats[2].clamp_min(1.0)).item()
                        )
                    if standard_mtp_enabled:
                        avg_total_loss = avg_aux_loss_mean
                    else:
                        avg_total_loss = (
                            avg_ntp_loss_mean
                            + float(mtp_cfg.bow_loss_weight) * avg_aux_loss_mean
                        )
                else:
                    avg_total_loss = avg_ntp_loss_mean
                train_history[str(int(global_step))] = {'loss': avg_total_loss}
                rank0_print(f"step={global_step} loss={avg_total_loss:.6f} lr={lr_used_this_step:.3g}")
                running_ntp_loss_sum = 0.0
                running_aux_loss_sum = 0.0
                running_aux_target_count = 0
                running_bow_anchor_count = 0
                running_bow_positive_type_count = 0
                running_ntp_token_count = 0

            should_eval = eval_every_steps > 0 and global_step % eval_every_steps == 0
            force_save = False
            if should_eval:
                metrics, is_best = evaluate_all(global_step)
                force_save = is_best and save_best_checkpoint
                if rank == 0:
                    rank0_print(f'eval@{global_step}: {metrics}')
                    if is_best:
                        rank0_print(
                            f'new best @ step={global_step}: {metric_for_best_model}={float(metrics[metric_for_best_model]):.6f}'
                        )
                fabric.barrier()

            should_save = save_every_steps > 0 and global_step % save_every_steps == 0
            final_eval_pending = global_step >= max_train_steps and not should_eval
            if (
                (should_save or force_save or global_step in keep_checkpoint_steps)
                and not final_eval_pending
            ):
                ckpt_dir = save_checkpoint(global_step)
                if rank == 0:
                    rank0_print(f'saved {os.path.basename(ckpt_dir)}')

            if global_step >= max_train_steps:
                break

    final_eval_ran = False
    made_progress = global_step > start_global_step
    if made_progress and (
        eval_every_steps <= 0 or global_step % eval_every_steps != 0
    ):
        metrics, is_best = evaluate_all(global_step)
        final_eval_ran = True
        if rank == 0:
            rank0_print(f'final_eval@{global_step}: {metrics}')
            if is_best:
                rank0_print(
                    f'new best @ step={global_step}: {metric_for_best_model}={float(metrics[metric_for_best_model]):.6f}'
                )
        fabric.barrier()

    checkpoint_step_dir = Path(cfg.paths.output_dir) / f'checkpoint-{global_step}'
    if made_progress and (
        final_eval_ran or not checkpoint_is_complete(checkpoint_step_dir)
    ):
        ckpt_dir = save_checkpoint(global_step)
        if rank == 0:
            rank0_print(f'saved {os.path.basename(ckpt_dir)}')

    if keep_only_pinned_at_completion:
        if not checkpoint_is_complete(checkpoint_step_dir):
            raise ValueError(
                'cannot prune rolling checkpoints before the final checkpoint is complete'
            )
        if rank == 0:
            prune_unpinned_checkpoints(
                cfg.paths.output_dir,
                keep_checkpoint_steps=keep_checkpoint_steps,
            )
        fabric.barrier()

    if rank == 0 and best_model_checkpoint is not None:
        rank0_print(f'best_model_checkpoint={best_model_checkpoint}')
    if rank == 0 and best_metric is not None:
        rank0_print(f'best_metric={best_metric:.6f}, best_metric_step={best_metric_step}')



if __name__ == '__main__':
    main()
