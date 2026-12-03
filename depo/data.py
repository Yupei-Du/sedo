import hashlib
import json
import math
import os
import random
from pathlib import Path

import numpy as np

from .data_utils import seed_for_index, write_json, write_jsonl, write_meta_json


PAD_TOKEN_ID = 0
BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2
EDGE_SEP_TOKEN_ID = 3
QA_SEP_TOKEN_ID = 4
UNK_TOKEN_ID = 5

TYPED_TOKEN_OFFSET = 16
LEXICAL_TOKEN_BASE = 128
SPECIAL_TOKEN_MAX_ID = 127
SAMPLE_KEY_FIELD = 'source_text'
QUERY_DEPTH_META_FIELD = 'meta_query_depth'
QUERY_INTERMEDIATE_TOKEN_IDS_FIELD = 'query_intermediate_token_ids'
DEFAULT_VAL_SEED = 666
DEFAULT_TEST_SEED = 777
TYPED_DEPO_DATA_VERSION = 'rand_edge_order_v1'

TASK_NAME_IMPLICIT = 'typed_depo_implicit'
TASK_NAME_EXPLICIT = 'typed_depo_explicit'
DECODE_MODE_AUTOREGRESSIVE = 'autoregressive'
DECODE_MODE_PARALLEL = 'parallel'
TRACE_FORMAT_LEGACY = 'legacy'
TRACE_FORMAT_THOUGHT_THEN_ANSWER = 'thought_then_answer'
TRACE_FORMAT_ICOT_SI = 'icot_si'
TRACE_FADE_SCHEDULE_COSINE = 'cosine'
PARALLEL_TARGET_UNIT_WHOLE_ENTITY = 'whole_entity'
PARALLEL_TARGET_UNIT_FIRST_TOKEN = 'first_token'
EXPLICIT_ASK_MAX_HOPS = 64
EXPLICIT_ASK_TOKEN_IDS = {
    depth: TYPED_TOKEN_OFFSET + depth - 1
    for depth in range(1, EXPLICIT_ASK_MAX_HOPS + 1)
}
ANSWER_MASK_TOKEN_ID = max(EXPLICIT_ASK_TOKEN_IDS.values()) + 1
COT_MASK_TOKEN_ID = ANSWER_MASK_TOKEN_ID + 1
THOUGHT_TOKEN_ID = COT_MASK_TOKEN_ID + 1
ANSWER_TOKEN_ID = THOUGHT_TOKEN_ID + 1

if ANSWER_TOKEN_ID > SPECIAL_TOKEN_MAX_ID:
    raise ValueError(
        f'typed_depo special token layout exceeds SPECIAL_TOKEN_MAX_ID={SPECIAL_TOKEN_MAX_ID}'
    )


def explicit_ask_depth_by_token_id(vocab_dict):
    ask_map = {}
    for token, token_id in vocab_dict.items():
        token = str(token)
        if token.startswith('<ask_') and token.endswith('>') and token[5:-1].isdigit():
            ask_map[int(token_id)] = int(token[5:-1])
    return ask_map


def infer_mini_vocab_size(vocab_dict):
    return sum(1 for token in vocab_dict if str(token).startswith('l-')) // 2


def _parse_cot_reduction(cot_reduction):
    value = str(cot_reduction).strip()
    parts = value.split('_')
    if len(parts) != 4 or parts[0] != 'subset':
        raise ValueError('cot_reduction must be "subset_<empty>_<full>_<partial>"')
    try:
        empty_pct, full_pct, partial_pct = [int(part) for part in parts[1:]]
    except ValueError:
        raise ValueError('cot_reduction ratios must be integers') from None
    if min(empty_pct, full_pct, partial_pct) < 0 or empty_pct + full_pct + partial_pct != 100:
        raise ValueError('cot_reduction ratios must be nonnegative and sum to 100')
    return empty_pct, full_pct, partial_pct


def _normalize_trace_fade_schedule(schedule):
    if schedule is None:
        return None
    if not isinstance(schedule, dict):
        raise ValueError('trace_fade_schedule must be a mapping')

    normalized = dict(schedule)
    normalized['type'] = str(
        normalized.get('type', TRACE_FADE_SCHEDULE_COSINE)
    ).strip()
    if normalized['type'] != TRACE_FADE_SCHEDULE_COSINE:
        raise ValueError('trace_fade_schedule.type must be "cosine"')
    try:
        normalized['start_step'] = int(normalized['start_step'])
        normalized['end_step'] = int(normalized['end_step'])
    except KeyError as exc:
        raise ValueError(
            'trace_fade_schedule requires start_step and end_step'
        ) from exc
    except (TypeError, ValueError):
        raise ValueError(
            'trace_fade_schedule start_step and end_step must be integers'
        ) from None
    if normalized['start_step'] < 0:
        raise ValueError('trace_fade_schedule.start_step must be >= 0')
    if normalized['end_step'] <= normalized['start_step']:
        raise ValueError(
            'trace_fade_schedule.end_step must be greater than start_step'
        )
    return normalized


def trace_fade_to_answer_probability(schedule, optimizer_step):
    schedule = _normalize_trace_fade_schedule(schedule)
    if schedule is None:
        return 0.0

    step = int(optimizer_step)
    start_step = int(schedule['start_step'])
    end_step = int(schedule['end_step'])
    if step <= start_step:
        return 0.0
    if step >= end_step:
        return 1.0
    progress = float(step - start_step) / float(end_step - start_step)
    return 0.5 - 0.5 * math.cos(math.pi * progress)


def sample_icot_removal_offset(rng, smoothing_lambda):
    smoothing_lambda = float(smoothing_lambda)
    if math.isinf(smoothing_lambda):
        return 0
    if smoothing_lambda <= 0.0:
        raise ValueError('removal_smoothing_lambda must be > 0')
    return int(-math.log1p(-rng.random()) / smoothing_lambda)


def sample_visible_intermediate_hops(
    hops,
    rng,
    cot_reduction,
    keep_prob=0.5,
    keep_prob_range=None,
    fade_to_answer_prob=0.0,
):
    hops = list(hops)
    empty_pct, full_pct, _ = _parse_cot_reduction(cot_reduction)
    if not hops:
        return []

    fade_to_answer_prob = float(fade_to_answer_prob)
    if not 0.0 <= fade_to_answer_prob <= 1.0:
        raise ValueError('fade_to_answer_prob must be between 0 and 1')
    if fade_to_answer_prob > 0.0 and (
        fade_to_answer_prob >= 1.0 or rng.random() < fade_to_answer_prob
    ):
        return []

    bucket_draw = rng.random()
    if bucket_draw < empty_pct / 100:
        return []
    if bucket_draw < (empty_pct + full_pct) / 100:
        return hops
    if keep_prob_range is not None:
        keep_prob = rng.uniform(*keep_prob_range)
    return [hop for hop in hops if rng.random() < float(keep_prob)]


def normalize_typed_depo_args(task_args: dict, *, task_name: str = TASK_NAME_IMPLICIT) -> dict:
    task_name = TASK_NAME_IMPLICIT if task_name is None else str(task_name)
    required = {
        'n',
        'train_max_hops',
        'eval_max_hops',
        'queries_per_example',
        'eval_instances_per_bucket',
        'mini_vocab',
        'min_tlen',
        'max_tlen',
    }
    missing = sorted(required - set(task_args))
    if missing:
        raise ValueError(f'task.args missing required keys for typed_depo: {", ".join(missing)}')

    task_args = dict(task_args)
    task_args['n'] = int(task_args['n'])
    task_args['train_max_hops'] = int(task_args['train_max_hops'])
    task_args['eval_max_hops'] = int(task_args['eval_max_hops'])
    task_args['queries_per_example'] = int(task_args['queries_per_example'])
    task_args['eval_instances_per_bucket'] = int(task_args['eval_instances_per_bucket'])
    task_args['mini_vocab'] = int(task_args['mini_vocab'])
    task_args['min_tlen'] = int(task_args['min_tlen'])
    task_args['max_tlen'] = int(task_args['max_tlen'])
    task_args['separator'] = bool(task_args.get('separator', False))
    if 'eval_hops' in task_args:
        task_args['eval_hops'] = [int(hop) for hop in task_args['eval_hops']]

    if task_args['min_tlen'] > task_args['max_tlen']:
        raise ValueError('task.args.min_tlen must be <= task.args.max_tlen')
    if task_args['train_max_hops'] <= 0:
        raise ValueError('task.args.train_max_hops must be > 0')
    if task_args['eval_max_hops'] <= 0:
        raise ValueError('task.args.eval_max_hops must be > 0')

    task_args['use_cot'] = bool(task_args.get('use_cot', False))
    task_args['decode_mode'] = str(
        task_args.get('decode_mode', DECODE_MODE_AUTOREGRESSIVE)
    ).strip()
    task_args['compute_cot_metrics'] = bool(task_args.get('compute_cot_metrics', False))
    if task_args['decode_mode'] == DECODE_MODE_PARALLEL:
        task_args['parallel_target_unit'] = str(
            task_args.get('parallel_target_unit', PARALLEL_TARGET_UNIT_WHOLE_ENTITY)
        ).strip()

    trace_format = str(task_args.get('trace_format', TRACE_FORMAT_LEGACY)).strip()
    if trace_format not in {
        TRACE_FORMAT_LEGACY,
        TRACE_FORMAT_THOUGHT_THEN_ANSWER,
        TRACE_FORMAT_ICOT_SI,
    }:
        raise ValueError(
            'task.args.trace_format must be "legacy", "thought_then_answer", or "icot_si"'
        )
    if trace_format in {TRACE_FORMAT_THOUGHT_THEN_ANSWER, TRACE_FORMAT_ICOT_SI}:
        if task_name != TASK_NAME_IMPLICIT:
            raise ValueError(
                f'task.args.trace_format="{trace_format}" only supports typed_depo_implicit'
            )
        if task_args['decode_mode'] != DECODE_MODE_AUTOREGRESSIVE:
            raise ValueError(
                f'task.args.trace_format="{trace_format}" requires decode_mode="autoregressive"'
            )
        if task_args['use_cot']:
            raise ValueError(
                f'task.args.use_cot must be false when trace_format="{trace_format}"'
            )
        if task_args['compute_cot_metrics']:
            raise ValueError(
                f'task.args.compute_cot_metrics must be false when trace_format="{trace_format}"'
            )

    if trace_format == TRACE_FORMAT_THOUGHT_THEN_ANSWER:
        if 'cot_reduction' not in task_args:
            raise ValueError(
                'task.args.cot_reduction is required when trace_format="thought_then_answer"'
            )
        task_args['trace_format'] = trace_format
        task_args['cot_reduction'] = str(task_args['cot_reduction']).strip()
        task_args['trace_keep_prob'] = float(task_args.get('trace_keep_prob', 0.5))
        if task_args.get('trace_keep_prob_range') is not None:
            keep_prob_range = list(task_args['trace_keep_prob_range'])
            if len(keep_prob_range) != 2:
                raise ValueError(
                    'task.args.trace_keep_prob_range must contain [min, max]'
                )
            task_args['trace_keep_prob_range'] = [
                float(keep_prob_range[0]),
                float(keep_prob_range[1]),
            ]
        try:
            _parse_cot_reduction(task_args['cot_reduction'])
        except ValueError as exc:
            raise ValueError(f'task.args.{exc}') from None
        if not 0.0 <= task_args['trace_keep_prob'] <= 1.0:
            raise ValueError('task.args.trace_keep_prob must be between 0 and 1')
        if task_args.get('trace_keep_prob_range') is not None:
            keep_prob_min, keep_prob_max = task_args['trace_keep_prob_range']
            if not 0.0 <= keep_prob_min <= keep_prob_max <= 1.0:
                raise ValueError(
                    'task.args.trace_keep_prob_range must satisfy '
                    '0 <= min <= max <= 1'
                )
        try:
            task_args['trace_fade_schedule'] = _normalize_trace_fade_schedule(
                task_args.get('trace_fade_schedule')
            )
        except ValueError as exc:
            raise ValueError(f'task.args.{exc}') from None
        if task_args['trace_fade_schedule'] is None:
            task_args.pop('trace_fade_schedule', None)
    elif trace_format == TRACE_FORMAT_ICOT_SI:
        task_args['trace_format'] = trace_format
        task_args.pop('steps_per_removed_token', None)
        task_args.pop('removal_smoothing_lambda', None)

    if task_name == TASK_NAME_IMPLICIT:
        return task_args

    if task_args['train_max_hops'] > EXPLICIT_ASK_MAX_HOPS:
        raise ValueError(
            'typed_depo_explicit requires task.args.train_max_hops '
            f'<= {EXPLICIT_ASK_MAX_HOPS}'
        )
    if task_args['eval_max_hops'] > EXPLICIT_ASK_MAX_HOPS:
        raise ValueError(
            'typed_depo_explicit requires task.args.eval_max_hops '
            f'<= {EXPLICIT_ASK_MAX_HOPS}'
        )
    return task_args


def build_vocab_dict(
    mini_vocab,
    vocab_path=None,
    *,
    task_name: str = TASK_NAME_IMPLICIT,
    decode_mode: str = DECODE_MODE_AUTOREGRESSIVE,
    trace_format: str = TRACE_FORMAT_LEGACY,
):
    task_name = TASK_NAME_IMPLICIT if task_name is None else str(task_name)
    decode_mode = str(decode_mode).strip()
    trace_format = str(trace_format).strip()
    lexical_hi = LEXICAL_TOKEN_BASE + (2 * int(mini_vocab)) - 1
    vocab_dict = {
        '<pad>': PAD_TOKEN_ID,
        '<bos>': BOS_TOKEN_ID,
        '<eos>': EOS_TOKEN_ID,
        '<edge_sep>': EDGE_SEP_TOKEN_ID,
        '<qa_sep>': QA_SEP_TOKEN_ID,
        '<unk>': UNK_TOKEN_ID,
    }

    if task_name == TASK_NAME_IMPLICIT:
        vocab_dict['<ask>'] = TYPED_TOKEN_OFFSET
    else:
        for depth, token_id in EXPLICIT_ASK_TOKEN_IDS.items():
            vocab_dict[f'<ask_{depth}>'] = token_id
    if decode_mode == DECODE_MODE_PARALLEL:
        vocab_dict['<answer_mask>'] = ANSWER_MASK_TOKEN_ID
        vocab_dict['<cot_mask>'] = COT_MASK_TOKEN_ID
    if trace_format == TRACE_FORMAT_THOUGHT_THEN_ANSWER:
        vocab_dict['<thought>'] = THOUGHT_TOKEN_ID
        vocab_dict['<answer>'] = ANSWER_TOKEN_ID
    elif trace_format == TRACE_FORMAT_ICOT_SI:
        vocab_dict['<answer>'] = ANSWER_TOKEN_ID

    vocab_info = {
        'task_name': task_name,
        'mini_vocab': int(mini_vocab),
        'vocab_dict': vocab_dict,
    }
    if task_name == TASK_NAME_EXPLICIT:
        vocab_info['ask_k_max_hops'] = EXPLICIT_ASK_MAX_HOPS

    for token_id in range(LEXICAL_TOKEN_BASE, lexical_hi + 1):
        vocab_dict[f'l-{token_id}'] = token_id
    if vocab_path is not None:
        write_json(vocab_path, vocab_info)
    return vocab_info


def generate_multi_token_words(
    rng: random.Random,
    n: int,
    mini_vocab: int = 3,
    min_tlen: int = 5,
    max_tlen: int = 7,
):
    def _sample(length):
        tokens = [rng.randint(1, mini_vocab) for _ in range(length)]
        tokens[-1] += mini_vocab
        return tuple(tokens)

    seen = set()
    words = []
    while len(words) < n:
        word = _sample(rng.randint(min_tlen, max_tlen))
        if word not in seen:
            words.append(list(word))
            seen.add(word)
    return words


def sample_graph_size(rng, N):
    assert N >= 3
    nums = list(range(3, N + 1))
    power, bias = 1, pow(N, 0.5)
    probs = [1.0 / (pow(i, power) + bias + 1e-12) for i in nums]
    total = sum(probs)
    weights = [p / total for p in probs]
    return rng.choices(nums, weights=weights)[0]


def _encode_word(word):
    return [LEXICAL_TOKEN_BASE + token - 1 for token in word]


def _parallel_target_tokens(word_token_ids, *, target_unit: str, max_tlen: int):
    if target_unit == PARALLEL_TARGET_UNIT_FIRST_TOKEN:
        return [int(word_token_ids[0])]
    target = [int(token_id) for token_id in word_token_ids]
    return target + [PAD_TOKEN_ID] * (int(max_tlen) - len(target))


def sample_depo_data(
    rng,
    *,
    n,
    query_depths,
    queries_per_example,
    separator=False,
    mini_vocab=3,
    min_tlen=5,
    max_tlen=7,
    task_name: str = TASK_NAME_IMPLICIT,
    use_cot: bool = False,
    decode_mode: str = DECODE_MODE_AUTOREGRESSIVE,
    parallel_target_unit: str = PARALLEL_TARGET_UNIT_WHOLE_ENTITY,
    trace_format: str = TRACE_FORMAT_LEGACY,
    cot_reduction: str | None = None,
    trace_keep_prob: float = 0.5,
    trace_keep_prob_range=None,
    trace_seed: int = 0,
    trace_fade_to_answer_prob: float = 0.0,
    scheduled_tokens_to_remove: int = 0,
    removal_smoothing_lambda: float = 4.0,
    eval_answer_only: bool = False,
    sedo_r: bool = False,
):
    task_name = TASK_NAME_IMPLICIT if task_name is None else str(task_name)
    use_cot = bool(use_cot)
    decode_mode = str(decode_mode).strip()
    trace_format = str(trace_format).strip()
    parallel_mode = decode_mode == DECODE_MODE_PARALLEL
    thought_then_answer = trace_format == TRACE_FORMAT_THOUGHT_THEN_ANSWER
    icot_si = trace_format == TRACE_FORMAT_ICOT_SI
    if parallel_mode:
        parallel_target_unit = str(parallel_target_unit).strip()
    if thought_then_answer:
        if task_name != TASK_NAME_IMPLICIT or parallel_mode or use_cot:
            raise ValueError(
                'thought_then_answer samples require implicit autoregressive DEPO with use_cot=false'
            )
        _parse_cot_reduction(cot_reduction)
        trace_keep_prob = float(trace_keep_prob)
        if not 0.0 <= trace_keep_prob <= 1.0:
            raise ValueError('trace_keep_prob must be between 0 and 1')
        if trace_keep_prob_range is not None:
            trace_keep_prob_range = [
                float(value) for value in trace_keep_prob_range
            ]
            if (
                len(trace_keep_prob_range) != 2
                or not 0.0
                <= trace_keep_prob_range[0]
                <= trace_keep_prob_range[1]
                <= 1.0
            ):
                raise ValueError(
                    'trace_keep_prob_range must satisfy 0 <= min <= max <= 1'
                )
    elif icot_si:
        if task_name != TASK_NAME_IMPLICIT or parallel_mode or use_cot:
            raise ValueError(
                'icot_si samples require implicit autoregressive DEPO with use_cot=false'
            )
        scheduled_tokens_to_remove = int(scheduled_tokens_to_remove)
        if scheduled_tokens_to_remove < 0:
            raise ValueError('scheduled_tokens_to_remove must be >= 0')
        removal_smoothing_lambda = float(removal_smoothing_lambda)
        if removal_smoothing_lambda <= 0.0:
            raise ValueError('removal_smoothing_lambda must be > 0')
    elif eval_answer_only:
        raise ValueError(
            'eval_answer_only requires trace_format="thought_then_answer" or "icot_si"'
        )
    queries_per_example = int(queries_per_example)
    query_depths = [int(depth) for depth in query_depths]
    if queries_per_example <= 0:
        raise ValueError('typed_depo sample generation requires queries_per_example > 0')
    if len(query_depths) != queries_per_example:
        raise ValueError('typed_depo sample generation requires len(query_depths) == queries_per_example')

    vals = generate_multi_token_words(
        rng, n, mini_vocab=mini_vocab, min_tlen=min_tlen, max_tlen=max_tlen
    )
    rng.shuffle(vals)
    order = rng.sample(range(n), n)

    masked_spans = []
    text = [BOS_TOKEN_ID]
    labels = [-100]
    meta_query_depth = [-1]
    query_intermediate_token_ids = []

    for i in range(n):
        if separator:
            text.append(EDGE_SEP_TOKEN_ID)
            labels.append(-100)
            meta_query_depth.append(-1)
        src = _encode_word(vals[order[i]])
        dst = _encode_word(vals[(order[i] + 1) % n])
        text.extend(src)
        labels.extend([-100] * len(src))
        meta_query_depth.extend([-1] * len(src))
        text.extend(dst)
        labels.extend([-100] * len(dst))
        meta_query_depth.extend([-1] * len(dst))

    num_queries = min(int(n), queries_per_example)
    sources = rng.sample(range(n), k=num_queries)
    query_depths = query_depths[:num_queries]
    for query_index, (src_idx, query_depth) in enumerate(zip(sources, query_depths)):
        if task_name == TASK_NAME_EXPLICIT and query_depth > EXPLICIT_ASK_MAX_HOPS:
            raise ValueError(
                f'typed_depo_explicit query depth {query_depth} exceeds EXPLICIT_ASK_MAX_HOPS={EXPLICIT_ASK_MAX_HOPS}'
            )

        src = _encode_word(vals[src_idx])
        dst = _encode_word(vals[(src_idx + query_depth) % n])
        all_intermediate_hops = [
            _encode_word(vals[(src_idx + hop) % n])
            for hop in range(1, int(query_depth))
        ]
        query_intermediate_token_ids.append(all_intermediate_hops)
        if task_name == TASK_NAME_IMPLICIT:
            ask_tokens = [TYPED_TOKEN_OFFSET] * query_depth
        else:
            ask_tokens = [EXPLICIT_ASK_TOKEN_IDS[query_depth]]

        text.extend(ask_tokens)
        labels.extend([-100] * len(ask_tokens))
        meta_query_depth.extend([-1] * len(ask_tokens))
        text.extend(src)
        labels.extend([-100] * len(src))
        meta_query_depth.extend([-1] * len(src))
        text.append(QA_SEP_TOKEN_ID)
        labels.append(-100)
        meta_query_depth.append(int(query_depth))
        if parallel_mode:
            answer_targets = _parallel_target_tokens(
                dst,
                target_unit=parallel_target_unit,
                max_tlen=max_tlen,
            )
            text.extend([ANSWER_MASK_TOKEN_ID] * len(answer_targets))
            labels.extend(answer_targets)
            meta_query_depth.extend([-1] * len(answer_targets))
            if use_cot:
                for hop_tokens in all_intermediate_hops:
                    cot_targets = _parallel_target_tokens(
                        hop_tokens,
                        target_unit=parallel_target_unit,
                        max_tlen=max_tlen,
                    )
                    text.extend([COT_MASK_TOKEN_ID] * len(cot_targets))
                    labels.extend(cot_targets)
                    meta_query_depth.extend([-1] * len(cot_targets))
        elif thought_then_answer:
            visible_hops = []
            if not eval_answer_only:
                query_trace_seed = seed_for_index(
                    int(trace_seed),
                    'typed_depo_trace',
                    query_index,
                )
                visible_hops = sample_visible_intermediate_hops(
                    all_intermediate_hops,
                    random.Random(query_trace_seed),
                    cot_reduction,
                    keep_prob=trace_keep_prob,
                    keep_prob_range=trace_keep_prob_range,
                    fade_to_answer_prob=trace_fade_to_answer_prob,
                )
            if sedo_r and not eval_answer_only and all_intermediate_hops:
                # Match the old mixture RNG, but distinguish direct-answer from
                # a partial view which happens to mask every intermediate node.
                trace_rng = random.Random(query_trace_seed)
                faded = trace_fade_to_answer_prob > 0 and (
                    trace_fade_to_answer_prob >= 1 or trace_rng.random() < trace_fade_to_answer_prob
                )
                empty_pct, full_pct, _ = _parse_cot_reduction(cot_reduction)
                draw = trace_rng.random() if not faded else 0.0
                if not faded and draw >= empty_pct / 100:
                    text.append(THOUGHT_TOKEN_ID)
                    labels.append(THOUGHT_TOKEN_ID)
                    meta_query_depth.append(-1)
                    for hop_tokens in all_intermediate_hops:
                        selected = draw >= (empty_pct + full_pct) / 100 and trace_rng.random() >= trace_keep_prob
                        start = len(text)
                        text.extend(hop_tokens)
                        labels.extend(hop_tokens)
                        meta_query_depth.extend([-1] * len(hop_tokens))
                        if selected:
                            masked_spans.append([start, len(text)])
            elif visible_hops:
                text.append(THOUGHT_TOKEN_ID)
                labels.append(THOUGHT_TOKEN_ID)
                meta_query_depth.append(-1)
                for hop_tokens in visible_hops:
                    text.extend(hop_tokens)
                    labels.extend(hop_tokens)
                    meta_query_depth.extend([-1] * len(hop_tokens))
            text.append(ANSWER_TOKEN_ID)
            # Direct evaluation omits only the trace, not supervision of <answer>.
            labels.append(ANSWER_TOKEN_ID)
            meta_query_depth.append(-1)
            text.extend(dst)
            labels.extend(dst)
            meta_query_depth.extend([-1] * len(dst))
        elif icot_si:
            trace_tokens = [
                token_id
                for hop_tokens in all_intermediate_hops
                for token_id in hop_tokens
            ]
            if eval_answer_only:
                trace_tokens = []
            else:
                query_trace_seed = seed_for_index(
                    int(trace_seed),
                    'typed_depo_icot_si_smoothing',
                    query_index,
                )
                offset = sample_icot_removal_offset(
                    random.Random(query_trace_seed),
                    removal_smoothing_lambda,
                )
                trace_tokens = trace_tokens[scheduled_tokens_to_remove + offset:]
            text.extend(trace_tokens)
            labels.extend(trace_tokens)
            meta_query_depth.extend([-1] * len(trace_tokens))
            text.append(ANSWER_TOKEN_ID)
            labels.append(ANSWER_TOKEN_ID)
            meta_query_depth.append(-1)
            text.extend(dst)
            labels.extend(dst)
            meta_query_depth.extend([-1] * len(dst))
        else:
            text.extend(dst)
            labels.extend(dst)
            meta_query_depth.extend([-1] * len(dst))
            if use_cot:
                for hop_tokens in all_intermediate_hops:
                    text.extend(hop_tokens)
                    labels.extend(hop_tokens)
                    meta_query_depth.extend([-1] * len(hop_tokens))

    row = {
        'input_ids': text,
        QUERY_DEPTH_META_FIELD: meta_query_depth,
        QUERY_INTERMEDIATE_TOKEN_IDS_FIELD: query_intermediate_token_ids,
        'source_text': ' '.join(str(x) for x in text),
        'n': n,
        'query_depths': query_depths,
        'masked_spans': masked_spans,
        'labels': labels,
    }
    return row


class ExampleMaker:
    def __init__(
        self,
        base_seed,
        split,
        *,
        n,
        train_max_hops,
        queries_per_example,
        separator=False,
        mini_vocab=3,
        min_tlen=5,
        max_tlen=7,
        task_name: str = TASK_NAME_IMPLICIT,
        use_cot: bool = False,
        decode_mode: str = DECODE_MODE_AUTOREGRESSIVE,
        parallel_target_unit: str = PARALLEL_TARGET_UNIT_WHOLE_ENTITY,
        trace_format: str = TRACE_FORMAT_LEGACY,
        cot_reduction: str | None = None,
        trace_keep_prob: float = 0.5,
        trace_keep_prob_range=None,
        trace_fade_schedule=None,
        steps_per_removed_token: int | None = None,
        removal_smoothing_lambda: float = 4.0,
        blocks_per_optimizer_step: int | None = None,
        **_,
    ):
        self.base_seed = base_seed
        self.split = split
        self.n = n
        self.train_max_hops = int(train_max_hops)
        self.queries_per_example = int(queries_per_example)
        self.separator = separator
        self.mini_vocab = mini_vocab
        self.min_tlen = min_tlen
        self.max_tlen = max_tlen
        self.task_name = TASK_NAME_IMPLICIT if task_name is None else str(task_name)
        self.use_cot = bool(use_cot)
        self.decode_mode = str(decode_mode).strip()
        self.parallel_target_unit = str(parallel_target_unit).strip()
        self.trace_format = str(trace_format).strip()
        self.cot_reduction = cot_reduction
        self.trace_keep_prob = float(trace_keep_prob)
        self.trace_keep_prob_range = trace_keep_prob_range
        self.trace_fade_schedule = _normalize_trace_fade_schedule(
            trace_fade_schedule
        )
        self.steps_per_removed_token = (
            None
            if steps_per_removed_token is None
            else int(steps_per_removed_token)
        )
        self.removal_smoothing_lambda = float(removal_smoothing_lambda)
        self.blocks_per_optimizer_step = (
            None
            if blocks_per_optimizer_step is None
            else int(blocks_per_optimizer_step)
        )
        if (
            (
                self.trace_fade_schedule is not None
                or self.trace_format == TRACE_FORMAT_ICOT_SI
            )
            and (
                self.blocks_per_optimizer_step is None
                or self.blocks_per_optimizer_step <= 0
            )
        ):
            raise ValueError(
                'scheduled trace reduction requires blocks_per_optimizer_step > 0'
            )
        if self.trace_format == TRACE_FORMAT_ICOT_SI:
            if self.steps_per_removed_token is None or self.steps_per_removed_token <= 0:
                raise ValueError('icot_si requires steps_per_removed_token > 0')
            if self.removal_smoothing_lambda <= 0.0:
                raise ValueError('removal_smoothing_lambda must be > 0')

    def _make(self, index, *, optimizer_step=0):
        rng = random.Random(seed_for_index(self.base_seed, self.split, index))
        return sample_depo_data(
            rng=rng,
            n=sample_graph_size(rng, self.n),
            query_depths=[rng.randint(1, self.train_max_hops) for _ in range(self.queries_per_example)],
            queries_per_example=self.queries_per_example,
            separator=self.separator,
            mini_vocab=self.mini_vocab,
            min_tlen=self.min_tlen,
            max_tlen=self.max_tlen,
            task_name=self.task_name,
            use_cot=self.use_cot,
            decode_mode=self.decode_mode,
            parallel_target_unit=self.parallel_target_unit,
            trace_format=self.trace_format,
            cot_reduction=self.cot_reduction,
            trace_keep_prob=self.trace_keep_prob,
            trace_keep_prob_range=self.trace_keep_prob_range,
            trace_seed=seed_for_index(self.base_seed, f'{self.split}|typed_depo_trace', index),
            trace_fade_to_answer_prob=trace_fade_to_answer_probability(
                self.trace_fade_schedule,
                optimizer_step,
            ),
            scheduled_tokens_to_remove=(
                int(optimizer_step) // int(self.steps_per_removed_token)
                if self.trace_format == TRACE_FORMAT_ICOT_SI
                else 0
            ),
            removal_smoothing_lambda=self.removal_smoothing_lambda,
            sedo_r=getattr(self, "sedo_r", False),
        )

    def __call__(self, index):
        return self._make(index)

    def make_for_block(self, index, block_ordinal):
        if (
            self.trace_fade_schedule is None
            and self.trace_format != TRACE_FORMAT_ICOT_SI
        ):
            return self._make(index)
        optimizer_step = int(block_ordinal) // int(self.blocks_per_optimizer_step)
        return self._make(index, optimizer_step=optimizer_step)

    def make_for_optimizer_step(self, index, optimizer_step):
        return self._make(index, optimizer_step=optimizer_step)


def make_typed_depo_example_fn(base_seed, split, *, task_name: str = TASK_NAME_IMPLICIT, **task_args):
    return ExampleMaker(base_seed=base_seed, split=split, task_name=task_name, **task_args)


def strip_trailing_pad_tokens(input_ids):
    ids = [int(x) for x in input_ids]
    while ids and ids[-1] == PAD_TOKEN_ID:
        ids.pop()
    return ids


def read_lexical_word(ids, start, mini_vocab):
    word = []
    positions = []
    i = start
    while i < len(ids):
        token = ids[i]
        if token < LEXICAL_TOKEN_BASE:
            break
        word.append(token)
        positions.append(i)
        i += 1
        if token - LEXICAL_TOKEN_BASE + 1 > mini_vocab:
            break
    if not word:
        raise ValueError(f'expected lexical token at position {start}')
    return tuple(word), tuple(positions), i


def read_queries_from_sample(
    input_ids,
    *,
    vocab_dict: dict,
    task_name: str = TASK_NAME_IMPLICIT,
    decode_mode: str = DECODE_MODE_AUTOREGRESSIVE,
    trace_format: str = TRACE_FORMAT_LEGACY,
):
    task_name = TASK_NAME_IMPLICIT if task_name is None else str(task_name)
    decode_mode = str(decode_mode).strip()
    trace_format = str(trace_format).strip()
    if decode_mode == DECODE_MODE_PARALLEL:
        raise NotImplementedError('read_queries_from_sample does not support parallel mask slot rows')
    mini_vocab = infer_mini_vocab_size(vocab_dict)
    ids = strip_trailing_pad_tokens(input_ids)

    if task_name == TASK_NAME_IMPLICIT:
        ask_token_id = int(vocab_dict['<ask>'])
    else:
        ask_map = explicit_ask_depth_by_token_id(vocab_dict)

    edge_lookup = {}
    i = 1 if ids and ids[0] == BOS_TOKEN_ID else 0
    while i < len(ids):
        if (task_name == TASK_NAME_IMPLICIT and ids[i] == ask_token_id) or (
            task_name == TASK_NAME_EXPLICIT and ids[i] in ask_map
        ):
            break
        if ids[i] == EDGE_SEP_TOKEN_ID:
            i += 1
            continue
        src_tokens, _src_positions, i = read_lexical_word(ids, i, mini_vocab)
        dst_tokens, _dst_positions, i = read_lexical_word(ids, i, mini_vocab)
        edge_lookup[src_tokens] = dst_tokens

    if len(edge_lookup) < 2:
        raise ValueError('typed_depo sample is missing graph edges')

    if i >= len(ids):
        raise ValueError('typed_depo sample is missing query section')

    query_index = 0
    while i < len(ids):
        if task_name == TASK_NAME_IMPLICIT:
            if ids[i] != ask_token_id:
                raise ValueError(f'expected ask token at position {i}')
            depth = 0
            while i < len(ids) and ids[i] == ask_token_id:
                depth += 1
                i += 1
        else:
            if ids[i] not in ask_map:
                raise ValueError(f'expected ask_k token at position {i}')
            depth = ask_map[ids[i]]
            i += 1

        query_src, _src_positions, i = read_lexical_word(ids, i, mini_vocab)
        if i >= len(ids) or ids[i] != QA_SEP_TOKEN_ID:
            raise ValueError(f'expected qa_sep at position {i}')
        qa_sep_position = i
        i += 1
        cot_tokens = []
        cot_positions = []
        if trace_format == TRACE_FORMAT_THOUGHT_THEN_ANSWER:
            if i < len(ids) and ids[i] == THOUGHT_TOKEN_ID:
                i += 1
                while i < len(ids) and ids[i] != ANSWER_TOKEN_ID:
                    hop_tokens, hop_positions, i = read_lexical_word(ids, i, mini_vocab)
                    cot_tokens.append(hop_tokens)
                    cot_positions.append(hop_positions)
            if i >= len(ids) or ids[i] != ANSWER_TOKEN_ID:
                raise ValueError(f'expected answer token at position {i}')
            i += 1
            answer_tokens, answer_positions, i = read_lexical_word(ids, i, mini_vocab)
        elif trace_format == TRACE_FORMAT_ICOT_SI:
            while i < len(ids) and ids[i] != ANSWER_TOKEN_ID:
                hop_tokens, hop_positions, i = read_lexical_word(ids, i, mini_vocab)
                cot_tokens.append(hop_tokens)
                cot_positions.append(hop_positions)
            if i >= len(ids) or ids[i] != ANSWER_TOKEN_ID:
                raise ValueError(f'expected answer token at position {i}')
            i += 1
            answer_tokens, answer_positions, i = read_lexical_word(ids, i, mini_vocab)
        else:
            answer_tokens, answer_positions, i = read_lexical_word(ids, i, mini_vocab)
            for _hop in range(1, int(depth)):
                if i >= len(ids):
                    break
                if task_name == TASK_NAME_IMPLICIT and ids[i] == ask_token_id:
                    break
                if task_name == TASK_NAME_EXPLICIT and ids[i] in ask_map:
                    break
                hop_tokens, hop_positions, i = read_lexical_word(ids, i, mini_vocab)
                cot_tokens.append(hop_tokens)
                cot_positions.append(hop_positions)
        yield {
            'query_index': query_index,
            'depth': int(depth),
            'query_src': query_src,
            'words_in_order': tuple(edge_lookup.values()),
            'word_to_index': edge_lookup,
            'qa_sep_position': qa_sep_position,
            'answer_tokens': answer_tokens,
            'answer_positions': answer_positions,
            'cot_tokens': tuple(cot_tokens),
            'cot_positions': tuple(cot_positions),
        }
        query_index += 1


def follow_query_hop(word_to_index, words_in_order, query_src, hop: int):
    del words_in_order
    current = query_src
    for _ in range(int(hop)):
        current = word_to_index.get(current)
        if current is None:
            raise ValueError(f'missing source node {query_src!r}')
    return current


def compute_typed_depo_metrics(
    *,
    predictions,
    labels,
    input_ids,
    vocab_dict,
    task_name: str = TASK_NAME_IMPLICIT,
    task_args: dict | None = None,
):
    task_name = TASK_NAME_IMPLICIT if task_name is None else str(task_name)
    task_args = {} if task_args is None else task_args
    use_cot = bool(task_args.get('use_cot', False))
    decode_mode = str(task_args.get('decode_mode', DECODE_MODE_AUTOREGRESSIVE)).strip()
    if decode_mode == DECODE_MODE_PARALLEL:
        return _compute_parallel_mask_metrics(
            predictions=predictions,
            labels=labels,
            input_ids=input_ids,
            vocab_dict=vocab_dict,
            task_name=task_name,
            task_args=task_args,
        )
    trace_format = str(task_args.get('trace_format', TRACE_FORMAT_LEGACY)).strip()
    if trace_format in {TRACE_FORMAT_THOUGHT_THEN_ANSWER, TRACE_FORMAT_ICOT_SI}:
        return _compute_thought_then_answer_metrics(
            predictions=predictions,
            input_ids=input_ids,
            vocab_dict=vocab_dict,
            task_name=task_name,
            trace_format=trace_format,
        )
    mini_vocab = infer_mini_vocab_size(vocab_dict)
    ask_map = explicit_ask_depth_by_token_id(vocab_dict) if task_name == TASK_NAME_EXPLICIT else None
    ask_token_id = int(vocab_dict['<ask>']) if task_name == TASK_NAME_IMPLICIT else None
    accuracies = []
    by_k = {}
    compute_cot_metrics = bool(task_args.get('compute_cot_metrics', False)) and use_cot
    cot_accuracies = []
    cot_by_k = {}

    for sample_preds, row_ids in zip(predictions, input_ids):
        trimmed_row = strip_trailing_pad_tokens(row_ids)
        shifted = np.asarray(sample_preds[: max(0, len(trimmed_row) - 1)])
        i = 1 if trimmed_row and trimmed_row[0] == BOS_TOKEN_ID else 0
        while i < len(trimmed_row):
            if task_name == TASK_NAME_IMPLICIT and trimmed_row[i] == ask_token_id:
                break
            if task_name == TASK_NAME_EXPLICIT and trimmed_row[i] in ask_map:
                break
            if trimmed_row[i] == EDGE_SEP_TOKEN_ID:
                i += 1
                continue
            _, _, i = read_lexical_word(trimmed_row, i, mini_vocab)
            _, _, i = read_lexical_word(trimmed_row, i, mini_vocab)
        if task_name == TASK_NAME_IMPLICIT:
            depth = 0
            while i < len(trimmed_row) and trimmed_row[i] == ask_token_id:
                depth += 1
                i += 1
        else:
            depth = int(ask_map[trimmed_row[i]])
            i += 1
        _, _, i = read_lexical_word(trimmed_row, i, mini_vocab)
        _, answer_positions, i = read_lexical_word(trimmed_row, i + 1, mini_vocab)
        cot_positions = []
        if use_cot:
            for _hop in range(1, int(depth)):
                _, hop_positions, i = read_lexical_word(trimmed_row, i, mini_vocab)
                cot_positions.extend(hop_positions)
        correct = bool(answer_positions) and all(
            int(shifted[pos - 1]) == trimmed_row[pos]
            for pos in answer_positions
            if pos > 0
        )
        accuracies.append(float(correct))
        by_k.setdefault(int(depth), []).append(float(correct))
        if compute_cot_metrics and cot_positions:
            cot_correct = all(
                int(shifted[pos - 1]) == trimmed_row[pos]
                for pos in cot_positions
                if pos > 0
            )
            cot_accuracies.append(float(cot_correct))
            cot_by_k.setdefault(int(depth), []).append(float(cot_correct))

    metrics = {'accuracy': float(np.mean(accuracies)) if accuracies else 0.0}
    for depth in sorted(by_k):
        metrics[f'acc_k{depth}'] = float(np.mean(by_k[depth]))
    if compute_cot_metrics and cot_accuracies:
        metrics['cot_accuracy'] = float(np.mean(cot_accuracies))
    if compute_cot_metrics:
        for depth in sorted(cot_by_k):
            metrics[f'cot_acc_k{depth}'] = float(np.mean(cot_by_k[depth]))
    return metrics


def _compute_thought_then_answer_metrics(
    *,
    predictions,
    input_ids,
    vocab_dict,
    task_name,
    trace_format,
):
    accuracies = []
    by_k = {}
    for sample_preds, row_ids in zip(predictions, input_ids):
        trimmed_row = strip_trailing_pad_tokens(row_ids)
        shifted = np.asarray(sample_preds[: max(0, len(trimmed_row) - 1)])
        queries = read_queries_from_sample(
            trimmed_row,
            vocab_dict=vocab_dict,
            task_name=task_name,
            trace_format=trace_format,
        )
        for query in queries:
            answer_positions = query['answer_positions']
            correct = bool(answer_positions) and all(
                int(shifted[pos - 1]) == trimmed_row[pos]
                for pos in answer_positions
                if pos > 0
            )
            accuracies.append(float(correct))
            by_k.setdefault(int(query['depth']), []).append(float(correct))

    metrics = {'accuracy': float(np.mean(accuracies)) if accuracies else 0.0}
    for depth in sorted(by_k):
        metrics[f'acc_k{depth}'] = float(np.mean(by_k[depth]))
    return metrics


def _compute_parallel_mask_metrics(*, predictions, labels, input_ids, vocab_dict, task_name: str, task_args: dict | None):
    mini_vocab = infer_mini_vocab_size(vocab_dict)
    parallel_target_unit = str(
        task_args.get('parallel_target_unit', PARALLEL_TARGET_UNIT_WHOLE_ENTITY)
    ).strip()
    slot_width = int(task_args['max_tlen']) if parallel_target_unit == PARALLEL_TARGET_UNIT_WHOLE_ENTITY else 1
    use_cot = bool(task_args.get('use_cot', False))
    compute_cot_metrics = bool(task_args.get('compute_cot_metrics', False)) and use_cot
    ask_token_id = int(vocab_dict['<ask>']) if task_name == TASK_NAME_IMPLICIT else None
    ask_map = explicit_ask_depth_by_token_id(vocab_dict) if task_name == TASK_NAME_EXPLICIT else None

    answer_accuracies = []
    answer_by_k = {}
    cot_accuracies = []
    cot_by_k = {}

    for sample_preds, sample_labels, row_ids in zip(predictions, labels, input_ids):
        trimmed_row = strip_trailing_pad_tokens(row_ids)
        row_labels = np.asarray(sample_labels[:len(trimmed_row)])
        shifted = np.asarray(sample_preds[: max(0, len(trimmed_row) - 1)])

        i = 1 if trimmed_row and trimmed_row[0] == BOS_TOKEN_ID else 0
        while i < len(trimmed_row):
            if task_name == TASK_NAME_IMPLICIT and trimmed_row[i] == ask_token_id:
                break
            if task_name == TASK_NAME_EXPLICIT and trimmed_row[i] in ask_map:
                break
            if trimmed_row[i] == EDGE_SEP_TOKEN_ID:
                i += 1
                continue
            _, _, i = read_lexical_word(trimmed_row, i, mini_vocab)
            _, _, i = read_lexical_word(trimmed_row, i, mini_vocab)

        while i < len(trimmed_row):
            if task_name == TASK_NAME_IMPLICIT:
                depth = 0
                while i < len(trimmed_row) and trimmed_row[i] == ask_token_id:
                    depth += 1
                    i += 1
            else:
                depth = int(ask_map[trimmed_row[i]])
                i += 1
            _, _, i = read_lexical_word(trimmed_row, i, mini_vocab)
            i += 1

            answer_positions = tuple(range(i, i + slot_width))
            i += slot_width

            cot_positions = []
            if use_cot:
                for _ in range(1, int(depth)):
                    hop_positions = tuple(range(i, i + slot_width))
                    cot_positions.extend(hop_positions)
                    i += slot_width

            answer_correct = bool(answer_positions) and all(
                int(shifted[pos - 1]) == int(row_labels[pos])
                for pos in answer_positions
                if pos > 0 and int(row_labels[pos]) != -100
            )
            answer_accuracies.append(float(answer_correct))
            answer_by_k.setdefault(int(depth), []).append(float(answer_correct))

            if compute_cot_metrics and cot_positions:
                cot_correct = all(
                    int(shifted[pos - 1]) == int(row_labels[pos])
                    for pos in cot_positions
                    if pos > 0 and int(row_labels[pos]) != -100
                )
                cot_accuracies.append(float(cot_correct))
                cot_by_k.setdefault(int(depth), []).append(float(cot_correct))

    metrics = {'accuracy': float(np.mean(answer_accuracies)) if answer_accuracies else 0.0}
    for depth in sorted(answer_by_k):
        metrics[f'acc_k{depth}'] = float(np.mean(answer_by_k[depth]))
    if compute_cot_metrics and cot_accuracies:
        metrics['cot_accuracy'] = float(np.mean(cot_accuracies))
    if compute_cot_metrics:
        for depth in sorted(cot_by_k):
            metrics[f'cot_acc_k{depth}'] = float(np.mean(cot_by_k[depth]))
    return metrics


def make_typed_depo_metrics_fn(*, vocab_dict, task_name: str = TASK_NAME_IMPLICIT, task_args: dict | None = None):
    def _compute_metrics(*, predictions, labels, input_ids, **_):
        return compute_typed_depo_metrics(
            predictions=predictions,
            labels=labels,
            input_ids=input_ids,
            vocab_dict=vocab_dict,
            task_name=task_name,
            task_args=task_args,
        )

    return _compute_metrics


def resolve_eval_dataset_dir(
    cache_root,
    task_args: dict,
    *,
    task_name: str = TASK_NAME_IMPLICIT,
) -> Path:
    task_name = TASK_NAME_IMPLICIT if task_name is None else str(task_name)
    eval_hops = task_args.get('eval_hops')
    use_cot = bool(task_args.get('use_cot', False))
    decode_mode = str(task_args.get('decode_mode', DECODE_MODE_AUTOREGRESSIVE)).strip()
    trace_format = str(task_args.get('trace_format', TRACE_FORMAT_LEGACY)).strip()
    if trace_format == TRACE_FORMAT_THOUGHT_THEN_ANSWER:
        format_slug = '_da_thought_then_answer_markersup'
    elif trace_format == TRACE_FORMAT_ICOT_SI:
        format_slug = '_da_icot_si_markersup'
    else:
        format_slug = f'_d{"p" if decode_mode == DECODE_MODE_PARALLEL else "a"}_c{int(use_cot)}'
        if decode_mode == DECODE_MODE_PARALLEL:
            target_unit = str(
                task_args.get('parallel_target_unit', PARALLEL_TARGET_UNIT_WHOLE_ENTITY)
            ).strip()
            format_slug += f'_u{"ft" if target_unit == PARALLEL_TARGET_UNIT_FIRST_TOKEN else "we"}'
    if eval_hops is None:
        hop_slug = f'e{int(task_args["eval_max_hops"])}'
    else:
        hops = [int(hop) for hop in eval_hops]
        if len(hops) <= 8:
            hop_slug = 'eh-' + '_'.join(str(hop) for hop in hops)
        else:
            hop_text = ','.join(str(hop) for hop in hops)
            hop_hash = hashlib.sha1(hop_text.encode()).hexdigest()[:10]
            hop_slug = f'eh{len(hops)}_{hops[0]}-{hops[-1]}_{hop_hash}'
    dirname = (
        f'{task_name}_{hop_slug}'
        f'_n{task_args["n"]}'
        f'_evaln{task_args["eval_instances_per_bucket"]}'
        f'_v{task_args["mini_vocab"]}_t{task_args["min_tlen"]}-{task_args["max_tlen"]}'
        f'_sep{int(task_args.get("separator", False))}'
        f'{format_slug}'
        f'_{TYPED_DEPO_DATA_VERSION}'
    )
    return Path(cache_root) / dirname


def _generate_eval_rows(task_args, *, seed, task_name):
    rng = random.Random(seed)
    depths = range(1, int(task_args['eval_max_hops']) + 1)
    if task_args.get('eval_hops') is not None:
        depths = task_args['eval_hops']
    for depth in depths:
        for _ in range(task_args['eval_instances_per_bucket']):
            yield sample_depo_data(
                rng=rng,
                n=task_args['n'],
                query_depths=[int(depth)],
                queries_per_example=1,
                separator=task_args.get('separator', False),
                mini_vocab=task_args['mini_vocab'],
                min_tlen=task_args['min_tlen'],
                max_tlen=task_args['max_tlen'],
                task_name=task_name,
                use_cot=task_args.get('use_cot', False),
                decode_mode=task_args.get('decode_mode', DECODE_MODE_AUTOREGRESSIVE),
                parallel_target_unit=task_args.get('parallel_target_unit', PARALLEL_TARGET_UNIT_WHOLE_ENTITY),
                trace_format=task_args.get('trace_format', TRACE_FORMAT_LEGACY),
                cot_reduction=task_args.get('cot_reduction'),
                trace_keep_prob=task_args.get('trace_keep_prob', 0.5),
                trace_keep_prob_range=task_args.get('trace_keep_prob_range'),
                eval_answer_only=(
                    task_args.get('trace_format', TRACE_FORMAT_LEGACY)
                    in {TRACE_FORMAT_THOUGHT_THEN_ANSWER, TRACE_FORMAT_ICOT_SI}
                ),
            )


def ensure_eval_dataset(cache_root, task_args: dict, *, task_name: str = TASK_NAME_IMPLICIT) -> Path:
    task_name = TASK_NAME_IMPLICIT if task_name is None else str(task_name)
    dataset_root = resolve_eval_dataset_dir(cache_root, task_args, task_name=task_name)
    os.makedirs(dataset_root, exist_ok=True)
    eval_task_args = dict(task_args)
    if eval_task_args.get('trace_format') == TRACE_FORMAT_THOUGHT_THEN_ANSWER:
        eval_task_args['cot_reduction'] = 'subset_100_0_0'
        eval_task_args['trace_keep_prob'] = 0.5
        eval_task_args.pop('trace_keep_prob_range', None)
        eval_task_args.pop('trace_fade_schedule', None)
    elif eval_task_args.get('trace_format') == TRACE_FORMAT_ICOT_SI:
        eval_task_args.pop('steps_per_removed_token', None)
        eval_task_args.pop('removal_smoothing_lambda', None)

    val_path = dataset_root / 'val.jsonl'
    test_path = dataset_root / 'test.jsonl'
    vocab_path = dataset_root / 'vocab_dict.json'
    spec_path = dataset_root / 'spec.json'
    if val_path.is_file() and test_path.is_file() and vocab_path.is_file() and spec_path.is_file():
        return dataset_root

    write_jsonl(str(val_path), _generate_eval_rows(eval_task_args, seed=DEFAULT_VAL_SEED, task_name=task_name))
    write_jsonl(str(test_path), _generate_eval_rows(eval_task_args, seed=DEFAULT_TEST_SEED, task_name=task_name))
    write_meta_json(
        {'dataset': task_name, 'split': 'val', 'seed': DEFAULT_VAL_SEED, 'task_args': eval_task_args},
        str(val_path),
    )
    write_meta_json(
        {'dataset': task_name, 'split': 'test', 'seed': DEFAULT_TEST_SEED, 'task_args': eval_task_args},
        str(test_path),
    )
    build_vocab_dict(
        mini_vocab=eval_task_args['mini_vocab'],
        vocab_path=str(vocab_path),
        task_name=task_name,
        decode_mode=eval_task_args.get('decode_mode', DECODE_MODE_AUTOREGRESSIVE),
        trace_format=eval_task_args.get('trace_format', TRACE_FORMAT_LEGACY),
    )
    spec_path.write_text(
        json.dumps(
            {'dataset': task_name, 'n': eval_task_args['n'], 'task_args': eval_task_args},
            indent=2,
            sort_keys=True,
        )
    )
    return dataset_root
