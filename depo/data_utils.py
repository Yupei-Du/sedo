import hashlib
import json
import os
import random
import re


# json utils
def read_json(path):
    with open(path, 'r') as fin:
        return json.load(fin)

def write_json(path, data):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as fout:
        json.dump(data, fout, indent=4, sort_keys=True)
    return path


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as fout:
        for row in rows:
            fout.write(json.dumps(row) + '\n')
    return path


def read_jsonl(path):
    with open(path, 'r') as fin:
        for line in fin:
            yield json.loads(line)


def sample_rows(rows, num_examples, seed):
    num_examples = min(int(num_examples), len(rows))
    if num_examples == 0:
        return []
    rng = random.Random(seed)
    indices = rng.sample(range(len(rows)), k=num_examples)
    return [rows[idx] for idx in indices]


def write_meta_json(meta, jsonl_path):
    '''Write a meta.json alongside a .jsonl file (same stem, .meta.json suffix).'''
    if jsonl_path.endswith('.jsonl'):
        meta_path = jsonl_path[:-6] + '.meta.json'
    else:
        meta_path = jsonl_path + '.meta.json'
    os.makedirs(os.path.dirname(meta_path) or '.', exist_ok=True)
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    return meta_path


# hash utils
def hash_string(s):
    return hashlib.sha256(s.encode('utf-8')).digest()


def seed_for_index(base_seed, split, index):
    return int.from_bytes(hash_string(f'{base_seed}|{split}|{index}'), 'little')


# dist utils
def get_dist_info():
    import torch

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    return int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
