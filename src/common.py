"""Paths, configuration and evidence helpers shared by scripts and notebook."""
from __future__ import annotations
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs' / 'protocol.json'
RAW = ROOT / 'data' / 'raw'
PROCESSED = ROOT / 'data' / 'processed'
MODELS = ROOT / 'results' / 'models'
METRICS = ROOT / 'results' / 'metrics'
LOGS = ROOT / 'results' / 'logs'
FIGURES = ROOT / 'results' / 'figures'
TABLES = ROOT / 'results' / 'tables'
REPORTS = ROOT / 'reports'

def paths():
    for p in [RAW, PROCESSED, MODELS, METRICS, LOGS, FIGURES, TABLES, REPORTS]:
        p.mkdir(parents=True, exist_ok=True)

def load_json(path):
    with Path(path).open(encoding='utf-8') as f:
        return json.load(f)

def save_json(data, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix(p.suffix + '.tmp')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False, default=lambda a: a.tolist() if isinstance(a,np.ndarray) else a.item())
    os.replace(temp, p)

def append_jsonl(data, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    record = dict(data, wall_time=time.strftime('%Y-%m-%d %H:%M:%S'))
    with Path(path).open('a', encoding='utf-8-sig') as f:
        f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')

def read_jsonl(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f if line.strip()]

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    import torch
    torch.manual_seed(seed)
    # Fixed inference and seed reset per run. Determinism is not promised across hardware.
    torch.use_deterministic_algorithms(True, warn_only=True)

def config():
    return load_json(CONFIG)

def clean_text(text):
    text = text.replace("\\'", "'")
    text = re.sub(r'<[^>]+>', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def tokenize(text):
    # Minimal English tokenization; emotional shortcuts are normalized to lexical units.
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())

def word2vec_tokenize(text):
    text = text.lower()
    text = re.sub(r"n't\b", ' not', text)
    text = re.sub(r"'(s|re|ve|ll|d|m)\b", r' \1', text)
    return re.findall(r"[a-z0-9]+", text)

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()
