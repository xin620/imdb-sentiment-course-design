"""Acquire, audit, split, and load IMDB reviews."""
from __future__ import annotations
import hashlib
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from .common import RAW, PROCESSED, load_json, save_json, sha256, clean_text, paths, config


def acquire():
    paths()
    p = load_json(RAW / 'source.json') if (RAW / 'source.json').exists() else None
    url = (p or config())['source_url']
    archive = RAW / 'aclImdb_v1.tar.gz'
    if not archive.exists() or archive.stat().st_size != 84125825:
        with urllib.request.urlopen(url, timeout=90) as resp, archive.open('wb') as f:
            while chunk := resp.read(1024*1024):
                f.write(chunk)
    digest = sha256(archive)
    if (p is None) or digest != p['archive_sha256']:
        with tarfile.open(archive, 'r:gz') as tf:
            tf.extractall(RAW, filter='data')
        save_json({**config(), 'archive_sha256': digest}, RAW / 'source.json')
    return digest


def read_part(part):
    records = []
    for polarity, label in [('neg', 0), ('pos', 1)]:
        for folder in sorted((RAW / 'aclImdb' / part / polarity).glob('*.txt')):
            with folder.open(encoding='utf-8') as f:
                records.append({'split': part, 'label': label, 'raw': ' '.join(f.read().split()),
                                'id': folder.stem, 'source': f'{part}/{polarity}/{folder.name}'})
    assert len(records) == 25000, (part, len(records))
    return records


def normalized_hash(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def prepare():
    """Rebuild from the SHA-verified original archive, including canonical text.

    This is deliberately independent of every pre-existing derived cache.
    """
    from .rebuild_data import verified_archive, verify_and_cache
    digest = acquire()
    data, bow = verified_archive(with_bow=True)
    data['content_hash'] = data['clean'].map(normalized_hash)
    assert data.groupby('source').size().eq(1).all()
    verify_and_cache(data, bow)
    dfs = data
    # Quality checks use only labels/membership, never model outputs.
    counts = dfs.groupby(['split','label']).size().unstack(fill_value=0)
    hash_counts = dfs.groupby(['content_hash','split']).size().unstack(fill_value=0)
    file_counts = dfs.groupby(['source','split']).size().reset_index(name='count')
    crossing = dfs[dfs['content_hash'].duplicated(keep=False)].sort_values(['content_hash','split','source'])
    exact_hash_passing_split = dfs['content_hash'].groupby(dfs['split']).nunique()
    audit = {'initial_rows':len(dfs),'chosen_seed':2026,'counts':counts.to_dict(),
             'label_counts':dfs['label'].value_counts().to_dict(),'hash_unique_per_split':exact_hash_passing_split.to_dict(),
             'crossing_exact_clean_hash':int((dfs.groupby('content_hash')['split'].nunique()>1).sum()),
             'official_boundary':True,'unique_exact_reviews':int(dfs.groupby('raw').ngroups),
             'duplicate_review_sources':int(dfs.groupby('raw')['source'].nunique().gt(1).sum()),
             'in_split_exact_duplicates':int((hash_counts.max(axis=1)>1).sum())}
    paths()
    dfs.to_parquet(PROCESSED / 'imdb_split.parquet', index=False)
    file_counts.to_csv(PROCESSED / 'hash_by_source.csv', index=False)
    crossing.to_csv(PROCESSED / 'duplicate_content_audit.csv', index=False)
    save_json(audit, PROCESSED / 'audit.json')
    return audit


def load(split):
    assert split in ('train','val','test')
    table = pd.read_parquet(PROCESSED / 'imdb_split.parquet', columns=['split','label','raw','id','source','clean'])
    return table.loc[table['split'].eq(split)].drop(columns='split').reset_index(drop=True)


def load_seqs(name, limit=None):
    """Dense numpy token batches for training; the text loader remains available for TF-IDF."""
    v = np.load(PROCESSED / f'encoded_{name}.npz')
    offs, values = v['offsets'], v['values']
    size = len(offs)-1 if limit is None else min(len(offs)-1, limit)
    lengths = offs[1:size+1] - offs[:size]
    x = np.zeros((size, int(lengths.max())), dtype=np.int64)
    for i in range(size):
        x[i, :lengths[i]] = values[offs[i]:offs[i+1]]
    return x, lengths, v['labels'][:size]
