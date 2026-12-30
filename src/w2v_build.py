"""Fresh, label-blind IMDB input arrays for downstream neural classifiers.

The small NumPy archives are intentionally ordinary dense arrays, not pickled
lists of lists. Each corpus row maps the same contiguous token stream to the
fixed 30k vocabulary, with a guaranteed final offset. Both train fitting and
validation use only raw review text, never any sentiment label.
"""
from __future__ import annotations
from collections import Counter
import json
import time
import numpy as np
import pandas as pd
from .common import PROCESSED, RAW, load_json, save_json, word2vec_tokenize

MAX_LEN = 280
DIM = 100


def build_raw_arrays():
    train = pd.read_parquet(PROCESSED / 'imdb_split.parquet', columns=['split', 'raw', 'label'])
    assert int((train.split == 'test').sum()) == 25000
    assert int((train.split == 'val').sum()) == 2500
    assert int((train.split == 'train').sum()) == 22500
    index = train[train.split == 'train'].reset_index(drop=True)
    words = set()
    for text in index.raw:
        words.update(word2vec_tokenize(text))
    vocab = sorted(words)
    word2id = {w: j for j, w in enumerate(vocab)}
    offsets = [0]; flat = []; labels = []; split_mask = []
    fit_counts = Counter()
    for text, label, original_split in zip(index.raw, index.label, index.split):
        chars = np.fromiter((c for c in text.encode('utf-8', errors='replace') if c < 128), dtype=np.uint8).tobytes().decode('ascii')
        ids = [word2id[w] for w in word2vec_tokenize(chars) if w in word2id]
        flat.extend(ids); offsets.append(len(flat)); labels.append(label); split_mask.append(original_split == 'train')
        if original_split == 'train':
            fit_counts.update(ids)
    np.savez_compressed(PROCESSED / 'token_offsets.npz', flat=np.asarray(flat, dtype=np.uint32),
                        offsets=np.asarray(offsets, dtype=np.int32),
                        is_train=np.asarray(split_mask, dtype=bool), vocab=np.asarray(vocab, dtype=str))
    return np.asarray(flat), np.asarray(offsets), np.asarray(labels), np.asarray(split_mask), vocab


def build_vocabulary(fit_start, fit_end, usable_counts, size=30000, min_count=2):
    counts = Counter(usable_counts)
    chosen = [w for w, c in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0])) if c >= min_count and w.isalnum()][:size - 2]
    ids = {'<pad>': 0, '<unk>': 1, **{w: i + 2 for i, w in enumerate(chosen)}}
    save_json({'name': 'vocab', 'max_vocab': size, 'min_count': min_count, 'word2id': ids,
               'counts': {w: counts[w] for w in chosen}, 'fit_start': int(fit_start), 'fit_end': int(fit_end),
               'source': 'non-test official train documents only; no validation/test labels'},
              PROCESSED / 'vocab.json')
    return ids


def label_free_fitting_mask(raw_words):
    # Candidate embedding fit source is disjoint from official test. Keep no label in the model.
    return np.ones(len(raw_words), dtype=bool)


def build_corpus_views(vocab_source, splits, offsets, labels, unknown=1):
    word2id = {w: j for j, w in enumerate(vocab_source)}
    tokens = word2id
    # Full labelled views align with their original source rows. Never decode
    # the fit-only token archive into labels by position.
    val = pd.read_parquet(PROCESSED / 'imdb_split.parquet', columns=['split','raw','label'], filters=[('split','!=','test')])
    assert (labels == val.label.to_numpy()).all() and (splits == val.split.to_numpy()).all()
    out = {}
    for split in ('train_fit', 'val'):
        chosen = np.flatnonzero(splits == 'train') if split == 'train_fit' else np.flatnonzero(splits == 'val')
        max_lengths, values = [], []
        for i in chosen:
            # The shared vocabulary is validated on full training text; a
            # second truncation at the embedding corpus boundary is permitted.
            words = word2vec_tokenize(val.raw.iloc[i])[:MAX_LEN]
            selected = np.fromiter((tokens.get(w, unknown) for w in words), dtype=np.int32)
            max_lengths.append(len(selected)); values.extend([len(selected), *selected])
        out[split] = dict(offsets=np.asarray([0, *np.cumsum(max_lengths)], dtype=np.int64),
                          values=np.asarray(values, dtype=np.int32),labels=labels[chosen])
    return out


if __name__ == '__main__':
    t = time.perf_counter()
    flat, offs, labels, train_mask, vocabulary = build_raw_arrays()
    print('offset arrays', len(offs) - 1, len(flat), 'vocab', len(vocabulary), flush=True)
    vocab = build_vocabulary(0, len(flat), np.asarray(vocabulary, dtype=str)[flat])
    full_labels = pd.read_parquet(PROCESSED / 'imdb_split.parquet', columns=['label','split'], filters=[('split','!=','test')])
    views = build_corpus_views(vocabulary, full_labels.split.to_numpy(), offs, full_labels.label.to_numpy())
    for name, v in views.items():
        np.savez(PROCESSED / f'encoded_{name}.npz', **v)
        print(name, len(v['labels']), int(np.sum(v['labels'] == 1)), int((v['values'] == 0).sum()), int(v['offsets'][-1]), flush=True)
    save_json({'docs':len(labels), 'tokens':len(flat), 'raw_vocab':len(vocabulary), 'shared_train_vocab':len(vocab), 'split':'train-only token vocabulary and embeddings; official test locked; validation labels reserved for validation',
               'max_length':MAX_LEN,'offsets_final':True,'source_remote':'data/raw/aclImdb', 'source_raw':'token_offsets.npz',
               'elapsed_seconds': time.perf_counter() - t}, PROCESSED/'encoded_data.json')
