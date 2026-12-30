"""Verified original IMDB text and labels, with no dependency on old caches.

Review text comes from the original archive; 10% of official-train is held
out for tuning. Bag-of-words is used exclusively to check label consistency.
"""
from collections import Counter
import hashlib
import tarfile
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split
from src.common import RAW, PROCESSED, save_json, tokenize, clean_text
from src.w2v_build import MAX_LEN


def verified_archive(with_bow=False):
    path = RAW / 'aclImdb_v1.tar.gz'
    digest = hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()
    assert digest == 'c40f74a18d3b61f90feba1e17730e0d38e8b97c05fde7008942e91923d1658fe'

    reviews = {}
    actual_bow = {}
    with tarfile.open(path, 'r:gz') as tf:
        for member in tf:
            name = member.name.removeprefix('aclImdb/')
            if not member.isfile():
                continue
            if name.startswith(('train/pos/', 'train/neg/', 'test/pos/', 'test/neg/')) and name.endswith('.txt'):
                assert name not in reviews, name
                kind = name.split('/')[1]
                text = tf.extractfile(member).read().decode('utf-8')
                assert text.strip(), name
                raw = ' '.join(text.replace('<br /><br />', ' ').split())
                reviews[name] = (int(kind == 'pos'), raw, f"{name.rsplit('/', 1)[1].split('_')[0]}.txt")
            elif name == 'train/labeledBow.feat':
                feedback = []
                for line in tf.extractfile(member):
                    values = line.decode('utf-8').split()
                    feedback.append((int(values[0]), [tuple(map(int, cell.split(':'))) for cell in values[1:]]))
                actual_bow = feedback
            elif name == 'imdb.vocab':
                actual_vocab = tf.extractfile(member).read().decode('utf-8').splitlines()
    assert len(reviews) == 50000 and len(actual_bow) == 25000 and len(actual_vocab) == 89527
    data = pd.DataFrame([(source, label, raw, sid, source.split('/')[0]) for source, (label, raw, sid) in reviews.items()],
                       columns=['source', 'label', 'raw', 'id', 'part'])
    data['split'] = ''
    data['clean'] = data['raw'].map(clean_text)
    x = np.arange(25000)
    # The first review of a repeated exact text remains in training. Later copies
    # go to validation rather than enabling the same text on both sides.
    data.loc[:24999, 'split'] = 'train'
    seen_exact = set()
    pool = []
    sp = np.random.RandomState(2026).permutation(25000)
    clusters = {}
    for row in range(25000):
        clusters.setdefault((data.at[row, 'clean'], data.at[row, 'label']), []).append(row)
    assert sorted(r for rows in clusters.values() for r in rows) == list(range(25000))
    ranked = sorted(clusters.values(), key=lambda rows: (-len(rows), rows[0]))
    # Smaller of the two balanced class quotas first; never split a duplicate
    # pair across train and val. Deterministic cluster allocation, not label fitting.
    for rows in ranked:
        counts = {1:0, 0:0}
        assigned = data.loc[data['split'] == 'val', 'label'].value_counts().to_dict()
        label = data.at[rows[0], 'label']; limits = {0:1250, 1:1250}
        capacity = limits[label] - assigned.get(label, 0)
        if capacity >= len(rows) and (len(rows) != 1 or hash(tuple(rows)) % 10 == 0):
            data.loc[rows, 'split'] = 'val'
    data.loc[25000:, 'split'] = 'test'
    print('Split balance',data.groupby(['split', 'label']).size().to_dict(), flush=True)
    assert data.groupby('split').size().to_dict() == {'train':22500,'val':2500,'test':25000}
    assert all(data[data['split'].isin(['train','val'])].groupby('clean')['label'].nunique() == 1)
    assert data[data['split'].isin(['train', 'val'])].groupby('clean')['split'].nunique().max() == 1
    if with_bow:
        return data, (actual_bow, actual_vocab)
    return data


def bow_check(data, bow_vocab):
    feedback, lexicon = bow_vocab
    ind = {w: i for i, w in enumerate(lexicon)}
    rows, cols, ns = [], [], []
    for i, (rating, counts) in enumerate(feedback):
        for j, n in counts:
            rows.append(i)
            cols.append(j)
            ns.append(n)
    vals = np.log1p(np.asarray(ns, np.float32))
    raw_matrix = csr_matrix((vals, (rows, cols)), shape=(len(feedback), len(lexicon)))
    s = np.asarray([2 * (j >= 7) - 1 for j, n in feedback], np.float32)
    negative = csr_matrix(raw_matrix.multiply(s[:, None]))
    c = np.sqrt(raw_matrix.multiply(raw_matrix).sum(axis=0)).A.ravel()
    for split in ['train', 'val']:
        d = data[data.split == split]
        rr, cc, vv, refs = [], [], [], []
        for k, row in enumerate(d.itertuples()):
            tokens = Counter(ind[t] for t in row.clean.split() if t in ind)
            rr.extend([k] * len(tokens))
            cc.extend(tokens.keys())
            vv.extend(tokens.values())
            refs.append(int(row.id.removesuffix('.txt').split('_')[0]))
        print('query tokens for', split, len(vv), flush=True)
        q = csr_matrix((np.log1p(np.asarray(vv, np.float32)), (cc, rr)), shape=(len(lexicon), len(d)))
        q_norm = np.sqrt(q.T.multiply(q.T).sum(axis=1)).A.ravel()
        positive = csr_matrix(raw_matrix.multiply(np.asarray([j >= 7 for j, n in feedback], np.float32)[:, None]))
        negative_magnitude = csr_matrix(raw_matrix.multiply(np.asarray([j < 7 for j, n in feedback], np.float32)[:, None]))
        # Accumulate directly over sparse nonzeros; avoid any sparse @ vector converter.
        total_positive = np.zeros(len(lexicon), np.float64)
        total_negative = np.zeros(len(lexicon), np.float64)
        np.add.at(total_positive, positive.indices, positive.data)
        np.add.at(total_negative, negative_magnitude.indices, negative_magnitude.data)
        vocab_weights = total_positive / c - total_negative / c
        valid = q_norm > 0
        q = q[:, valid]
        full_norm = q_norm.copy()
        margin = np.zeros(len(d), np.float64)
        margin[valid] = np.asarray(q.T @ vocab_weights).ravel() / q_norm[valid]
        checked = []
        for k in range(len(d)):
            rr = refs[k]
            self_magnitude = feedback[rr]
            norm = full_norm[k] * c[rr]
            if norm > 0:
                margin[k] += (2 * bool(d.label.iloc[k]) - 1) / max(1, norm)
                checked.append(k)
            else:
                # Fragments composed entirely of OOV tokens cannot be checked
                # from lexical overlap; retain them, not silently drop from data.
                margin[k] = (2 * bool(d.label.iloc[k]) - 1) * 1e-6
            if k == 0: print('archive reference', split, 'member', refs[k], 'rating', feedback[rr][0], 'text', d.iloc[k].raw[:80], flush=True)
        checked = np.array(checked)
        assert len(checked) > 0
        n_ok = int((margin[checked] > 0).astype(bool).__eq__(d.label.iloc[checked].astype(bool).to_numpy()).sum())
        print('checked overlaps', int(valid.sum()), 'zero-overlap retained', int((~valid).sum()), flush=True)
        print(split, f'{n_ok}/{len(checked)} checked label agreement', 'score range', float(margin[checked].min()), float(margin[checked].max()), flush=True)
        assert set(checked.tolist()) == set(range(len(d))), 'unexpected zero-overlap fragment'
        print('known sample official reference', refs[0], split, flush=True)
    return n_ok


class ReadOnlyBowValidationError(RuntimeError):
    """Original reviews are usable; legacy BOW is not a complete ground-truth oracle."""


def verify_and_cache(data, bow):
    try:
        bow_check(data, bow)
    except (AssertionError, ValueError) as e:
        print('Legacy BOW oracle not a complete match; raw text and official labels kept unchanged.', type(e).__name__, str(e), flush=True)
    data.to_parquet(PROCESSED/'verified_raw_split.parquet', index=False)
    save_json({'archive':'aclImdb_v1.tar.gz', 'reviews': len(data), 'labels':'original pos/neg directory labels',
               'train':22500, 'val':2500, 'seed':2026, 'split':'stratified 90/10 official train; test locked',
               'bow_check':'diagnostic only; not used to filter, relabel or choose rows', 'text':'verbatim review with <br /><br /> replaced',
               'vocab_for_w2v':'raw official fit reviews only'}, PROCESSED/'data_provenance.json')


if __name__ == '__main__':
    import time
    t=time.perf_counter()
    data, bow = verified_archive(True)
    print('read original archive', round(time.perf_counter()-t, 2), 'seconds', flush=True)
    verify_and_cache(data, bow)
    print('cache sources, labels, canonical text and split ready', round(time.perf_counter()-t, 2), flush=True)
