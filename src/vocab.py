"""Train-only vocabulary, padded sequence batching, and initialized embeddings."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import json
import numpy as np
import torch
from .common import load_json, save_json, tokenize, word2vec_tokenize

PAD, UNK = 0, 1


def build(tokens, max_vocab=30000, min_count=2, name='vocab'):
    counts=Counter(t for row in tokens for t in row)
    selected=[w for w,c in sorted(counts.items(),key=lambda kv:(-kv[1],kv[0])) if c>=min_count and w.isalnum()][:max_vocab-2]
    word2id={'<pad>':PAD,'<unk>':UNK,**{w:i+2 for i,w in enumerate(selected)}}
    save_json({'name':name,'max_vocab':max_vocab,'min_count':min_count,'word2id':word2id,'counts':{w:counts[w] for w in selected}},Path('data/processed')/f'{name}.json')
    return word2id


def load(name='vocab'):
    return load_json(Path('data/processed')/f'{name}.json')


def encode(rows, word2id, max_len=None):
    seq=[[word2id.get(w,UNK) for w in row][:max_len] if max_len else [word2id.get(w,UNK) for w in row] for row in rows]
    return seq


def encode_cleaned(rows, raw_rows, max_len):
    """Map pre-tokenized word input to the vocabulary without retokeinizing it."""
    word2id = load()['word2id']
    if len(rows) != len(raw_rows):
        raise ValueError('different lengths')
    offsets = {}
    for i, (text, words) in enumerate(zip(rows, raw_rows)):
        a = PAD if words[0] in ('.', ',') else word2id.get(words[0], UNK)
        b = PAD if words[-1] in ('.', ',') else word2id.get(words[-1], UNK)
        cleaned = [a, *[word2id.get(word, UNK) for word in words[1:-1]], b]
        if len(cleaned) != len(memoryview(text).cast('I')):
            raise ValueError(f'Token IDs and normalized text offsets differ at {i}')
        offsets[i] = cleaned
    return offsets


def cached_sequences(kind, split, max_len):
    from .common import ROOT, word2vec_tokenize
    if split in ('train', 'val', 'test') and kind in ('vocab', 'head'):
        from .data import load as load_frame
        import numpy as np
        frame = load_frame(split)
        source = ROOT / 'data/processed' / f'{split}_word_tokens.json'
        raw = None
        token_cache = 'token_clean.npz' if split == 'train' else 'token_val.npz'
        with np.load(ROOT/'data/processed'/token_cache, allow_pickle=True) as cache:
            key = f'val_{split}'
            if key in cache:
                raw = cache[key].tolist()
                if not (len(raw) == len(frame) and all(isinstance(s, list) for s in raw)):
                    raw = None
        if raw is not None and len(raw) == len(frame):
            pass
        elif source.exists():
            raw = json.loads(source.read_text(encoding='utf-8'))
        else:
            raw = [word2vec_tokenize(s) for s in frame['clean'].tolist()]
        word2id = load(kind)['word2id']
        seq = [[word2id.get(w, UNK) for w in row][:max_len] for row in raw]
        return seq, frame['label'].to_numpy(dtype='int8')
    if (ROOT/'data/processed/token_clean.npz').exists():
        import numpy as np
        with np.load(ROOT/'data/processed/token_clean.npz', allow_pickle=True) as data:
            key = {'train':'train', 'val':'val_'+kind, 'test':'test_'+kind}[split]
            rows = data[key].tolist()
            raw = data['val_val' if kind=='cnn' else 'val_'+kind] if split=='val' else None
        labels_path = ROOT/f'data/processed/{split}.npz'
        with np.load(labels_path, allow_pickle=True) as data:
            labels = data['labels' if split=='train' else ('val_labels' if split=='val' else 'labels')]
        return [seq[:max_len] for seq in encode(rows, load(kind)['word2id'], max_len)], labels.astype('int8')
    from .data import load as load_frame
    from .common import save_json
    frame = load_frame(split)
    raw_path = ROOT/'data/processed'/f'{split}_word_tokens.json'
    raw_path.parent.mkdir(exist_ok=True)
    if raw_path.exists():
        raw = json.loads(raw_path.read_text(encoding='utf-8'))
    else:
        raw = [word2vec_tokenize(s) for s in frame['clean'].tolist()]
        raw_path.write_text(json.dumps(raw),encoding='utf-8')
    result = encode_cleaned(frame['clean'].tolist(), raw, max_len)
    return [result[i][:max_len] for i in range(len(result))], frame['label'].to_numpy(dtype='int8')


class Batches(torch.utils.data.Dataset):
    def __init__(self, seqs, labels, fixed_length=None):
        self.seqs=seqs
        self.labels=np.asarray(labels,dtype=np.float32)
        self.fixed=fixed_length
    def __len__(self): return len(self.seqs)
    def __getitem__(self,i): return self.seqs[i],i
    @staticmethod
    def collate(items):
        lengths=torch.tensor([len(s[1]) for s,i in items],dtype=torch.long) if isinstance(items[0][0],tuple) else torch.tensor([len(s) for s,i in items],dtype=torch.long)
        if any(s and s[0]==PAD for s,i in items): raise ValueError('PAD on the left is not expected')
        width=lengths[0].item()
        if isinstance(items[0][0],tuple) or any(len(s)!=width for s,i in items):
            width=max(lengths).item()
            seq=[s[1]+[PAD]*(width-len(s[1])) if isinstance(s,tuple) else s+[PAD]*(width-len(s)) for s,i in items]
        else:
            seq=[s for s,i in items]
        return torch.tensor(seq,dtype=torch.long),lengths,torch.tensor([i for s,i in items],dtype=torch.long)


def embedding_matrix(word2id, dim, seed, basis=None, key='sgns', mean=.0, std=.1, initialized=False):
    rng=np.random.default_rng(seed)
    E=rng.normal(mean,std,(len(word2id),dim)).astype(np.float32)
    E[PAD]=0
    if basis is not None:
        with np.load(Path('data/processed')/basis) as archive:
            if key not in archive:
                raise ValueError(f'Missing {key} in {basis}')
            source=archive[key].astype(np.float32)
        with np.load(Path('data/processed')/basis) as archive:
            ids=set(archive['vocab'].tolist())
        by_word={w:i for i,w in enumerate(archive['vocab'].tolist())}
        mapped=[i for w,i in word2id.items() if w in by_word]
        if not mapped:
            raise ValueError('no vocabulary intersection')
        E[mapped]=source[[by_word[word] for word,i in word2id.items() if word in by_word]]
    return torch.from_numpy(E)


def source_ids(basis):
    with np.load(Path('data/processed')/basis) as archive:
        return archive['vocab'].tolist()
