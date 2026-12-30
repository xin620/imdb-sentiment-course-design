from collections import Counter
from src.common import config, PROCESSED, word2vec_tokenize
from src.data import load
from src.word2vec import sgns

cfg = config()['embedding']
tokens = [[w for w in word2vec_tokenize(s)[:280]] for s in load('train')['clean']]
for name in ['w2v_clean', 'w2v_clean_f10']:
    corpus = [[w for w in row if len(w) >= 2 or w in ('a', 'i')] for row in tokens] if name.endswith('f10') else tokens
    print(name, len(corpus), sum(map(len, corpus)), flush=True)
    m = sgns(corpus, name + '.npz', config()['seed'], dim=cfg['dim'], window=cfg['window'], negative=cfg['negative'], min_count=cfg['min_count'], epochs=cfg['epochs'], batch_size=cfg['batch_size'], lr=cfg['lr'], min_lr=cfg['min_lr'], report=True)
    print(name, {k: m[k] for k in ['vocab_size', 'seconds', 'epoch_mean_losses']}, flush=True)
