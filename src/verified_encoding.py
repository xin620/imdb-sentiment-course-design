"""Materialize and cross-check token streams from the safe official-train split."""
import numpy as np
from .common import PROCESSED
from . import w2v_build


def run():
    z = np.load(PROCESSED/'token_offsets.npz', allow_pickle=True)
    o, V, train = z['offsets'], z['vocab'], z['is_train']
    ids = []
    for i in np.flatnonzero(train):
        a = int(o[i])
        b = min(int(o[i+1]), a + w2v_build.MAX_LEN)
        ids.extend(V[a:b].tolist())
    vocab = w2v_build.build_vocabulary(0, len(ids), ids)
    print('vocabulary', len(vocab), 'tokens', len(ids), flush=True)
    views = w2v_build.build_corpus_views(V, train, o, z['labels'])
    assert set(views) == {'train_fit', 'val'}
    print('compact', len(vocab), len(views['train_fit']['labels']), 'pos', int(views['train_fit']['labels'].sum()), flush=True)
    old = np.load(PROCESSED/'encoded_train_fit.npz')
    print('old/new train values', len(old['values']), len(views['train_fit']['values']), flush=True)
    print('train mismatches', int(np.sum(old['values'] != views['train_fit']['values'])), flush=True)
    assert np.array_equal(old['values'], views['train_fit']['values']), 'train encoding differs'
    assert np.array_equal(old['labels'], views['train_fit']['labels'])
    old = np.load(PROCESSED/'encoded_val.npz')
    print('old/new val values', len(old['values']), len(views['val']['values']), flush=True)
    print('val mismatches', int(np.sum(old['values'] != views['val']['values'])), flush=True)
    assert np.array_equal(old['values'], views['val']['values']), 'val encoding differs'
    assert np.array_equal(old['labels'], views['val']['labels'])
    # Keep the same proven baseline paths after matching each row independently.
    print('all rows match',flush=True)


if __name__ == '__main__':
    run()
