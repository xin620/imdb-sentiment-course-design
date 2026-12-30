"""Checks for representation alignment and one-pass evaluation helpers."""
import numpy as np
from src.embedding_compare import random_table, metrics


def test_random_embedding_shape_and_repeatable():
    a=random_table(10,32); b=random_table(10,32)
    assert a.shape==(10,32) and np.allclose(a,b)
    assert np.isfinite(a).all()


def test_binary_metrics_for_perfect_scores():
    m=metrics([0,0,1,1],[.1,.2,.8,.9])
    assert m['accuracy']==1.0 and m['macro_f1']==1.0 and m['roc_auc']==1.0
    assert m['confusion_matrix']==[[2,0],[0,2]]
