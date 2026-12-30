"""Numerical and contract checks; synthetic arrays only, no labels from the test split."""
import numpy as np
import torch
from pathlib import Path
import tempfile
from src.word2vec import sgns
from src.paired import create_model,forward_model,predict
from src.baseline import metric_summary
from src.common import word2vec_tokenize
from src.models import TextCNN,BiLSTM


def test_negation_not_dropped_and_contraction():
    words=word2vec_tokenize("This movie isn't boring. It’s not good!")
    assert words==['this','movie','is','not','boring','it','s','not','good']
    assert 'not' in words


def test_metric_direction_and_single_class_counts():
    m=metric_summary(np.array([0,0,1,1]),np.array([.1,.8,.8,.9]))
    assert abs(m['accuracy']-.75)<1e-12 and abs(m['roc_auc']-.875)<1e-12
    assert m['confusion_matrix']==[[1,1],[0,2]]


def test_padding_and_lengths_in_both_architectures():
    for kind in ['cnn','lstm']:
        p={'embed_dim':12,'num_filters':4,'kernel_sizes':[3,4,5],'hidden_dim':8,'layers':1,'bidirectional':True,'dropout':0.,'network_dropout':0.}
        m=create_model(kind,p,42,12,table_rows=20); m.eval(); m.embedding.table[1:]=torch.randn((19,12))
        with torch.inference_mode():
            short=forward_model(kind,m,torch.tensor([[1,3,4]]),torch.tensor([3]),torch.ones((1,3),dtype=torch.bool))
            padded=forward_model(kind,m,torch.tensor([[1,3,4,0,0,0]]),torch.tensor([3]),torch.tensor([[1,1,1,0,0,0]],dtype=torch.bool))
        assert torch.isfinite(short).all() and torch.isfinite(padded).all()
        assert torch.allclose(short,padded,atol=1e-5), (kind,short,padded)
        if kind=='lstm':
            m.train(); x=torch.tensor([[1,3,4,0,0],[2,5,0,0,0]]); lengths=torch.tensor([3,2])
            a=predict(kind,m,[[1,3,4,9,9],[2,5,13,9,9]],size=1)
            m.eval(); b=predict(kind,m,[[1,3,4,9,9],[2,5,13,9,9]],size=2)
            assert np.allclose(a,b,atol=1e-5)
            assert torch.isfinite(forward_model(kind,m,x,lengths,x!=0)).all()


def test_word_vectors_frozen_keep_encoder_gradients():
    for kind in ['cnn','lstm']:
        p={'embed_dim':12,'num_filters':4,'kernel_sizes':[2,3],'hidden_dim':8,'layers':1,'bidirectional':True,'dropout':0.,'network_dropout':0.}
        m=create_model(kind,p,9,12,table_rows=16); m.train(); m.embedding.table[1:]=torch.randn((15,12)); x0=m.embedding.table.detach().clone()
        logit=forward_model(kind,m,torch.tensor([[1,3,4]]),torch.tensor([3]),torch.ones((1,3),dtype=torch.bool)); logit.sum().backward()
        assert torch.equal(m.embedding.table,x0)
        assert not m.embedding.table.requires_grad and (m.embedding.proj.weight.grad.abs().sum()>0)
        assert m.fc.weight.grad.abs().sum()>0
