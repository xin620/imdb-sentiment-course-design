"""TextCNN and BiLSTM implemented directly in PyTorch."""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def forward_backbone(model, x, lengths, mask):
    """The architecture used in screening, final training and matched evaluation.

    Convolve each valid prefix separately. Using the same per-sample kernel also
    removes any dependency on autograd's choice of a lower-memory padded kernel.
    """
    z = model.dropout(model.embedding(x))
    if isinstance(model, TextCNN):
        outputs = []
        for sample, length in zip(z, lengths.tolist()):
            width = sample[:length].transpose(0, 1).contiguous().unsqueeze(0)
            outputs.append(torch.cat([torch.relu(c(width)).amax(dim=2).squeeze(0)
                                      for c in model.convs]))
        pooled = torch.stack(outputs)
        return model.fc(model.network_dropout(model.dropout(pooled))).squeeze(-1)
    if isinstance(model, BiLSTM):
        packed = pack_padded_sequence(z, lengths.cpu().clamp(min=1), batch_first=True,
                                      enforce_sorted=False)
        output, _ = model.lstm(packed)
        h, _ = pad_packed_sequence(output, batch_first=True, total_length=x.shape[1])
        weights = model.attn(h).squeeze(-1).masked_fill(~mask[:, :h.shape[1]].bool(), -1e4).softmax(dim=1)
        return model.fc(model.dropout((h * weights.unsqueeze(-1)).sum(dim=1))).squeeze(-1)
    raise TypeError(type(model))


class TextCNN(nn.Module):
    def __init__(self, embedding, *, num_filters=100, kernel_sizes=(3,4,5), dropout=.25, network_dropout=.4, **kwargs):
        super().__init__()
        use_pretrained = not isinstance(embedding, nn.Parameter)
        self.embedding=nn.Embedding.from_pretrained(embedding, freeze=bool(kwargs.get('freeze',False)) and use_pretrained, padding_idx=0)
        self.kernel_sizes=kernel_sizes
        self.convs=nn.ModuleList([nn.Conv1d(embedding.shape[1],num_filters,k,padding=k//2) for k in kernel_sizes])
        self.dropout=nn.Dropout(dropout)
        self.network_dropout=nn.Dropout(network_dropout)
        self.fc=nn.Linear(num_filters*len(kernel_sizes),1)

    def forward(self, x, lengths=None, mask=None):
        z=self.dropout(self.embedding(x)).transpose(1,2)
        if lengths is not None:
            return forward_backbone(self, x, lengths, mask)
        h=[torch.relu(conv(z)).amax(dim=2) for conv in self.convs]
        return self.fc(self.network_dropout(self.dropout(torch.cat(h,dim=1)))).squeeze(-1)


class BiLSTM(nn.Module):
    def __init__(self, embedding, *, hidden_dim=64, layers=1, bidirectional=True, dropout=.2, network_dropout=.1, **kwargs):
        super().__init__()
        use_pretrained = not isinstance(embedding, nn.Parameter)
        self.embedding=nn.Embedding.from_pretrained(embedding, freeze=bool(kwargs.get('freeze',False)) and use_pretrained, padding_idx=0)
        self.attn=nn.Linear(2*hidden_dim,1)
        self.lstm=nn.LSTM(embedding.shape[1],hidden_dim,num_layers=layers,bidirectional=bidirectional,batch_first=True,
                          dropout=dropout if layers>1 else 0)
        self.dropout=nn.Dropout(network_dropout)
        self.fc=nn.Linear((2 if bidirectional else 1)*hidden_dim,1)

    def forward(self, x, lengths, mask=None):
        lengths=lengths.cpu().clamp(min=1)
        packed=pack_padded_sequence(self.embedding(x),lengths,batch_first=True,enforce_sorted=False)
        output,_=self.lstm(packed)
        h,_=pad_packed_sequence(output,batch_first=True,total_length=x.shape[1])
        mask=mask[:,:h.shape[1]].bool()
        attn=self.attn(h).squeeze(-1).masked_fill(~mask,-1e4)
        weight=torch.softmax(attn,dim=1)
        pooled=(h*weight.unsqueeze(-1)).sum(dim=1)
        return self.fc(self.dropout(pooled)).squeeze(-1)


def initialize(model, dim, seed, basis=None, freeze=False, **kwargs):
    torch.manual_seed(int(seed))
    for m in model.modules():
        if isinstance(m,nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m,nn.Conv1d):
            nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
            nn.init.zeros_(m.bias)
    if basis is not None:
        update_embedding_weight(model, torch.as_tensor(basis, dtype=torch.float32))
    else:
        with torch.no_grad():
            model.embedding.weight.normal_(0.0, .05)
            model.embedding.weight[0].zero_()
    model.embedding.weight.requires_grad_(not freeze)
    return model


def make(model_type, embedding, **kwargs):
    if model_type=='cnn': return TextCNN(embedding,**kwargs)
    if model_type=='lstm': return BiLSTM(embedding,**kwargs)
    raise ValueError(model_type)


def from_vectors(vectors, freeze=False, shared=False):
    table = torch.nn.Parameter(torch.as_tensor(vectors, dtype=torch.float32))
    return table if shared else table.data.clone()


def update_embedding_weight(model, embedding):
    with torch.no_grad():
        if model.embedding.num_embeddings <= embedding.shape[0]:
            model.embedding.weight.copy_(embedding[:model.embedding.num_embeddings])
        else:
            raise ValueError('embedding matrix is smaller than vocabulary')
