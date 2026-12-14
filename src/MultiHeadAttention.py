import torch
import torch.nn as nn
from Attention import attention

class MultiHeadAttention(nn.Module):
    def __init__(self, dmodel: int, h: int, pdrop: float):
        super().__init__()
        self.dmodel = dmodel
        self.h = h
        self.dropout = nn.Dropout(pdrop)
        self.wq = nn.Linear(dmodel, dmodel)
        self.wk = nn.Linear(dmodel, dmodel)
        self.wv = nn.Linear(dmodel, dmodel)
        self.wo = nn.Linear(dmodel, dmodel)

    def forward(self, q, k, v, mask=None):
        qproj = self.wq(q)
        kproj = self.wk(k)
        vproj = self.wv(v)
        qsplit = qproj.view(q.shape[0], q.shape[1], self.h, -1).transpose(1, 2)
        ksplit = kproj.view(k.shape[0], k.shape[1], self.h, -1).transpose(1, 2)
        vsplit = vproj.view(v.shape[0], v.shape[1], self.h, -1).transpose(1, 2)
        output, attention_weights = attention(qsplit, ksplit, vsplit, mask, self.dropout)
        ojoin = output.transpose(1, 2).contiguous().view(q.shape[0], q.shape[1], self.dmodel)
        return (self.wo(ojoin), attention_weights)

if __name__ == "__main__":
    from Constant import *
    multiHeadAttention = MultiHeadAttention(D_MODEL, H, P_DROP)
    q = torch.randn(2, 10, 512)
    k = torch.randn(2, 10, 512)
    v = torch.randn(2, 10, 512)
    output, attention_weights = multiHeadAttention(q, k, v)
    print(output.shape)
    print(attention_weights.shape)
