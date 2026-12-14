import torch
import torch.nn as nn

class LayerNorm(nn.Module):
    def __init__(self, dmodel: int, eps: float):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(dmodel))
        self.beta = nn.Parameter(torch.zeros(dmodel))

    def forward(self, x):
        mu = torch.mean(x, dim=-1, keepdim=True)
        sigma = torch.sqrt(torch.var(x, dim=-1, keepdim=True, unbiased=False) + self.eps)
        return self.gamma * ((x - mu) / sigma) + self.beta

if __name__ == "__main__":
    from Constant import *
    layerNorm = LayerNorm(D_MODEL, EPS)
    x = torch.randn(2, 10, 512)
    output = layerNorm(x)
    print(output.shape)
