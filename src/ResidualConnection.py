import torch
import torch.nn as nn
from LayerNorm import LayerNorm

class ResidualConnection(nn.Module):
    def __init__(self, dmodel: int, pdrop: float, eps: float):
        super().__init__()
        self.layerNorm = LayerNorm(dmodel, eps)
        self.dropout = nn.Dropout(p=pdrop)

    def forward(self, x, sublayer):
        return self.layerNorm(x + self.dropout(sublayer(x)))

if __name__ == "__main__":
    from Constant import *
    residualConnection = ResidualConnection(D_MODEL, P_DROP, EPS)
    x = torch.randn(2, 10, 512)
    output = residualConnection(x, lambda x: x)
    print(output.shape)
