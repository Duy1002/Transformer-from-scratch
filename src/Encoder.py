import torch.nn as nn
from MultiHeadAttention import MultiHeadAttention
from FeedForward import FeedForward
from ResidualConnection import ResidualConnection

class EncoderLayer(nn.Module):
    def __init__(self, dmodel: int, h: int, dff: int, pdrop: float, eps: float):
        super().__init__()
        self.attention = MultiHeadAttention(dmodel, h, pdrop)
        self.residualAttention = ResidualConnection(dmodel, pdrop, eps)
        self.feedForward = FeedForward(dmodel, dff, pdrop)
        self.residualFeedForward = ResidualConnection(dmodel, pdrop, eps)
    
    def forward(self, x, sourceMask=None):
        x = self.residualAttention(x, lambda x: self.attention(x, x, x, sourceMask)[0])
        x = self.residualFeedForward(x, lambda x: self.feedForward(x))
        return x

class Encoder(nn.Module):
    def __init__(self, nlayers: int, dmodel: int, h: int, dff: int, pdrop: float, eps: float):
        super().__init__()
        self.encoderLayers = nn.ModuleList(
            EncoderLayer(dmodel, h, dff, pdrop, eps)
            for _ in range(nlayers)
        )
    
    def forward(self, x, sourceMask=None):
        for encoderLayer in self.encoderLayers:
            x = encoderLayer(x, sourceMask)
        return x

if __name__ == "__main__":
    from Constant import *
    import torch
    encoder = Encoder(N_LAYERS, D_MODEL, H, DFF, P_DROP, EPS)
    x = torch.randn(2, 10, 512)
    output = encoder(x)
    print(output.shape)
