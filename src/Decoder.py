import torch.nn as nn
from MultiHeadAttention import MultiHeadAttention
from FeedForward import FeedForward
from ResidualConnection import ResidualConnection

class DecoderLayer(nn.Module):
    def __init__(self, dmodel: int, h: int, dff: int, pdrop: float, eps: float):
        super().__init__()
        self.maskedAttention = MultiHeadAttention(dmodel, h, pdrop)
        self.residualMaskedAttention = ResidualConnection(dmodel, pdrop, eps)
        self.attention = MultiHeadAttention(dmodel, h, pdrop)
        self.residualAttention = ResidualConnection(dmodel, pdrop, eps)
        self.feedForward = FeedForward(dmodel, dff, pdrop)
        self.residualFeedForward = ResidualConnection(dmodel, pdrop, eps)
    
    def forward(self, x, encoderOutput, sourceMask=None, targetMask=None):
        x = self.residualMaskedAttention(x, lambda x: self.maskedAttention(x, x, x, targetMask)[0])
        x = self.residualAttention(x, lambda x: self.attention(x, encoderOutput, encoderOutput, sourceMask)[0])
        x = self.residualFeedForward(x, lambda x: self.feedForward(x))
        return x

class Decoder(nn.Module):
    def __init__(self, nlayers: int, dmodel: int, h: int, dff: int, pdrop: float, eps: float):
        super().__init__()
        self.decoderLayers = nn.ModuleList(
            DecoderLayer(dmodel, h, dff, pdrop, eps)
            for _ in range(nlayers)
        )
    
    def forward(self, x, encoderOutput, sourceMask=None, targetMask=None):
        for decoderLayer in self.decoderLayers:
            x = decoderLayer(x, encoderOutput, sourceMask, targetMask)
        return x

if __name__ == "__main__":
    from Constant import *
    import torch
    decoder = Decoder(N_LAYERS, D_MODEL, H, DFF, P_DROP, EPS)
    x = torch.randn(2, 10, 512)
    encoderOutput = torch.randn(2, 15, 512)
    output = decoder(x, encoderOutput)
    print(output.shape)
