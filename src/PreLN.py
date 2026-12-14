import torch.nn as nn
from Decoder import Decoder, DecoderLayer
from Encoder import Encoder, EncoderLayer
from LayerNorm import LayerNorm
from ResidualConnection import ResidualConnection

class PreLNResidualConnection(ResidualConnection):
    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.layerNorm(x)))

class PreLNEncoderLayer(EncoderLayer):
    def __init__(self, dmodel: int, h: int, dff: int, pdrop: float, eps: float):
        super().__init__(dmodel, h, dff, pdrop, eps)
        self.residualAttention = PreLNResidualConnection(dmodel, pdrop, eps)
        self.residualFeedForward = PreLNResidualConnection(dmodel, pdrop, eps)

class PreLNEncoder(Encoder):
    def __init__(self, nlayers: int, dmodel: int, h: int, dff: int, pdrop: float, eps: float):
        super().__init__(nlayers, dmodel, h, dff, pdrop, eps)
        self.encoderLayers = nn.ModuleList(
            PreLNEncoderLayer(dmodel, h, dff, pdrop, eps)
            for _ in range(nlayers)
        )
        self.layerNorm = LayerNorm(dmodel, eps)

    def forward(self, x, sourceMask=None):
        return self.layerNorm(super().forward(x, sourceMask))

class PreLNDecoderLayer(DecoderLayer):
    def __init__(self, dmodel: int, h: int, dff: int, pdrop: float, eps: float):
        super().__init__(dmodel, h, dff, pdrop, eps)
        self.residualMaskedAttention = PreLNResidualConnection(dmodel, pdrop, eps)
        self.residualAttention = PreLNResidualConnection(dmodel, pdrop, eps)
        self.residualFeedForward = PreLNResidualConnection(dmodel, pdrop, eps)

class PreLNDecoder(Decoder):
    def __init__(self, nlayers: int, dmodel: int, h: int, dff: int, pdrop: float, eps: float):
        super().__init__(nlayers, dmodel, h, dff, pdrop, eps)
        self.decoderLayers = nn.ModuleList(
            PreLNDecoderLayer(dmodel, h, dff, pdrop, eps)
            for _ in range(nlayers)
        )
        self.layerNorm = LayerNorm(dmodel, eps)

    def forward(self, x, encoderOutput, sourceMask=None, targetMask=None):
        return self.layerNorm(super().forward(x, encoderOutput, sourceMask, targetMask))

if __name__ == "__main__":
    from WebNLGDataset import WebNLGDataset
    from Tokenizer import Tokenizer
    from CollateFn import CollateFn
    from Constant import *
    from torch.utils.data import DataLoader
    from Embedding import PositionalEncoding
    from Transformer import Transformer
    dataset = WebNLGDataset("data/train")
    tokenizer = Tokenizer()
    tokenizer.load(TOKENIZER_SAVE_PATH)
    collateFn = CollateFn(tokenizer)
    dataLoader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collateFn)
    encoderInput, decoderInput, decoderTarget = next(iter(dataLoader))
    posEncoding = PositionalEncoding(D_MODEL, MAX_LEN, P_DROP)
    encoder = PreLNEncoder(N_LAYERS, D_MODEL, H, DFF, P_DROP, EPS)
    decoder = PreLNDecoder(N_LAYERS, D_MODEL, H, DFF, P_DROP, EPS)
    transformer = Transformer(VOCAB_SIZE, D_MODEL, posEncoding, encoder, decoder, tokenizer.PAD_ID)
    logits = transformer(encoderInput, decoderInput)
    print(logits.shape)
