import torch
import torch.nn as nn
from Embedding import PositionalEncoding, TransformerEmbedding

class Transformer(nn.Module):
    def __init__(
        self,
        vocabSize: int,
        dmodel: int,
        posEncoding: PositionalEncoding,
        encoder: nn.Module,
        decoder: nn.Module,
        padId: int
    ):
        super().__init__()
        self.sourceEmbedding = TransformerEmbedding(vocabSize, dmodel, posEncoding)
        self.targetEmbedding = TransformerEmbedding(vocabSize, dmodel, posEncoding)
        self.encoder = encoder
        self.decoder = decoder
        self.outputProjection = nn.Linear(dmodel, vocabSize)
        self.padId = padId
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)

    def makeSourceMask(self, source):
        return (source == self.padId).unsqueeze(1).unsqueeze(2)

    def makeTargetMask(self, target):
        padMask = (target == self.padId).unsqueeze(1).unsqueeze(2)
        causalMask = torch.triu(
            torch.ones(target.shape[1], target.shape[1], dtype=bool, device=target.device), 1
        ).unsqueeze(0).unsqueeze(1)
        return padMask | causalMask

    def encode(self, source, sourceMask):
        return self.encoder(self.sourceEmbedding(source), sourceMask)

    def decode(self, target, encoderOutput, sourceMask, targetMask):
        return self.decoder(self.targetEmbedding(target), encoderOutput, sourceMask, targetMask)

    def forward(self, source, target):
        sourceMask = self.makeSourceMask(source)
        targetMask = self.makeTargetMask(target)
        encoderOutput = self.encode(source, sourceMask)
        decoderOutput = self.decode(target, encoderOutput, sourceMask, targetMask)
        return self.outputProjection(decoderOutput)

if __name__ == "__main__":
    from WebNLGDataset import WebNLGDataset
    from Tokenizer import Tokenizer
    from CollateFn import CollateFn
    from Constant import *
    from torch.utils.data import DataLoader
    from Encoder import Encoder
    from Decoder import Decoder
    dataset = WebNLGDataset("data/train")
    tokenizer = Tokenizer()
    tokenizer.load(TOKENIZER_SAVE_PATH)
    collateFn = CollateFn(tokenizer)
    dataLoader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collateFn)
    encoderInput, decoderInput, decoderTarget = next(iter(dataLoader))
    posEncoding = PositionalEncoding(D_MODEL, MAX_LEN, P_DROP)
    encoder = Encoder(N_LAYERS, D_MODEL, H, DFF, P_DROP, EPS)
    decoder = Decoder(N_LAYERS, D_MODEL, H, DFF, P_DROP, EPS)
    transformer = Transformer(VOCAB_SIZE, D_MODEL, posEncoding, encoder, decoder, tokenizer.PAD_ID)
    logits = transformer(encoderInput, decoderInput)
    print(logits.shape)
    print(sum(parameter.numel() for parameter in transformer.parameters() if parameter.requires_grad))
