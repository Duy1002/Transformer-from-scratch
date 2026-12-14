import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, dmodel: int, maxLen: int, pdrop: float):
        super().__init__()
        self.dropout = nn.Dropout(p=pdrop)
        pos = torch.arange(0, maxLen, dtype=torch.float32).unsqueeze(1)
        i = torch.arange(0, dmodel, 2, dtype=torch.float32)
        divTerm = torch.exp(-i / dmodel * math.log(10000)).unsqueeze(0)
        angles = torch.matmul(pos, divTerm) 
        pe = torch.zeros(maxLen, dmodel)
        pe[:, 0::2] = torch.sin(angles)
        pe[:, 1::2] = torch.cos(angles)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.dropout(x + self.pe[0:x.shape[1]])

class TransformerEmbedding(nn.Module):
    def __init__(self, vocabSize: int, dmodel: int, posEncoding: PositionalEncoding):
        super().__init__()
        self.embedding = nn.Embedding(vocabSize, dmodel)
        self.posEncoding = posEncoding
        self.sqrtDmodel = math.sqrt(dmodel)
    
    def forward(self, x):
        return self.posEncoding(self.embedding(x) * self.sqrtDmodel)

if __name__ == "__main__":
    from Constant import *
    from WebNLGDataset import WebNLGDataset
    from Tokenizer import Tokenizer
    from CollateFn import CollateFn
    from torch.utils.data import DataLoader
    dataset = WebNLGDataset("data/train")
    tokenizer = Tokenizer()
    tokenizer.load(TOKENIZER_SAVE_PATH)
    collateFn = CollateFn(tokenizer)
    dataLoader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collateFn)
    encoderInput, decoderInput, decoderTarget = next(iter(dataLoader))
    print(encoderInput.shape)
    posEncoding = PositionalEncoding(D_MODEL, MAX_LEN, P_DROP)
    embedding = TransformerEmbedding(VOCAB_SIZE, D_MODEL, posEncoding)
    print(embedding(encoderInput).shape)
