import os
import random
import torch
import torch.nn as nn
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from Transformer import Transformer
from Constant import *

def setSeed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def noam(step: int) -> float:
    step = max(step, 1)
    return (D_MODEL**-0.5) * min(step**-0.5, step * WARMUP_STEPS**-1.5)

def trainOneEpoch(
    model: Transformer,
    dataLoader: DataLoader,
    optimizer: Optimizer,
    scheduler: LRScheduler,
    criterion: nn.Module,
    device: torch.device
):
    model.train()
    totalLoss = 0
    for encoderInput, decoderInput, decoderTarget in dataLoader:
        encoderInput = encoderInput.to(device)
        decoderInput = decoderInput.to(device)
        decoderTarget = decoderTarget.to(device)
        optimizer.zero_grad()
        logits = model(encoderInput, decoderInput)
        logitsFlat = logits.reshape(-1, logits.shape[2])
        decoderTargetFlat = decoderTarget.reshape(-1)
        loss = criterion(logitsFlat, decoderTargetFlat)
        loss.backward()
        clip_grad_norm_(model.parameters(), max_norm=1)
        optimizer.step()
        scheduler.step()
        totalLoss += loss.item()
    return totalLoss / len(dataLoader)

def evaluate(
    model: Transformer,
    dataLoader: DataLoader,
    criterion: nn.Module,
    device: torch.device
):
    model.eval()
    totalLoss = 0
    with torch.no_grad():
        for encoderInput, decoderInput, decoderTarget in dataLoader:
            encoderInput = encoderInput.to(device)
            decoderInput = decoderInput.to(device)
            decoderTarget = decoderTarget.to(device)
            logits = model(encoderInput, decoderInput)
            logitsFlat = logits.reshape(-1, logits.shape[2])
            decoderTargetFlat = decoderTarget.reshape(-1)
            loss = criterion(logitsFlat, decoderTargetFlat)
            totalLoss += loss.item()
    return totalLoss / len(dataLoader)

def saveModel(fileDir: str, model: nn.Module):
    os.makedirs(fileDir, exist_ok=True)
    savePath = os.path.join(fileDir, "bestModel.pt")
    torch.save(model.state_dict(), savePath)

def loadModel(fileDir: str, model: nn.Module, device: torch.device):
    savePath = os.path.join(fileDir, "bestModel.pt")
    stateDict = torch.load(savePath, map_location=device, weights_only=True)
    model.load_state_dict(stateDict)
    model.to(device)

if __name__ == "__main__":
    import math
    from WebNLGDataset import WebNLGDataset
    from Tokenizer import Tokenizer
    from CollateFn import CollateFn
    from torch.utils.data import DataLoader, Subset
    from Embedding import PositionalEncoding
    from Encoder import Encoder
    from Decoder import Decoder
    from torch.optim import Adam
    from torch.optim.lr_scheduler import LambdaLR
    setSeed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device.type)
    trainDataset = Subset(WebNLGDataset("data/train"), range(16))
    devDataset = Subset(WebNLGDataset("data/dev"), range(8))
    tokenizer = Tokenizer()
    tokenizer.load(TOKENIZER_SAVE_PATH)
    collateFn = CollateFn(tokenizer)
    trainDataLoader = DataLoader(trainDataset, batch_size=4, shuffle=True, collate_fn=collateFn)
    devDataLoader = DataLoader(devDataset, batch_size=4, shuffle=False, collate_fn=collateFn)
    posEncoding = PositionalEncoding(D_MODEL, MAX_LEN, P_DROP)
    encoder = Encoder(N_LAYERS, D_MODEL, H, DFF, P_DROP, EPS)
    decoder = Decoder(N_LAYERS, D_MODEL, H, DFF, P_DROP, EPS)
    transformer = Transformer(VOCAB_SIZE, D_MODEL, posEncoding, encoder, decoder, tokenizer.PAD_ID)
    transformer.to(device)
    adam = Adam(transformer.parameters(), lr=1, betas=(0.9, 0.98), eps=1e-9)
    lambdaLR = LambdaLR(adam, lr_lambda=noam)
    crossEntropyLoss = nn.CrossEntropyLoss(ignore_index=tokenizer.PAD_ID)
    nEpoch = 100
    bestValLoss = math.inf
    for epoch in range(1, nEpoch + 1):
        trainLoss = trainOneEpoch(transformer, trainDataLoader, adam, lambdaLR, crossEntropyLoss, device)
        valLoss = evaluate(transformer, devDataLoader, crossEntropyLoss, device)
        if valLoss < bestValLoss:
            bestValLoss = valLoss
            saveModel(MODEL_SAVE_PATH, transformer)
            print(f"Epoch {epoch} | Train Loss: {trainLoss:.2f} | Val Loss: {valLoss:.2f}")
    loadModel(MODEL_SAVE_PATH, transformer, device)
    valLoss = evaluate(transformer, devDataLoader, crossEntropyLoss, device)
    print(valLoss)
