import torch
from Constant import *
from Tokenizer import Tokenizer
from Transformer import Transformer

def greedyDecode(
    model: Transformer,
    text: str,
    tokenizer: Tokenizer,
    maxLen: int,
    device: torch.device
) -> str:
    model.eval()
    with torch.no_grad():
        encoderInput = torch.tensor(tokenizer.encode(text), device=device).unsqueeze(0)
        sourceMask = model.makeSourceMask(encoderInput)
        encoderOutput = model.encode(encoderInput, sourceMask)
        targetIds = [tokenizer.BOS_ID]
        for _ in range(maxLen):
            decoderInput = torch.tensor(targetIds, device=device).unsqueeze(0)
            targetMask = model.makeTargetMask(decoderInput)
            decoderOutput = model.decode(decoderInput, encoderOutput, sourceMask, targetMask)
            logits = model.outputProjection(decoderOutput)
            nextId = logits[:, -1, :].argmax(dim=-1).item()
            if nextId == tokenizer.EOS_ID:
                break
            targetIds.append(nextId)
        return tokenizer.decode(targetIds[1:])

def beamSearchDecode(
    model: Transformer,
    text: str,
    tokenizer: Tokenizer,
    maxLen: int,
    beamSize: int,
    alpha: float,
    device: torch.device
) -> str:
    model.eval()
    with torch.no_grad():
        encoderInput = torch.tensor(tokenizer.encode(text), device=device).unsqueeze(0)
        sourceMask = model.makeSourceMask(encoderInput)
        encoderOutput = model.encode(encoderInput, sourceMask)
        beams = [(0, [tokenizer.BOS_ID])]
        completed = []
        for _ in range(maxLen):
            if len(beams) == 0:
                break
            cand = []
            for score, seq in beams:
                decoderInput = torch.tensor(seq, device=device).unsqueeze(0)
                targetMask = model.makeTargetMask(decoderInput)
                decoderOutput = model.decode(decoderInput, encoderOutput, sourceMask, targetMask)
                logits = model.outputProjection(decoderOutput)
                logProb = torch.log_softmax(logits[:, -1, :], dim=-1)
                topVal, topIdx = logProb.topk(beamSize)
                for val, idx in zip(topVal[0], topIdx[0]):
                    newScore = score + val.item()
                    nextId = idx.item()
                    cand.append((newScore, seq + [nextId]))
            cand.sort(reverse=True)
            beams = []
            for i in range(len(cand)):
                score, seq = cand[i]
                if seq[-1] == tokenizer.EOS_ID:
                    if i < beamSize and len(seq) > 2:
                        completed.append((score, seq[1:-1]))
                else:
                    beams.append((score, seq))
                    if len(beams) >= beamSize:
                        break
            if len(completed) >= beamSize:
                break
        if len(completed) > 0:
            best = max(completed, key=lambda x: x[0] / max(len(x[1]), 1)**alpha)
            return tokenizer.decode(best[1])
        best = max(beams, key=lambda x: x[0] / max(len(x[1])-1, 1)**alpha)
        return tokenizer.decode(best[1][1:])

def parseTriples(text: str) -> tuple:
    triples = set()
    words = text.strip().split()
    state = "N"
    s = []
    p = []
    o = []
    isValid = True
    for word in words:
        if word == "<subject>":
            if state == "O":
                if len(s) > 0 and len(p) > 0 and len(o) > 0:
                    triples.add((" ".join(s), " ".join(p), " ".join(o)))
                    state = "S"
                    s = []
                    p = []
                    o = []
                else:
                    state = "S"
                    s = []
                    p = []
                    o = []
                    isValid = False
            elif state == "N":
                state = "S"
            else:
                state = "S"
                s = []
                p = []
                o = []
                isValid = False
        elif word == "<predicate>":
            if state == "S":
                state = "P"
            else:
                state = "N"
                s = []
                p = []
                o = []
                isValid = False
        elif word == "<object>":
            if state == "P":
                state = "O"
            else:
                state = "N"
                s = []
                p = []
                o = []
                isValid = False
        else:
            if state == "S":
                s.append(word)
            elif state == "P":
                p.append(word)
            elif state == "O":
                o.append(word)
            else:
                isValid = False
    if state == "O":
        if len(s) > 0 and len(p) > 0 and len(o) > 0:
            triples.add((" ".join(s), " ".join(p), " ".join(o)))
        else:
            isValid = False
    else:
        isValid = False
    return (triples, isValid)

if __name__ == "__main__":
    from Tokenizer import Tokenizer
    from Embedding import PositionalEncoding
    from Encoder import Encoder
    from Decoder import Decoder
    from Train import loadModel
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device.type)
    tokenizer = Tokenizer()
    tokenizer.load(TOKENIZER_SAVE_PATH)
    posEncoding = PositionalEncoding(D_MODEL, MAX_LEN, P_DROP)
    encoder = Encoder(N_LAYERS, D_MODEL, H, DFF, P_DROP, EPS)
    decoder = Decoder(N_LAYERS, D_MODEL, H, DFF, P_DROP, EPS)
    transformer = Transformer(VOCAB_SIZE, D_MODEL, posEncoding, encoder, decoder, tokenizer.PAD_ID)
    loadModel(MODEL_SAVE_PATH, transformer, device)
    text = "Adolfo Suárez Madrid–Barajas Airport is found in San Sebastián de los Reyes."
    outputGreedy = greedyDecode(transformer, text, tokenizer, MAX_DECODE_LEN, device)
    print(outputGreedy)
    print(parseTriples(outputGreedy))
    outputBeam = beamSearchDecode(transformer, text, tokenizer, MAX_DECODE_LEN, BEAM_SIZE, ALPHA, device)
    print(outputBeam)
    print(parseTriples(outputBeam))
