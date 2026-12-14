from Tokenizer import Tokenizer
import torch

class CollateFn:
    def __init__(self, tokenizer: Tokenizer):
        self.tokenizer = tokenizer
    
    def padSequence(self, sequences, maxLen):
        for sequence in sequences:
            sequence.extend([self.tokenizer.PAD_ID] * (maxLen - len(sequence)))
    
    def __call__(self, batch):
        encoderInputs = []
        decoderInputs = []
        decoderTargets = []
        maxSourceLen = 0
        maxTargetLen = 0
        for sample in batch:
            source, target = sample
            sourceIds = self.tokenizer.encode(source)
            targetIds = self.tokenizer.encode(target)
            maxSourceLen = max(maxSourceLen, len(sourceIds))
            maxTargetLen = max(maxTargetLen, len(targetIds) - 1)
            decoderInput = targetIds[:-1]
            decoderTarget = targetIds[1:]
            encoderInputs.append(sourceIds)
            decoderInputs.append(decoderInput)
            decoderTargets.append(decoderTarget)
        self.padSequence(encoderInputs, maxSourceLen)
        self.padSequence(decoderInputs, maxTargetLen)
        self.padSequence(decoderTargets, maxTargetLen)
        encoderInputTensor = torch.tensor(encoderInputs, dtype=torch.long)
        decoderInputTensor = torch.tensor(decoderInputs, dtype=torch.long)
        decoderTargetTensor = torch.tensor(decoderTargets, dtype=torch.long)
        return (encoderInputTensor, decoderInputTensor, decoderTargetTensor)

if __name__ == "__main__":
    from Constant import *
    from WebNLGDataset import WebNLGDataset
    from torch.utils.data import DataLoader
    dataset = WebNLGDataset("data/train")
    tokenizer = Tokenizer()
    tokenizer.load(TOKENIZER_SAVE_PATH)
    collateFn = CollateFn(tokenizer)
    dataLoader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collateFn)
    encoderInput, decoderInput, decoderTarget = next(iter(dataLoader))
    print(encoderInput.shape)
    print(decoderInput.shape)
    print(decoderTarget.shape)
