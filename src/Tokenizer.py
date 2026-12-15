from WebNLGDataset import WebNLGDataset
from collections import Counter
import pickle
import os

class Tokenizer:
    def __init__(self):
        self.PAD_TOKEN = "<pad>"
        self.UNK_TOKEN = "<unk>"
        self.BOS_TOKEN = "<bos>"
        self.EOS_TOKEN = "<eos>"
        self.SUBJECT_TOKEN = "<subject>"
        self.PREDICATE_TOKEN = "<predicate>"
        self.OBJECT_TOKEN = "<object>"
        self.specialTokens = [
            self.PAD_TOKEN,
            self.UNK_TOKEN,
            self.BOS_TOKEN,
            self.EOS_TOKEN,
            self.SUBJECT_TOKEN,
            self.PREDICATE_TOKEN,
            self.OBJECT_TOKEN
        ]
        self.PAD_ID = self.specialTokens.index(self.PAD_TOKEN)
        self.UNK_ID = self.specialTokens.index(self.UNK_TOKEN)
        self.BOS_ID = self.specialTokens.index(self.BOS_TOKEN)
        self.EOS_ID = self.specialTokens.index(self.EOS_TOKEN)
        self.SUBJECT_ID = self.specialTokens.index(self.SUBJECT_TOKEN)
        self.PREDICATE_ID = self.specialTokens.index(self.PREDICATE_TOKEN)
        self.OBJECT_ID = self.specialTokens.index(self.OBJECT_TOKEN)
        self.vocab = self.specialTokens.copy()
        self.mergeRules = {}
        self.charToId = {}
    
    def buildVocab(self, dataset: WebNLGDataset, maxVocabSize: int):
        words = Counter()
        chars = set()
        for sample in dataset:
            for text in sample:
                ws = [w for w in text.split() if not w in self.specialTokens]
                words += Counter(ws)
                for w in ws:
                    for c in w:
                        chars.add(c)
        chars.add(" ")
        for c in chars:
            self.charToId[c] = len(self.vocab)
            self.vocab.append(c)
        tokenLists = []
        for word, count in words.items():
            word += " "
            tokenList = []
            for c in word:
                tokenList.append(self.charToId[c])
            tokenLists.append((tokenList, count))
        while len(self.vocab) < maxVocabSize:
            counter = Counter()
            for tokenList, count in tokenLists:
                for i in range(len(tokenList) - 1):
                    counter[(tokenList[i], tokenList[i + 1])] += count
            if len(counter) == 0:
                break
            max_freq = max(counter, key=counter.get)
            if counter[max_freq] < 2:
                break
            newToken = len(self.vocab)
            self.mergeRules[max_freq] = newToken
            self.vocab.append(self.vocab[max_freq[0]] + self.vocab[max_freq[1]])
            newTokenLists = []
            for tokenList, count in tokenLists:
                newTokenList = []
                i = 0
                while i < len(tokenList):
                    if i + 1 < len(tokenList) and (tokenList[i], tokenList[i + 1]) == max_freq:
                        newTokenList.append(newToken)
                        i += 2
                    else:
                        newTokenList.append(tokenList[i])
                        i += 1
                newTokenLists.append((newTokenList, count))
            tokenLists = newTokenLists

    def encode(self, text: str) -> list:
        words = text.split()
        tokens = []
        for word in words:
            if word in self.specialTokens:
                tokens.append(self.specialTokens.index(word))
                continue
            word += " "
            tokenList = []
            for c in word:
                if c in self.charToId:
                    tokenList.append(self.charToId[c])
                else:
                    tokenList.append(self.UNK_ID)
            while True:
                mergePair = None
                minIndex = 0
                for i in range(len(tokenList) - 1):
                    pair = (tokenList[i], tokenList[i + 1])
                    if pair in self.mergeRules:
                        index = self.mergeRules[pair]
                        if mergePair is None or index < minIndex:
                            mergePair = pair
                            minIndex = index
                if mergePair is None:
                    break
                newTokenList = []
                i = 0
                while i < len(tokenList):
                    if i + 1 < len(tokenList) and (tokenList[i], tokenList[i + 1]) == mergePair:
                        newTokenList.append(minIndex)
                        i += 2
                    else:
                        newTokenList.append(tokenList[i])
                        i += 1
                tokenList = newTokenList
            tokens.extend(tokenList)
        return tokens

    def decode(self, tokens: list) -> str:
        text = ""
        for i in tokens:
            if i < len(self.specialTokens) and i != self.UNK_ID:
                if len(text) > 0 and text[-1] != " ":
                    text += " "
                text += self.vocab[i] + " "
            else:
                text += self.vocab[i]
        return text.strip()

    def save(self, fileDir: str):
        os.makedirs(fileDir, exist_ok=True)
        with open(os.path.join(fileDir, "vocab.pkl"), "wb") as f:
            pickle.dump(self.vocab, f)
        with open(os.path.join(fileDir, "mergeRules.pkl"), "wb") as f:
            pickle.dump(self.mergeRules, f)
        with open(os.path.join(fileDir, "charToId.pkl"), "wb") as f:
            pickle.dump(self.charToId, f)

    def load(self, fileDir: str):
        with open(os.path.join(fileDir, "vocab.pkl"), "rb") as f:
            self.vocab = pickle.load(f)
        with open(os.path.join(fileDir, "mergeRules.pkl"), "rb") as f:
            self.mergeRules = pickle.load(f)
        with open(os.path.join(fileDir, "charToId.pkl"), "rb") as f:
            self.charToId = pickle.load(f)

    def __len__(self):
        return len(self.vocab)

if __name__ == "__main__":
    from Constant import *
    dataset = WebNLGDataset("data/train")
    tokenizer = Tokenizer()
    tokenizer.buildVocab(dataset, VOCAB_SIZE)
    tokenizer.save(TOKENIZER_SAVE_PATH)
