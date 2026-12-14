from pathlib import Path
import xml.etree.ElementTree as ET
from torch.utils.data import Dataset

class WebNLGDataset(Dataset):
    def __init__(self, dataDir: str):
        self.samples = []
        for filePath in Path(dataDir).rglob("*.xml"):
            tree = ET.parse(filePath)
            for entry in tree.getroot().find("entries"):
                tripleset = entry.find("modifiedtripleset")
                triples = []
                for triple in tripleset:
                    s, p, o = triple.text.strip().split(" | ")
                    s = self.cleanText(s)
                    p = self.cleanText(p)
                    o = self.cleanText(o)
                    triples.append((s, p, o))
                target = self.linearize(triples)
                for lex in entry.findall("lex"):
                    self.samples.append((self.cleanText(lex.text.strip()), target))

    def linearize(self, triples):
        target = "<bos> "
        for s, p, o in triples:
            target += f"<subject> {s} <predicate> {p} <object> {o} "
        target += "<eos>"
        return target

    def cleanText(self, text):
        return text.replace("_", " ").replace("\"", "")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

if __name__ == "__main__":
    dataset1 = WebNLGDataset("data/train/1triples")
    dataset2 = WebNLGDataset("data/train/2triples")
    print(dataset1[0])
    print(dataset2[0])
