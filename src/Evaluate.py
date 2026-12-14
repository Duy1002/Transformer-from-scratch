from pathlib import Path
import xml.etree.ElementTree as ET
from collections import defaultdict
import torch
from Constant import *
from Tokenizer import Tokenizer
from Transformer import Transformer
from Inference import greedyDecode, beamSearchDecode, parseTriples

def cleanText(text: str) -> str:
    return text.replace("_", " ").replace("\"", "")

def loadTestSamples(dataDir: str) -> list:
    filePath = Path(dataDir) / "test" / "semantic-parsing-test-data-with-refs-en.xml"
    samples = []
    tree = ET.parse(filePath)
    for entry in tree.getroot().find("entries"):
        domain = entry.attrib.get("category", "Unknown")
        goldTriples = set()
        for triple in entry.find("modifiedtripleset"):
            s, p, o = triple.text.strip().split(" | ")
            s = " ".join(cleanText(s).split())
            p = " ".join(cleanText(p).split())
            o = " ".join(cleanText(o).split())
            goldTriples.add((s, p, o))
        numTriples = len(goldTriples)
        for lex in entry.findall("lex"):
            samples.append({
                "text": cleanText(lex.text.strip()),
                "gold": goldTriples,
                "domain": domain,
                "numTriples": numTriples,
            })
    return samples

def computeMetrics(records: list) -> dict:
    n = len(records)
    if n == 0:
        return {
            "count": 0,
            "microPrecision": 0.0,
            "microRecall": 0.0,
            "microF1": 0.0,
            "macroF1": 0.0,
            "exactSetAcc": 0.0,
            "unparseableRate": 0.0,
        }
    tpTotal = 0
    fpTotal = 0
    fnTotal = 0
    f1Sum = 0.0
    exactMatch = 0
    unparseable = 0
    for rec in records:
        pred = rec["pred"]
        gold = rec["gold"]
        if not rec["isValid"]:
            unparseable += 1
        tp = len(pred & gold)
        fp = len(pred - gold)
        fn = len(gold - pred)
        tpTotal += tp
        fpTotal += fp
        fnTotal += fn
        if pred == gold:
            exactMatch += 1
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1Sum += (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    microP = tpTotal / (tpTotal + fpTotal) if (tpTotal + fpTotal) > 0 else 0.0
    microR = tpTotal / (tpTotal + fnTotal) if (tpTotal + fnTotal) > 0 else 0.0
    microF1 = (2 * microP * microR / (microP + microR)) if (microP + microR) > 0 else 0.0
    return {
        "count": n,
        "microPrecision": microP,
        "microRecall": microR,
        "microF1": microF1,
        "macroF1": f1Sum / n,
        "exactSetAcc": exactMatch / n,
        "unparseableRate": unparseable / n,
    }

def evaluateModel(
    model: Transformer,
    tokenizer: Tokenizer,
    samples: list,
    device: torch.device,
    decodeMethod: str = "beam",
    maxLen: int = MAX_DECODE_LEN,
    beamSize: int = BEAM_SIZE,
    alpha: float = ALPHA,
) -> dict:
    model.eval()
    records = []
    for sample in samples:
        text = sample["text"]
        if decodeMethod == "greedy":
            predText = greedyDecode(model, text, tokenizer, maxLen, device)
        else:
            predText = beamSearchDecode(model, text, tokenizer, maxLen, beamSize, alpha, device)
        predTriples, isValid = parseTriples(predText)
        records.append({
            "text": text,
            "gold": sample["gold"],
            "pred": predTriples,
            "predText": predText,
            "isValid": isValid,
            "domain": sample["domain"],
            "numTriples": sample["numTriples"],
        })
    overall = computeMetrics(records)
    byTripleCount = {}
    countGroups = defaultdict(list)
    for rec in records:
        bucket = "1" if rec["numTriples"] == 1 else ("2" if rec["numTriples"] == 2 else ">=3")
        countGroups[bucket].append(rec)
    for bucket in ["1", "2", ">=3"]:
        if bucket in countGroups:
            byTripleCount[bucket] = computeMetrics(countGroups[bucket])
    byDomain = {}
    domainGroups = defaultdict(list)
    for rec in records:
        domainGroups[rec["domain"]].append(rec)
    for domain in sorted(domainGroups.keys()):
        byDomain[domain] = computeMetrics(domainGroups[domain])
    return {
        "overall": overall,
        "byTripleCount": byTripleCount,
        "byDomain": byDomain,
        "records": records,
    }

def printReport(results: dict, title: str = "Evaluation Results"):
    print(f"\n{'=' * 60}")
    print(title)
    print(f"{'=' * 60}")
    o = results["overall"]
    print(f"Samples          : {o['count']}")
    print(f"Micro Precision  : {o['microPrecision']:.4f}")
    print(f"Micro Recall     : {o['microRecall']:.4f}")
    print(f"Micro F1         : {o['microF1']:.4f}")
    print(f"Macro F1         : {o['macroF1']:.4f}")
    print(f"Exact-set Acc    : {o['exactSetAcc']:.4f}")
    print(f"Unparseable Rate : {o['unparseableRate']:.4f}")
    print("\n--- By Triple Count ---")
    for bucket, m in results["byTripleCount"].items():
        print(
            f"  {bucket:>3} triples (n={m['count']:4d}): "
            f"Micro-F1={m['microF1']:.4f} | Macro-F1={m['macroF1']:.4f} | "
            f"Exact={m['exactSetAcc']:.4f} | Unparseable={m['unparseableRate']:.4f}"
        )
    print("\n--- By Domain ---")
    for domain, m in results["byDomain"].items():
        print(
            f"  {domain:<22} (n={m['count']:4d}): "
            f"Micro-F1={m['microF1']:.4f} | Macro-F1={m['macroF1']:.4f} | "
            f"Exact={m['exactSetAcc']:.4f}"
        )

if __name__ == "__main__":
    from Embedding import PositionalEncoding
    from Encoder import Encoder
    from Decoder import Decoder
    from Train import loadModel
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = Tokenizer()
    tokenizer.load(TOKENIZER_SAVE_PATH)
    posEncoding = PositionalEncoding(D_MODEL, MAX_LEN, P_DROP)
    encoder = Encoder(N_LAYERS, D_MODEL, H, DFF, P_DROP, EPS)
    decoder = Decoder(N_LAYERS, D_MODEL, H, DFF, P_DROP, EPS)
    transformer = Transformer(VOCAB_SIZE, D_MODEL, posEncoding, encoder, decoder, tokenizer.PAD_ID)
    loadModel(MODEL_SAVE_PATH, transformer, device)
    samples = loadTestSamples("data")[:5]
    results = evaluateModel(transformer, tokenizer, samples, device, decodeMethod="greedy")
    printReport(results, title="Baseline (Post-LN) | Decode: greedy")
