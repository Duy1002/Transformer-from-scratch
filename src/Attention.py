import torch
import torch.nn as nn
import math

def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor = None,
    dropout: nn.Dropout = None
) -> tuple:
    dk = q.shape[3]
    kT = k.transpose(2, 3)
    scores = torch.matmul(q, kT) / math.sqrt(dk)
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    attention_weights = torch.softmax(scores, dim=-1)
    if dropout is not None:
        attention_weights = dropout(attention_weights)
    output = torch.matmul(attention_weights, v)
    return (output, attention_weights)

if __name__ == "__main__":
    q = torch.randn(2, 8, 10, 64)
    k = torch.randn(2, 8, 10, 64)
    v = torch.randn(2, 8, 10, 64)
    output, attention_weights = attention(q, k, v)
    print(output.shape)
    print(attention_weights.shape)
