import torch.nn as nn

class FeedForward(nn.Module):
    def __init__(self, dmodel: int, dff: int, pdrop: float):
        super().__init__()
        self.linear1 = nn.Linear(dmodel, dff)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(pdrop)
        self.linear2 = nn.Linear(dff, dmodel)

    def forward(self, x):
        return self.linear2(self.dropout(self.relu(self.linear1(x))))

if __name__ == "__main__":
    from Constant import *
    import torch
    feedForward = FeedForward(D_MODEL, DFF, P_DROP)
    x = torch.randn(2, 10, 512)
    output = feedForward(x)
    print(output.shape)
