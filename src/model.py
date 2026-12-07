import torch
from torch import nn

class ReadmissionNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(),
                                     nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
                                     nn.Linear(hidden_dim // 2, 2))
    def forward(self, x):
        return self.network(x)
