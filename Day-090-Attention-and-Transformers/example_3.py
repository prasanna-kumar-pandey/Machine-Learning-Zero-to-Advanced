# Day 090 · Attention and Transformers — Positional encoding and multi-head attention shapes
# Run: python example_3.py

import math
import torch
import torch.nn as nn

def sinusoidal_pe(L, d):
    pos = torch.arange(L).unsqueeze(1); div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
    pe = torch.zeros(L, d); pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
    return pe

pe = sinusoidal_pe(50, 16)
print("positional encoding shape:", tuple(pe.shape))
print("similarity of position 10 to positions 9, 11, 30:", [round(float(pe[10] @ pe[j]), 2) for j in (9, 11, 30)], "<- nearby positions are similar")
mha = nn.MultiheadAttention(embed_dim=16, num_heads=4, batch_first=True)
x = torch.randn(2, 10, 16)
out, attn = mha(x, x, x)
print("multi-head attention output:", tuple(out.shape), "| attention weights:", tuple(attn.shape), "(averaged over heads)")
