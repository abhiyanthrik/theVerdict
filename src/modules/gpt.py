import torch
import torch.nn as nn

from .layers import LayerNorm
from .bocks import TransformerBlock

class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_len"], cfg["emb_dim"])
        self.dropout = nn.Dropout(cfg["dropout"])
        self.attention_layer = nn.Sequential(
            *[
                TransformerBlock(cfg) for _ in range(cfg["n_layers"])
            ]
        )
        self.layer_norm = LayerNorm(cfg["emb_dim"])
        self.projection = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)
        # self.projection.weight = self.tok_emb.weight


    def forward(self, idx):
        batch_size, seq_len = idx.shape
        tok_emb = self.tok_emb(idx)
        pos_emb = self.pos_emb(torch.arange(seq_len, device=idx.device))
        in_emb = tok_emb + pos_emb
        x = self.dropout(in_emb)
        x = self.attention_layer(x)
        x = self.layer_norm(x)
        return self.projection(x)


# todo: Unit test...